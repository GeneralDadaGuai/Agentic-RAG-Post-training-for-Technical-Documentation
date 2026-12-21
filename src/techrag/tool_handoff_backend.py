"""Opt-in serial tool handoff, distinct from model EOS termination.

This intervention executes one complete tool call at a time. It is not an
EOS repair and must be reported separately from historical evaluations.
"""
import json
import re
import time
from .adaptive_agent import VerifiedLocalBackend, GenerationRejected


def complete_tool_call(text):
    """Accept exactly one closed, structurally valid tool block, never a prefix."""
    match = re.fullmatch(r'\s*<tool_call>\s*(.*?)\s*</tool_call>\s*', text, re.S)
    if not match:
        return None
    try:
        call = json.loads(match.group(1))
    except (ValueError, TypeError):
        return None
    if not isinstance(call, dict) or set(call) != {'name', 'arguments'}:
        return None
    if not isinstance(call['name'], str) or not call['name'].strip():
        return None
    if not isinstance(call['arguments'], dict):
        return None
    return {'role': 'assistant', 'content': '', 'tool_calls': [
        {'type': 'function', 'function': call}]}


class ToolHandoffBackend(VerifiedLocalBackend):
    def generate(self, messages, tools):
        from transformers import StoppingCriteria, StoppingCriteriaList
        from trl.chat_template_utils import parse_response
        for tool in tools:
            if hasattr(tool, 'observe_local_result'):
                tool.observe_local_result(any(m.get('role') == 'tool' and m.get('name') == 'search_docs' for m in messages))
        encoded = self.tokenizer.apply_chat_template(messages, tools=tools, tokenize=True,
            add_generation_prompt=True, enable_thinking=False, return_tensors='pt', return_dict=True)
        encoded = {k: v.to(self.model.device) for k, v in encoded.items()}
        length = encoded['input_ids'].shape[1]
        if length + self.max_new_tokens > self.max_context_tokens:
            raise GenerationRejected('context_budget_exhausted')
        tokenizer = self.tokenizer
        class Handoff(StoppingCriteria):
            message = None
            def __call__(self, input_ids, scores, **kwargs):
                self.message = complete_tool_call(tokenizer.decode(input_ids[0, length:].tolist(), skip_special_tokens=False))
                return self.message is not None
        handoff = Handoff()
        started = time.perf_counter()
        with self.torch.inference_mode():
            result = self.model.generate(**encoded, max_new_tokens=self.max_new_tokens, do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id, stopping_criteria=StoppingCriteriaList([handoff]))
        ids = result[0, length:].tolist()
        self.usage['input_tokens'] += length
        self.usage['output_tokens'] += len(ids)
        eos = self.model.generation_config.eos_token_id
        eos = eos if isinstance(eos, list) else [eos]
        complete = bool(ids and ids[-1] in eos)
        self.generations.append({'input_tokens': length, 'output_tokens': len(ids),
            'eos_terminated': complete, 'tool_handoff': handoff.message is not None,
            'termination_kind': 'complete_tool_call' if handoff.message else 'eos' if complete else 'limit',
            'latency_seconds': time.perf_counter() - started,
            'raw_output_text': self.tokenizer.decode(ids, skip_special_tokens=False)})
        if handoff.message:
            return handoff.message
        if not complete:
            raise GenerationRejected('generation_without_eos')
        try:
            return parse_response(self.tokenizer, ids)
        except (ValueError, TypeError, KeyError):
            raise GenerationRejected('invalid_model_message') from None
