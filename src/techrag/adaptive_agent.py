"""Opt-in tool routing loop; mechanical validity is never semantic success."""
from __future__ import annotations

import inspect
import json
import time
from collections import Counter

from .adaptive_protocol import initial_messages, validate_final
from .protocol import normalize_tool_calls, observed_documents


class GenerationRejected(ValueError):
    """A bounded generation could not produce a complete evaluable response."""

    def __init__(self, reason):
        self.reason = reason
        super().__init__(reason)


def run_adaptive_agent(question, backend, tools, *, max_tool_calls=6, evidence_required=False,
                       protocol_version="v1"):
    """Run one fresh conversation. Private evidence requirements are scoring-only."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a nonempty string")
    if type(max_tool_calls) is not int or not 0 <= max_tool_calls <= 12:
        raise ValueError("max_tool_calls must be between zero and twelve")
    mapping = {tool.__name__: tool for tool in tools}
    if len(mapping) != len(tools):
        raise ValueError("duplicate tool name")
    messages = initial_messages(question, protocol_version=protocol_version)
    before = dict(backend.usage)
    attempted, executed, proposed = Counter(), Counter(), Counter()
    protocol_errors = []
    start = time.perf_counter()
    stopped = "tool_budget_exhausted"
    for _ in range(max_tool_calls + 1):
        try:
            raw = backend.generate(messages, tools)
        except GenerationRejected as exc:
            protocol_errors.append(exc.reason)
            stopped = exc.reason
            break
        except Exception as exc:
            # Do not copy backend exceptions (which may contain request credentials).
            protocol_errors.append("backend_error:" + type(exc).__name__)
            stopped = "backend_error"
            break
        try:
            message = normalize_tool_calls(raw)
            if any(not isinstance(call["function"]["name"], str)
                   or not call["function"]["name"].strip()
                   for call in message.get("tool_calls", [])):
                raise ValueError("tool name must be a nonempty string")
        except Exception as exc:
            protocol_errors.append("invalid_model_message:" + type(exc).__name__)
            stopped = "invalid_model_message"
            break
        messages.append(message)
        calls = message.get("tool_calls") or []
        if not calls:
            stopped = "final"
            break
        for call in calls:
            proposed[call["function"]["name"]] += 1
        if len(calls) > max_tool_calls - sum(attempted.values()):
            protocol_errors.append("tool_budget_exceeded")
            break
        for call in calls:
            name, arguments = call["function"]["name"], call["function"]["arguments"]
            attempted[name] += 1
            error = None
            if name not in mapping:
                error = "unknown_tool"
            elif any(not isinstance(value, str) for value in arguments.values()):
                error = "invalid_tool_argument_type"
            else:
                try:
                    inspect.signature(mapping[name]).bind(**arguments)
                except TypeError:
                    error = "invalid_tool_arguments"
            if not error and name == "read_document":
                if arguments.get("chunk_id") not in observed_documents(messages):
                    error = "local_chunk_not_previously_observed"
            if error:
                protocol_errors.append(error)
                content = json.dumps({"status": "error", "error": error})
            else:
                try:
                    executed[name] += 1
                    content = mapping[name](**arguments)
                    if not isinstance(content, str):
                        raise TypeError("tool must return JSON text")
                    payload = json.loads(content)
                    if not isinstance(payload, dict):
                        raise TypeError("tool payload must be an object")
                except Exception as exc:
                    content = json.dumps({"status": "error", "error": "tool_execution_failed",
                                          "error_type": type(exc).__name__})
            messages.append({"role": "tool", "name": name, "content": content})
    check = validate_final(messages, evidence_required=evidence_required)
    if stopped != "final" or protocol_errors:
        check = dict(check, valid=False, errors=check["errors"] + protocol_errors)
        if stopped != "final":
            check["errors"].append("trajectory_not_final")
    local = any(executed[name] for name in ("search_docs", "read_document"))
    web = any(executed[name] for name in ("search_web", "read_web"))
    path = "mixed" if local and web else "local" if local else "web" if web else "direct"
    return {"messages": messages, "protocol_version": protocol_version,
            "stop_reason": stopped, "mechanical_validation": check,
            "semantic_status": "unreviewed", "training_eligible": False,
            "route_observed": path, "proposed_tool_calls": dict(proposed),
            "attempted_tool_calls": dict(attempted),
            "executed_tool_calls": dict(executed),
            "usage": {key: value - before.get(key, 0) for key, value in backend.usage.items()},
            "latency_seconds": time.perf_counter() - start}


class VerifiedLocalBackend:
    """Local Qwen3 greedy backend with explicit CPU adapter loading and exact check."""

    def __init__(self, model_path, adapter_path=None, *, max_new_tokens=500, max_context_tokens=8192):
        import hashlib
        from pathlib import Path
        import torch
        from transformers import AutoModelForCausalLM
        from .protocol import setup_tokenizer

        if not torch.cuda.is_available():
            raise RuntimeError("GPU required for this diagnostic runner")
        self.torch = torch
        self.tokenizer = setup_tokenizer(str(model_path))
        model = AutoModelForCausalLM.from_pretrained(str(model_path), dtype=torch.bfloat16,
                                                    local_files_only=True)
        self.identity = {"model_path": str(model_path), "adapter_path": None, "policy": "base"}
        if adapter_path:
            from peft import PeftModel
            from peft.utils.save_and_load import get_peft_model_state_dict
            from safetensors.torch import load_file

            model = PeftModel.from_pretrained(model, str(adapter_path), adapter_name="policy",
                                              torch_device="cpu", is_trainable=False)
            model.to("cuda").eval()
            path = Path(adapter_path) / "adapter_model.safetensors"
            source = load_file(str(path), device="cpu")
            actual = get_peft_model_state_dict(model, adapter_name="policy")
            if set(source) != set(actual):
                raise ValueError("adapter keys differ")
            for key, expected in source.items():
                observed = actual[key].detach().cpu()
                if expected.dtype != torch.float32 or observed.dtype != torch.float32:
                    raise ValueError("adapter must preserve FP32 source tensors")
                if not torch.isfinite(observed).all() or not torch.equal(expected, observed):
                    raise ValueError("adapter exact-source mismatch")
            self.identity.update(adapter_path=str(adapter_path), policy="sft",
                                 tensor_count=len(source), exact_source_tensors=len(source),
                                 adapter_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        else:
            model.to("cuda").eval()
        self.model = model
        self.max_new_tokens = max_new_tokens
        self.max_context_tokens = max_context_tokens
        self.usage = {"input_tokens": 0, "output_tokens": 0}
        self.generations = []

    def generate(self, messages, tools):
        from trl.chat_template_utils import parse_response
        encoded = self.tokenizer.apply_chat_template(messages, tools=tools, tokenize=True,
                    add_generation_prompt=True, enable_thinking=False, return_tensors="pt", return_dict=True)
        encoded = {key: value.to(self.model.device) for key, value in encoded.items()}
        length = encoded["input_ids"].shape[1]
        if length + self.max_new_tokens > self.max_context_tokens:
            raise GenerationRejected("context_budget_exhausted")
        started = time.perf_counter()
        with self.torch.inference_mode():
            result = self.model.generate(**encoded, max_new_tokens=self.max_new_tokens, do_sample=False,
                                         pad_token_id=self.tokenizer.pad_token_id)
        ids = result[0, length:].tolist()
        self.usage["input_tokens"] += length
        self.usage["output_tokens"] += len(ids)
        eos = self.model.generation_config.eos_token_id
        eos = eos if isinstance(eos, list) else [eos]
        complete = bool(ids and ids[-1] in eos)
        self.generations.append({"input_tokens": length, "output_tokens": len(ids),
                                 "eos_terminated": complete,
                                 "latency_seconds": time.perf_counter() - started,
                                 "raw_output_text": self.tokenizer.decode(ids, skip_special_tokens=False)})
        if not complete:
            raise GenerationRejected("generation_without_eos")
        try:
            return parse_response(self.tokenizer, ids)
        except (ValueError, TypeError, KeyError) as exc:
            raise GenerationRejected("invalid_model_message") from None
