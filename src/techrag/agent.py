from __future__ import annotations

import json
import os
import time

from .protocol import final_answer, initial_messages, normalize_tool_calls, setup_tokenizer


def execute_tools(message, tools):
    mapping = {tool.__name__: tool for tool in tools}
    results = []
    for call in message.get("tool_calls") or []:
        function = call["function"]
        name = function["name"]
        try:
            content = mapping[name](**function["arguments"])
        except Exception as exc:
            content = json.dumps({"error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False)
        results.append({"role": "tool", "name": name, "content": content})
    return results


def run_agent(question, backend, tools, max_rounds=3, mode="agent", version=""):
    start = time.perf_counter()
    messages = initial_messages(question)
    initial_usage = dict(backend.usage)
    calls_left = max_rounds
    if mode == "single":
        message = {"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "function": {"name": "search_docs", "arguments": {"query": question, "version": version}}}]}
        messages.append(message)
        messages.extend(execute_tools(message, tools))
        calls_left = 0
    stopped = "budget"
    for _ in range(max_rounds + 1):
        try:
            message = backend.generate(messages, tools)
        except (ValueError, json.JSONDecodeError) as exc:
            stopped = f"invalid_generation:{type(exc).__name__}"
            break
        messages.append(message)
        calls = message.get("tool_calls") or []
        if not calls:
            stopped = "final" if final_answer(messages) else "invalid_final"
            break
        if len(calls) > calls_left:
            stopped = "budget"
            break
        messages.extend(execute_tools(message, tools))
        calls_left -= len(calls)
    return {"messages": messages, "stop_reason": stopped, "latency_seconds": time.perf_counter() - start,
            "usage": {k: backend.usage[k] - initial_usage.get(k, 0) for k in backend.usage}}


class APIBackend:
    def __init__(self):
        from openai import OpenAI
        key = os.environ.get("TEACHER_API_KEY")
        if not key:
            raise ValueError("Set TEACHER_API_KEY in the environment; never put secrets in datasets")
        self.client = OpenAI(api_key=key, base_url=os.environ.get("TEACHER_BASE_URL", "https://api.deepseek.com/v1"),
                             timeout=90.0, max_retries=2)
        self.model = os.environ.get("TEACHER_MODEL", "deepseek-chat")
        self.extra_body = {}
        self.max_output_tokens = 1024
        self.usage = {"input_tokens": 0, "output_tokens": 0}

    def generate(self, messages, tools):
        from transformers.utils import get_json_schema
        converted = []
        pending = []
        for index, message in enumerate(messages):
            item = dict(message)
            if item.get("tool_calls"):
                pending = []
                calls = []
                for j, call in enumerate(item["tool_calls"]):
                    call_id = f"call_{index}_{j}"
                    pending.append(call_id)
                    calls.append({"id": call_id, "type": "function", "function": {
                        "name": call["function"]["name"],
                        "arguments": json.dumps(call["function"]["arguments"], ensure_ascii=False)}})
                item["tool_calls"] = calls
            if item["role"] == "tool":
                item["tool_call_id"] = pending.pop(0)
            converted.append(item)
        response = self.client.chat.completions.create(model=self.model, messages=converted,
                   tools=[get_json_schema(tool) for tool in tools], temperature=0.2,
                   max_tokens=self.max_output_tokens, extra_body=self.extra_body)
        if response.usage:
            self.usage["input_tokens"] += response.usage.prompt_tokens
            self.usage["output_tokens"] += response.usage.completion_tokens
        return normalize_tool_calls(response.choices[0].message.model_dump(exclude_none=True))


class LocalBackend:
    def __init__(self, model_name, adapter=None, max_new_tokens=512, max_context_tokens=8192):
        import torch
        from transformers import AutoModelForCausalLM
        self.torch = torch
        self.tokenizer = setup_tokenizer(model_name)
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
        self.max_new_tokens = max_new_tokens
        self.max_context_tokens = max_context_tokens
        self.usage = {"input_tokens": 0, "output_tokens": 0}

    def generate(self, messages, tools):
        from trl.chat_template_utils import parse_response
        encoded = self.tokenizer.apply_chat_template(messages, tools=tools, tokenize=True,
                  add_generation_prompt=True, enable_thinking=False, return_tensors="pt", return_dict=True)
        encoded = {k: v.to(self.model.device) for k, v in encoded.items()}
        length = encoded["input_ids"].shape[1]
        if length + self.max_new_tokens > self.max_context_tokens:
            raise ValueError("Context budget exhausted; shorten tool results or increase the configured budget")
        with self.torch.inference_mode():
            outputs = self.model.generate(**encoded, max_new_tokens=self.max_new_tokens, do_sample=False,
                                          pad_token_id=self.tokenizer.pad_token_id)
        ids = outputs[0, length:].tolist()
        self.usage["input_tokens"] += length
        self.usage["output_tokens"] += len(ids)
        return normalize_tool_calls(parse_response(self.tokenizer, ids))
