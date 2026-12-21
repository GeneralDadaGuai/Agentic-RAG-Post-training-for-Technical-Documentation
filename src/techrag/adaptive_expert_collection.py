"""One-pass, explicitly off-policy expert demonstrations with authentic tools.

The controller receives only the public question and previously observed search
results. Source authorization runs after selection and never supplies a target URL.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import time

from .adaptive_collection import (
    AuditedTeacher, AuditedTransport, RequestLedger, append, atomic, digest,
    file_sha, index_hashes, locked, preflight, provenance_errors, read_json,
    require, rows, source_group_url_key, validate_inputs, validate_sources,
)
from .adaptive_protocol import initial_messages, validate_final


LABEL_ORIGIN = "mixed_expert_actions_teacher_final"
CONSTRUCTION = "expert_prefix_actual_tools_teacher_completion"


def document_title(question):
    titles = re.findall(r"《([^《》]+)》", question)
    require(len(titles) == 1, "Exactly one public document title is required")
    require(not re.search(r"https?://", question, re.I), "Discovery task must not supply a URL")
    return titles[0].strip()


def expert_query(question):
    query = "site:help.aliyun.com 百炼 " + document_title(question)
    require(len(query) <= 128, "Public query exceeds provider limit")
    return query


def select_observed_result(question, observation):
    """First title match in observed ranking; no source plan or rubric argument."""
    normalize = lambda value: re.sub(r"[^\w]", "", value).casefold()
    public_title = document_title(question)
    title = normalize(public_title)
    api_words = re.findall(r"[A-Za-z][A-Za-z0-9_]*", public_title.casefold())
    require(observation.get("status") == "ok", "Search did not return usable results")
    for position, result in enumerate(observation.get("results", [])):
        observed_title = normalize(str(result.get("title", "")))
        exact_title = title and title in observed_title
        # Equivalent public API names can be reordered in provider titles.
        api_title = len(set(api_words)) >= 2 and all(word in observed_title for word in api_words)
        if exact_title or api_title:
            require(isinstance(result.get("url"), str), "Selected result lacks URL")
            return result["url"], position
    raise ValueError("No observed result matches the public document title")


def source_gate(url, metadata, source_plan):
    url_groups, _ = validate_sources(source_plan)
    group = url_groups.get(source_group_url_key(url, source_plan))
    require(group in source_plan[metadata["split"]]["source_groups"]
            and group in metadata["source_groups"]
            and group not in source_plan.get("excluded_groups", []),
            "Selected URL is not an authorized task train source")
    return group


def source_hashes():
    root = Path(__file__).resolve().parents[2]
    names = ["src/techrag/" + name for name in (
        "adaptive_collection.py", "adaptive_agent.py", "adaptive_protocol.py",
        "agent.py", "protocol.py", "web_tools.py", "retrieval_v2.py", "retrieval.py",
        "adaptive_expert_collection.py", "adaptive_expert_export.py")]
    names += ["scripts/run_adaptive_expert_demo.py", "scripts/train_adaptive_sft.py"]
    return {name: file_sha(root / name) for name in names}


def freeze_expert_inputs(output, runtime, tasks, task_plan, source_plan, teacher):
    inputs = {"runtime_config.json": runtime, "public_tasks.jsonl": tasks,
              "task_plan.json": task_plan, "source_plan.json": source_plan,
              "teacher_config.json": teacher}
    spec = {"schema": "adaptive-expert-collection-v1",
            "inputs": {name: digest(value) for name, value in inputs.items()},
            "teacher": teacher, "index_sha256": index_hashes(runtime),
            "source_sha256": source_hashes(), "automatic_retries": 0,
            "on_policy": False, "controlled_prefix": True}
    path = output / "frozen_manifest.json"
    if path.exists():
        require(read_json(path) == spec, "Frozen expert collection changed")
        for name, value in inputs.items():
            actual = rows(output / name) if name.endswith(".jsonl") else read_json(output / name)
            require(actual == value, "Frozen expert input changed: " + name)
    else:
        require(not any(output.glob("*.json*")), "Refusing unfrozen existing artifacts")
        for name, value in inputs.items():
            atomic(output / name, value, jsonl=name.endswith(".jsonl"))
        atomic(path, spec)


def validate_expert_inputs(runtime, tasks, task_plan, source_plan):
    metadata = validate_inputs(runtime, tasks, task_plan, source_plan)
    require(task_plan["training_scope"] == "protocol_pilot", "Only bounded protocol pilot is supported")
    require(runtime.get("protocol_version") == "v2", "Expert demos require v2")
    require(runtime.get("local_tool_catalog") == "indexed_products_v1", "Truthful tool catalog required")
    require(0 < len(tasks) <= 4, "At most four expert tasks")
    require(task_plan["budget"]["teacher_calls"] <= 4
            and task_plan["budget"]["web_http_requests"] <= 8, "Expert pilot budget exceeded")
    require(task_plan["budget"]["teacher_calls"] == len(tasks)
            and task_plan["budget"]["web_http_requests"] == 2 * len(tasks),
            "Each planned task requires its own bounded request allocation")
    require(runtime["web"]["max_requests"] == 2, "Exactly two HTTP calls allowed per task")
    require(runtime["web"]["search_provider"] == runtime["web"]["read_provider"] == "deepseek",
            "This pilot uses the actual DeepSeek search/fetch providers")
    require(runtime["generation"]["max_tool_calls"] == 2, "Exactly two tool calls allowed per task")
    for task in tasks:
        require(metadata[task["id"]]["split"] == "train"
                and metadata[task["id"]]["category"] == "web", "Only train web demonstrations")
        expert_query(task["question"])
    return metadata


def run_expert_task(task, metadata, source_plan, backend, tools, web, ledger, output):
    """Execute a fixed expert Search→Read prefix and one teacher completion."""
    from transformers.utils import get_json_schema
    from .adaptive_agent import GenerationRejected
    from .web_tools import WebTools

    mapping = {tool.__name__: tool for tool in tools}
    require(tuple(mapping) == ("search_docs", "read_document", "search_web", "read_web"),
            "All four runtime tools must remain available")
    messages = initial_messages(task["question"], "v2")
    origins = [{"index": i, "actor": message["role"], "message_sha256": digest(message),
                "prefix_sha256": digest(messages[:i])} for i, message in enumerate(messages)]
    receipts, decisions, attempted, executed = [], [], {}, {}
    start = time.perf_counter()
    fixture = not isinstance(backend, AuditedTeacher) or not isinstance(web, WebTools)
    before_usage = dict(backend.usage)
    stopped, error_type = "not_started", None

    def add(message, actor):
        origins.append({"index": len(messages), "actor": actor,
                        "message_sha256": digest(message), "prefix_sha256": digest(messages)})
        messages.append(message)

    def execute(name, arguments, decision):
        decision.update(message_index=len(messages), input_prefix_sha256=digest(messages))
        decisions.append(decision)
        add({"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "function": {"name": name, "arguments": arguments}}]}, "expert_controller")
        attempted[name] = attempted.get(name, 0) + 1
        previous_sequence = ledger.sequence
        prefix_hash = digest(messages)
        # This is a real invocation, not a reconstructed or edited observation.
        executed[name] = executed.get(name, 0) + 1
        try:
            content = mapping[name](**arguments)
        except Exception as exc:
            append(output / "execution_failures.jsonl", {"task_id": task["id"], "name": name,
                   "arguments": arguments, "input_prefix_sha256": prefix_hash,
                   "error_type": type(exc).__name__, "request_receipt_ids":
                   list(range(previous_sequence + 1, ledger.sequence + 1))})
            raise
        require(isinstance(content, str), "Tool must return JSON text")
        message = {"role": "tool", "name": name, "content": content}
        record = {"actor": "actual_tool", "task_id": task["id"], "name": name,
                  "arguments": arguments, "call_ordinal": 0, "message_index": len(messages),
                  "input_prefix_sha256": prefix_hash, "output_message_sha256": digest(message),
                  "request_receipt_ids": list(range(previous_sequence + 1, ledger.sequence + 1))}
        record["request_receipt_id"] = record["request_receipt_ids"][0] if len(record["request_receipt_ids"]) == 1 else None
        append(output / "execution_receipts.jsonl", record)
        receipts.append(record)
        add(message, "actual_tool")
        payload = json.loads(content)
        require(isinstance(payload, dict), "Tool response must be an object")
        require(payload.get("status") == "ok", name + " did not succeed")
        return payload

    try:
        stopped = "search_failed"
        observed = execute("search_web", {"query": expert_query(task["question"])},
                           {"policy": "public_document_title_query_v1", "question_sha256": digest(task["question"])})
        stopped = "source_or_selection_rejected"
        # Selection intentionally cannot access metadata, source_plan, or rubric.
        url, position = select_observed_result(task["question"], observed)
        source_gate(url, metadata, source_plan)
        require(not provenance_errors({**metadata, "messages": messages}, source_plan),
                "Search exposed a reserved source")
        stopped = "read_failed"
        body = execute("read_web", {"url": url},
                       {"policy": "first_observed_public_title_match_v1", "selected_result_index": position,
                        "question_sha256": digest(task["question"]), "observation_sha256": digest(observed)})
        require(body.get("documents"), "Read returned no body")
        require(not provenance_errors({**metadata, "messages": messages}, source_plan),
                "Body is outside frozen train sources")
        stopped = "teacher_failed"
        previous_sequence = ledger.sequence
        raw = backend.generate(messages, tools)
        # AuditedTeacher already returns normalized APIBackend messages. Keep bytes.
        record = {"actor": "teacher", "name": "generate", "task_id": task["id"],
                  "message_index": len(messages), "input_prefix_sha256": digest(messages),
                  "output_message_sha256": digest(raw),
                  "request_receipt_ids": list(range(previous_sequence + 1, ledger.sequence + 1))}
        record["request_receipt_id"] = record["request_receipt_ids"][0] if len(record["request_receipt_ids"]) == 1 else None
        append(output / "execution_receipts.jsonl", record)
        receipts.append(record)
        add(raw, "teacher")
        stopped = "teacher_requested_more_tools" if raw.get("tool_calls") else "final"
    except GenerationRejected as exc:
        stopped, error_type = exc.reason, type(exc).__name__
    except Exception as exc:
        error_type = type(exc).__name__  # Never expose provider exceptions or keys.
    check = validate_final(messages, evidence_required=True)
    if stopped != "final":
        check = {**check, "valid": False, "errors": check["errors"] + ["trajectory_not_final", stopped]}
    return {**metadata, **task, "messages": messages, "protocol_version": "v2",
            "message_origins": origins, "execution_receipts": receipts, "expert_decisions": decisions,
            "stop_reason": stopped, "error_type": error_type, "mechanical_validation": check,
            "route_observed": "web", "attempted_tool_calls": attempted, "executed_tool_calls": executed,
            "proposed_tool_calls": attempted, "semantic_status": "unreviewed",
            "reviewed": False, "training_eligible": False, "on_policy": False, "controlled_prefix": True,
            "label_origin": "fixture" if fixture else LABEL_ORIGIN, "construction": CONSTRUCTION,
            "fixture": fixture, "synthetic": fixture, "teacher_identity": backend.backend.model,
            "tools": [get_json_schema(tool) for tool in tools],
            "generation_metadata": list(backend.generations),
            "web_evidence_manifest": web.manifest_records(), "web_requests_attempted": web.requests_made,
            "usage": {key: value - before_usage.get(key, 0) for key, value in backend.usage.items()},
            "latency_seconds": time.perf_counter() - start}


def collect_expert(runtime, tasks, task_plan, source_plan, output):
    metadata = validate_expert_inputs(runtime, tasks, task_plan, source_plan)
    check = preflight(runtime, tasks, task_plan, source_plan)
    require(not check["blockers"], "Expert preflight has blockers")
    output = Path(output).resolve()
    with locked(output):
        freeze_expert_inputs(output, runtime, tasks, task_plan, source_plan, check["teacher"])
        ledger = RequestLedger(output, {"teacher": task_plan["budget"]["teacher_calls"],
                                        "web": task_plan["budget"]["web_http_requests"]})
        backend = AuditedTeacher(check["teacher"], output, ledger)
        from .protocol import setup_tokenizer
        from .retrieval_v2 import RetrieverV2, make_tools
        from .web_tools import WebTools
        from .io import resolve
        tokenizer = setup_tokenizer(str(resolve(runtime["model"])))
        backend.configure_context(tokenizer, runtime["generation"]["max_context_tokens"])
        count = lambda text: len(tokenizer.encode(text, add_special_tokens=False))
        retriever = RetrieverV2(resolve(runtime["index_dir"]), runtime["retrieval"], count_tokens=count)
        require(all(c.get("group") in source_plan["train"]["source_groups"] for c in retriever.chunks),
                "Local index includes out-of-split sources")
        reserved = {row["id"] for row in rows(output / "task_reservations.jsonl")}
        for task in tasks:
            if task["id"] in reserved:
                continue
            append(output / "task_reservations.jsonl", {"id": task["id"], "question_sha256": digest(task["question"])})
            directory = output / "tasks" / hashlib.sha256(task["id"].encode()).hexdigest()[:20]
            directory.mkdir(parents=True, exist_ok=True)
            backend.task_id, backend.generations = task["id"], []
            web = WebTools({**runtime["web"], "artifact_dir": str(directory / "web")},
                           transport=AuditedTransport(output, ledger, task["id"]), count_tokens=count)
            tools = make_tools(retriever, catalog=runtime["local_tool_catalog"]) + web.make_tools()
            candidate = run_expert_task(task, metadata[task["id"]], source_plan, backend, tools, web, ledger, output)
            candidate["source_provenance_errors"] = provenance_errors(candidate, source_plan)
            atomic(directory / "candidate.json", candidate)
            append(output / "candidate_receipts.jsonl", {"id": task["id"], "sha256": digest(candidate)})
            task_http = [r for r in rows(output / "http_requests.jsonl") if r["task_id"] == task["id"]]
            if (any(r.get("http_status") in {401, 402, 429} for r in task_http)
                    or candidate["stop_reason"] == "teacher_failed"):
                break  # An account/service failure is not retried on other tasks.
        candidates = [read_json(path) for path in sorted((output / "tasks").glob("*/candidate.json"))]
        atomic(output / "candidates.jsonl", candidates, jsonl=True)
        summary = {"status": "completed_pending_review" if len(candidates) == len(tasks) else "interrupted_no_retry",
                   "planned": len(tasks), "candidates": len(candidates),
                   "reserved_tasks": len(rows(output / "task_reservations.jsonl")),
                   "unattempted_tasks": [t["id"] for t in tasks if t["id"] not in
                                         {r["id"] for r in rows(output / "task_reservations.jsonl")}],
                   "final_answers": sum(row["stop_reason"] == "final" for row in candidates),
                   "mechanically_valid": sum(row["mechanical_validation"]["valid"] for row in candidates),
                   "teacher_requests": ledger.counts["teacher"], "web_http_requests": ledger.counts["web"],
                   "automatic_retries": 0, "optimizer_updates": 0, "training_eligible": False,
                   "on_policy": False, "controlled_prefix": True}
        atomic(output / "collection_summary.json", summary)
        return summary
