"""Reviewed expert-action / teacher-answer exports, restricted to offline pilots.

This contract never relabels controlled demonstrations as on-policy rollouts.
The original teacher-only exporter and main-training eligibility are unchanged.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path

from .adaptive_collection import (atomic, digest, file_sha, index_hashes, now,
    provenance_errors, require, validate_inputs, verify_web_snapshots)
from .adaptive_protocol import initial_messages, validate_final
from .protocol import normalize_tool_calls
from .web_tools import _canonical

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "adaptive-expert-reviewed-export-v1"
CONSTRUCTION = "expert_prefix_actual_tools_teacher_completion"
LABEL_ORIGIN = "mixed_expert_actions_teacher_final"
INPUTS = ("runtime_config.json", "public_tasks.jsonl", "task_plan.json", "source_plan.json", "teacher_config.json")
AUDIT_FILES = INPUTS + ("frozen_manifest.json", "candidates.jsonl", "candidate_receipts.jsonl",
    "execution_receipts.jsonl", "request_reservations.jsonl", "generations.jsonl", "http_requests.jsonl")
ACTORS = ("system", "user", "expert_controller", "actual_tool", "expert_controller", "actual_tool", "teacher")
TOOL_NAMES = ("search_docs", "read_document", "search_web", "read_web")


def _parse(text):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, "Duplicate JSON key: " + key)
            result[key] = value
        return result
    def constant(value):
        raise ValueError("Nonfinite JSON value: " + value)
    return json.loads(text, object_pairs_hook=pairs, parse_constant=constant)


def _read(path):
    return _parse(Path(path).read_text(encoding="utf-8"))


def _rows(path):
    return [_parse(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _unique(records, field, label):
    require(all(isinstance(row, dict) and field in row for row in records), "Malformed " + label)
    result = {row[field]: row for row in records}
    require(len(result) == len(records), "Duplicate " + label)
    return result


def _hash(path, expected):
    require(isinstance(expected, str) and len(expected) == 64 and file_sha(path) == expected,
            "Frozen file hash mismatch: " + str(path))


def _load_collection(output, *, check_code):
    output = Path(output).resolve()
    inputs = {name: _rows(output / name) if name.endswith(".jsonl") else _read(output / name) for name in INPUTS}
    frozen = _read(output / "frozen_manifest.json")
    require(frozen.get("schema") == "adaptive-expert-collection-v1", "Wrong expert collection schema")
    for name, value in inputs.items():
        require(frozen.get("inputs", {}).get(name) == digest(value), "Frozen input modified: " + name)
    runtime, tasks = inputs["runtime_config.json"], inputs["public_tasks.jsonl"]
    task_plan, source_plan = inputs["task_plan.json"], inputs["source_plan.json"]
    from .adaptive_expert_collection import validate_expert_inputs
    metadata = validate_expert_inputs(runtime, tasks, task_plan, source_plan)
    require(runtime.get("protocol_version") == "v2", "Expert pilot requires explicit v2")
    require(runtime.get("local_tool_catalog") == "indexed_products_v1", "Expert pilot requires actual local catalog")
    require(task_plan.get("training_scope") == "protocol_pilot", "Expert export is protocol_pilot only")
    require(1 <= len(tasks) <= 4 and all(m["split"] == "train" and m["category"] == "web" for m in metadata.values()),
            "Expert pilot allows at most four train web tasks")
    require(frozen.get("index_sha256") == index_hashes(runtime), "Frozen index files changed")
    require(frozen.get("on_policy") is False and frozen.get("controlled_prefix") is True
            and frozen.get("automatic_retries") == 0 and frozen.get("teacher") == inputs["teacher_config.json"],
            "Frozen mixed origin or teacher configuration mismatch")
    sources = frozen.get("source_sha256")
    require(isinstance(sources, dict) and bool(sources), "Missing source code hashes")
    if check_code:
        for name, expected in sources.items():
            path = (ROOT / name).resolve()
            require(path.is_relative_to(ROOT) and not Path(name).is_absolute(), "Invalid source code path")
            _hash(path, expected)
    candidates = _rows(output / "candidates.jsonl")
    by_id = _unique(candidates, "id", "candidate id")
    require(set(by_id) == set(metadata), "Missing or extra expert candidates")
    receipts = _unique(_rows(output / "candidate_receipts.jsonl"), "id", "candidate receipt")
    require(set(receipts) == set(by_id), "Missing candidate receipts")
    for candidate in candidates:
        require(receipts[candidate["id"]].get("sha256") == digest(candidate), "Candidate receipt mismatch")
        original = output / "tasks" / hashlib.sha256(candidate["id"].encode()).hexdigest()[:20] / "candidate.json"
        require(_read(original) == candidate, "Candidate differs from recorded task file")
        require(all(candidate.get(k) == v for k, v in metadata[candidate["id"]].items()), "Candidate metadata mismatch")
        public = next(t for t in tasks if t["id"] == candidate["id"])
        require(candidate.get("question") == public["question"], "Candidate public question mismatch")
        require(candidate.get("teacher_identity") == inputs["teacher_config.json"].get("model"), "Teacher identity mismatch")
    records = {name: _rows(output / name) for name in
               ("execution_receipts.jsonl", "request_reservations.jsonl", "generations.jsonl", "http_requests.jsonl")}
    requests = _unique(records["request_reservations.jsonl"], "request_id", "request reservation")
    require(all(r.get("task_id") in metadata and r.get("kind") in {"teacher", "web"} for r in requests.values()),
            "Unplanned request reservation")
    counts = Counter(r["kind"] for r in requests.values())
    require(counts["teacher"] <= min(4, task_plan["budget"]["teacher_calls"])
            and counts["web"] <= min(8, task_plan["budget"]["web_http_requests"]), "Expert request budget exceeded")
    return inputs, frozen, candidates, records


def validate_expert_candidate(candidate, runtime, source_plan, records):
    """Verify an accepted seven-message demonstration against durable receipts."""
    require(candidate.get("construction") == CONSTRUCTION and candidate.get("label_origin") == LABEL_ORIGIN,
            "Wrong mixed demonstration origin")
    require(candidate.get("on_policy") is False and candidate.get("controlled_prefix") is True,
            "Controlled demonstrations cannot claim on-policy origin")
    require(not any(candidate.get(field) for field in ("fixture", "synthetic", "is_fixture", "synthetic_fixture")),
            "Fixtures cannot enter reviewed expert exports")
    require(candidate.get("protocol_version") == runtime.get("protocol_version") == "v2", "Expert protocol mismatch")
    require(candidate.get("split") == "train" and candidate.get("category") == "web", "Expert pilot is train web only")
    messages = candidate.get("messages")
    require(isinstance(messages, list) and len(messages) == 7, "Expert demonstration requires seven messages")
    require(messages[:2] == initial_messages(candidate["question"], "v2"), "Private metadata or SYSTEM mismatch")
    tools = candidate.get("tools")
    require(isinstance(tools, list) and tuple(t.get("function", {}).get("name") for t in tools) == TOOL_NAMES,
            "Exactly four runtime tools required")
    from transformers.utils import get_json_schema
    from .io import resolve
    from .retrieval_v2 import RetrieverV2, make_tools
    from .web_tools import WebTools, extract_question_urls
    require(runtime["retrieval"].get("mode") == "sparse" and not runtime["retrieval"].get("reranker_model"),
            "Expert offline schema validation requires sparse retrieval without reranker")
    retriever = RetrieverV2(resolve(runtime["index_dir"]), runtime["retrieval"])
    urls = extract_question_urls(candidate["question"]) if runtime["web"].get("allow_question_urls") is True else ()
    web = WebTools(runtime["web"], count_tokens=lambda text: len(text.encode()), question_urls=urls)
    actual_tools = make_tools(retriever, catalog=runtime["local_tool_catalog"]) + web.make_tools()
    require(tools == [get_json_schema(tool) for tool in actual_tools], "Stored tools differ from actual runtime schema")
    origins = candidate.get("message_origins")
    require(isinstance(origins, list) and len(origins) == 7, "Missing per-message origins")
    for index, (message, origin, actor) in enumerate(zip(messages, origins, ACTORS)):
        require(origin.get("index") == index and origin.get("actor") == actor
                and origin.get("message_sha256") == digest(message)
                and origin.get("prefix_sha256") == digest(messages[:index]), "Message origin hash or actor mismatch")
    arguments = {}
    for index, name in ((2, "search_web"), (4, "read_web")):
        message = messages[index]
        require(set(message) == {"role", "content", "tool_calls"} and message["role"] == "assistant"
                and message["content"] == "", "Expert action contains hidden content or metadata")
        calls = message["tool_calls"]
        require(isinstance(calls, list) and len(calls) == 1 and set(calls[0]) == {"type", "function"}
                and calls[0]["type"] == "function" and set(calls[0]["function"]) == {"name", "arguments"}
                and calls[0]["function"]["name"] == name, "Expected one bounded expert tool action")
        args = calls[0]["function"]["arguments"]
        field = "query" if name == "search_web" else "url"
        require(isinstance(args, dict) and set(args) == {field} and isinstance(args[field], str) and args[field].strip(),
                "Invalid expert tool arguments")
        arguments[name] = args
        observation = messages[index + 1]
        require(set(observation) == {"role", "name", "content"} and observation["role"] == "tool"
                and observation["name"] == name and isinstance(observation["content"], str),
                "Tool observation contains hidden fields or wrong tool name")
    search, read = _parse(messages[3]["content"]), _parse(messages[5]["content"])
    require(isinstance(search, dict) and isinstance(read, dict) and not search.get("error") and not read.get("error"),
            "Failed tool observation cannot be an accepted demonstration")
    results = search.get("results")
    require(isinstance(results, list) and bool(results), "Search must return actual candidates")
    chosen = _canonical(arguments["read_web"]["url"])
    require(chosen in {_canonical(result["url"]) for result in results if isinstance(result, dict) and result.get("url")},
            "Read URL was not observed in actual search")
    from .adaptive_expert_collection import expert_query, select_observed_result, source_gate
    selected, position = select_observed_result(candidate["question"], search)
    require(arguments["search_web"]["query"] == expert_query(candidate["question"])
            and arguments["read_web"]["url"] == selected, "Expert actions differ from public-only selection policy")
    source_gate(selected, candidate, source_plan)
    expected_decisions = [
        {"policy": "public_document_title_query_v1", "question_sha256": digest(candidate["question"]),
         "message_index": 2, "input_prefix_sha256": digest(messages[:2])},
        {"policy": "first_observed_public_title_match_v1", "selected_result_index": position,
         "question_sha256": digest(candidate["question"]), "observation_sha256": digest(search),
         "message_index": 4, "input_prefix_sha256": digest(messages[:4])}]
    require(candidate.get("expert_decisions") == expected_decisions, "Expert decision provenance mismatch")
    documents = read.get("documents")
    require(isinstance(documents, list) and bool(documents), "Read must return actual body documents")
    require(all(_canonical(doc.get("requested_url") or doc.get("url")) == chosen for doc in documents),
            "Observed read body has different requested URL")
    require(set(messages[6]) == {"role", "content"} and messages[6]["role"] == "assistant",
            "Teacher final contains extra fields or tool requests")
    require(candidate.get("stop_reason") == "final" and validate_final(messages, evidence_required=True)["valid"],
            "Invalid teacher final or nonverbatim citation")
    require(not provenance_errors(candidate, source_plan), "Expert observation violates source split")
    verify_web_snapshots(candidate)
    requests = _unique(records["request_reservations.jsonl"], "request_id", "request reservation")
    http = _unique(records["http_requests.jsonl"], "request_id", "HTTP receipt")
    generations = _unique(records["generations.jsonl"], "request_id", "generation receipt")
    execution = candidate.get("execution_receipts")
    require(isinstance(execution, list) and len(execution) == 3, "Missing tool/teacher execution receipts")
    expected_execution = [r for r in records["execution_receipts.jsonl"] if r.get("task_id") == candidate["id"]]
    require(execution == expected_execution, "Execution receipts differ from durable ledger")
    used = set()
    for receipt, index, name, actor, kind in zip(execution, (3, 5, 6), ("search_web", "read_web", "generate"),
                                                ("actual_tool", "actual_tool", "teacher"), ("web", "web", "teacher")):
        require(receipt.get("task_id") == candidate["id"] and receipt.get("actor") == actor
                and receipt.get("name") == name and receipt.get("message_index") == index
                and receipt.get("input_prefix_sha256") == digest(messages[:index])
                and receipt.get("output_message_sha256") == digest(messages[index]), "Execution receipt prefix/output mismatch")
        ids = receipt.get("request_receipt_ids")
        require(isinstance(ids, list) and len(ids) == 1 and receipt.get("request_receipt_id") == ids[0]
                and ids[0] not in used, "Expected exactly one distinct bounded request per action")
        used.update(ids)
        request = requests.get(ids[0], {})
        require(request.get("task_id") == candidate["id"] and request.get("kind") == kind,
                "Execution lacks matching durable request reservation")
        if kind == "web":
            require(receipt.get("arguments") == arguments[name], "Execution arguments mismatch")
            record = http.get(ids[0], {})
            operation = "search" if name == "search_web" else "fetch"
            payload = ({"query": arguments[name]["query"], "count": web.max_results, "need_content": False}
                       if name == "search_web" else {"url": arguments[name]["url"]})
            endpoint = "https://api.deepseek.com/v1/tools/" + operation
            fingerprint = digest({"url": endpoint, "method": "POST", "body_sha256": hashlib.sha256(
                json.dumps(payload, ensure_ascii=False).encode("utf-8")).hexdigest()})
            require(request.get("input_sha256") == fingerprint and record.get("url") == endpoint
                    and record.get("method") == "POST", "Actual HTTP request does not match expert query/URL")
            require(all(record.get(k) == v for k, v in request.items()) and record.get("status") == "responded"
                    and record.get("http_status") == 200, "Missing successful actual HTTP receipt")
            _hash(record.get("raw_snapshot", ""), record.get("raw_sha256"))
            if name == "search_web":
                require(search.get("search_response_sha256") == record["raw_sha256"], "Search observation HTTP binding mismatch")
            if name == "read_web":
                require(all(item.get("raw_sha256") == record["raw_sha256"]
                            for item in candidate.get("web_evidence_manifest", [])), "Read body is not from recorded HTTP response")
        else:
            record = generations.get(ids[0], {})
            require(all(record.get(k) == v for k, v in request.items()) and record.get("status") == "completed"
                    and record.get("input_sha256") == digest({"messages": messages[:6], "tools": tools})
                    and record.get("response") == messages[6], "Teacher final receipt mismatch")
            provider = record.get("provider_response") or {}
            require(provider.get("finish_reason") == "stop"
                    and normalize_tool_calls(provider.get("raw_message", {})) == messages[6], "Teacher provider response mismatch")
            require(candidate.get("generation_metadata") == [record], "Candidate generation metadata differs from ledger")
    require(used == {r["request_id"] for r in requests.values() if r.get("task_id") == candidate["id"]},
            "Unexpected extra request or automatic retry in accepted demonstration")


def _review_candidates(output, reviews_path, *, check_code):
    inputs, frozen, candidates, records = _load_collection(output, check_code=check_code)
    reviews = _rows(reviews_path)
    by_review = _unique(reviews, "id", "review id")
    require(set(by_review) == {r["id"] for r in candidates}, "Every candidate requires one review")
    accepted, rejected, reviewers, methods = [], [], set(), set()
    for candidate in candidates:
        review = by_review[candidate["id"]]
        require(review.get("candidate_sha256") == digest(candidate), "Review fingerprint mismatch")
        require(review.get("decision") in {"accept", "reject"}, "Pending review cannot be exported")
        require(review.get("independent") is True and review.get("reviewer_type") in {"ai", "human"}
                and isinstance(review.get("reviewer"), str) and review["reviewer"].strip()
                and isinstance(review.get("note"), str) and review["note"].strip(), "Independent substantive review required")
        require(not review.get("corrections"), "Mixed demonstrations cannot be edited during review")
        reviewers.add(review["reviewer"])
        methods.add(review["reviewer_type"])
        if review["decision"] == "reject":
            rejected.append({"id": candidate["id"], "review": review})
            continue
        require(all(review.get(k) == "passed" for k in ("semantic", "citations", "routing")),
                "Semantic, citation and routing reviews must separately pass")
        validate_expert_candidate(candidate, inputs["runtime_config.json"], inputs["source_plan.json"], records)
        approved = {**candidate, "reviewed": True, "training_eligible": False, "encoding_eligible": True,
            "review_provenance": {"status": "approved", "candidate_sha256": digest(candidate),
                "reviewer": review["reviewer"], "reviewer_type": review["reviewer_type"], "independent": True,
                "semantic": "passed", "citations": "passed", "routing": "passed", "note": review["note"],
                "review_file_sha256": file_sha(reviews_path)}}
        accepted.append(approved)
    require(bool(accepted), "No accepted expert demonstration to encode")
    return inputs, frozen, accepted, rejected, sorted(reviewers), "+".join(sorted(methods))


def export_reviewed_expert(output, reviews_path, destination):
    output, reviews_path, destination = Path(output).resolve(), Path(reviews_path).resolve(), Path(destination).resolve()
    require(not destination.exists(), "Expert export output exists; refusing overwrite")
    inputs, frozen, accepted, rejected, reviewers, method = _review_candidates(output, reviews_path, check_code=True)
    hashes = {name: file_sha(output / name) for name in AUDIT_FILES}
    destination.mkdir(parents=True, exist_ok=False)
    atomic(destination / "train.sft.jsonl", accepted, jsonl=True)
    atomic(destination / "dev.sft.jsonl", [], jsonl=True)
    atomic(destination / "rejected.jsonl", rejected, jsonl=True)
    for name in ("runtime_config.json", "source_plan.json"):
        (destination / name).write_bytes((output / name).read_bytes())
    missing = len(inputs["public_tasks.jsonl"]) - len(accepted)
    manifest = {"schema": SCHEMA, "status": "reviewed_ready", "construction": CONSTRUCTION,
        "label_origin": LABEL_ORIGIN, "on_policy": False, "controlled_prefix": True,
        "training_scope": "protocol_pilot", "training_eligible": False, "main_training_eligible": False,
        "encoding_eligible": True, "quota_deficits": {"train": {"web": missing} if missing else {}, "dev": {}},
        "files": {name: file_sha(destination / name) for name in ("train.sft.jsonl", "dev.sft.jsonl")},
        "runtime_sha256": file_sha(destination / "runtime_config.json"),
        "source_plan_sha256": file_sha(destination / "source_plan.json"), "index_sha256": frozen["index_sha256"],
        "collection_path": str(output), "audit_files_sha256": hashes,
        "reviews_path": str(reviews_path), "reviews_sha256": file_sha(reviews_path),
        "review_summary": {"approved": True, "train_count": len(accepted), "dev_count": 0,
            "fixture_count": 0, "rejected_count": len(rejected), "reviewer_ids": reviewers, "review_method": method},
        "accepted_total": len(accepted), "planned_total": len(inputs["public_tasks.jsonl"]),
        "sealed_test_opened": False, "automatic_retries": 0, "optimizer_updates": 0, "exported_at": now(),
        "scope": "Controlled demonstrations for offline protocol/mask checks only; no main SFT authorization."}
    atomic(destination / "manifest.json", manifest)
    load_reviewed_expert(destination / "manifest.json")
    return manifest


def load_reviewed_expert(manifest_path):
    """Validate the separate pilot contract; never allow main-training promotion."""
    manifest_path = Path(manifest_path).resolve()
    directory = manifest_path.parent
    manifest = _read(manifest_path)
    require(manifest.get("schema") == SCHEMA and manifest.get("status") == "reviewed_ready", "Wrong expert export schema/status")
    require(manifest.get("training_scope") == "protocol_pilot" and manifest.get("training_eligible") is False
            and manifest.get("main_training_eligible") is False and manifest.get("encoding_eligible") is True,
            "Expert export is preflight-only; cannot be promoted to main SFT")
    require(manifest.get("construction") == CONSTRUCTION and manifest.get("label_origin") == LABEL_ORIGIN
            and manifest.get("on_policy") is False and manifest.get("controlled_prefix") is True,
            "Mixed expert origin must remain explicit")
    require(set(manifest.get("files", {})) == {"train.sft.jsonl", "dev.sft.jsonl"}, "Expert export requires train/dev file binding")
    for name, expected in manifest["files"].items():
        _hash(directory / name, expected)
    for name, key in (("runtime_config.json", "runtime_sha256"), ("source_plan.json", "source_plan_sha256")):
        _hash(directory / name, manifest.get(key))
    output = Path(manifest["collection_path"])
    require(set(manifest.get("audit_files_sha256", {})) == set(AUDIT_FILES), "Incomplete expert audit file binding")
    for name, expected in manifest["audit_files_sha256"].items():
        _hash(output / name, expected)
    reviews_path = Path(manifest["reviews_path"])
    _hash(reviews_path, manifest.get("reviews_sha256"))
    inputs, frozen, accepted, rejected, reviewers, method = _review_candidates(output, reviews_path, check_code=False)
    require(_read(directory / "runtime_config.json") == inputs["runtime_config.json"]
            and _read(directory / "source_plan.json") == inputs["source_plan.json"], "Export runtime/source plan differs from collection")
    require(manifest.get("index_sha256") == frozen["index_sha256"], "Expert index binding mismatch")
    rows = {split: _rows(directory / (split + ".sft.jsonl")) for split in ("train", "dev")}
    require(rows == {"train": accepted, "dev": []}, "Export rows differ from reviewed original expert trajectories")
    expected_review = {"approved": True, "train_count": len(accepted), "dev_count": 0, "fixture_count": 0,
        "rejected_count": len(rejected), "reviewer_ids": reviewers, "review_method": method}
    require(manifest.get("review_summary") == expected_review, "Expert review summary mismatch")
    missing = len(inputs["public_tasks.jsonl"]) - len(accepted)
    require(manifest.get("quota_deficits") == {"train": {"web": missing} if missing else {}, "dev": {}}, "Expert quota deficit mismatch")
    return manifest, inputs["runtime_config.json"], inputs["source_plan.json"], rows
