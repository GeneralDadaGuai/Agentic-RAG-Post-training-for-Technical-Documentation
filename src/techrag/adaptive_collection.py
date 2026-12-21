"""Bounded adaptive SFT collection and explicit review export.

No network or file writes occur on import or preflight. Live runs reserve each
request durably before sending; a reserved task is never automatically repeated.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import unquote_plus, urlsplit, urlunsplit

from .io import resolve

CATEGORIES = {"direct", "local", "web", "combined", "clarification"}
SPLITS = {"train", "dev"}


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     allow_nan=False).encode()).hexdigest()


def file_sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rows(path):
    path = Path(path)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()] if path.exists() else []


def require(condition, message):
    if not condition:
        raise ValueError(message)


def atomic(path, value, jsonl=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    content = ("".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in value)
               if jsonl else json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def append(path, value):
    with Path(path).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def strings(value, field, *, nonempty=True):
    require(isinstance(value, list) and all(isinstance(x, str) and x.strip() for x in value)
            and len(set(value)) == len(value) and (bool(value) or not nonempty),
            field + " must be a unique string list")
    return set(value)


def source_group_url_key(url, plan):
    """Group known tracking variants; never rewrite requested/authorized URLs."""
    from .web_tools import _canonical
    canonical = _canonical(url)
    policy = plan.get("url_grouping_policy", "exact_v1")
    require(policy in {"exact_v1", "aliyun_tracking_v1"}, "Unknown URL grouping policy")
    if policy == "exact_v1":
        return canonical
    parts = urlsplit(canonical)
    if parts.hostname != "help.aliyun.com" or not parts.path.startswith("/zh/model-studio/"):
        return canonical
    # Preserve non-tracking fields verbatim, including their order, encoding,
    # blank values, duplicates and semantic parameters such as mode/version.
    fields = parts.query.split("&") if parts.query else []
    def tracking(field):
        key = unquote_plus(field.partition("=")[0])
        return key == "spm" or key.startswith("utm_")
    retained = [field for field in fields if not tracking(field)]
    if len(retained) == len(fields):
        return canonical
    result = urlunsplit((parts.scheme, parts.netloc, parts.path, "&".join(retained), ""))
    if retained and not "&".join(retained):
        result += "?"
    return result


def validate_sources(plan):
    require(plan.get("frozen") is True, "Source plan must be frozen")
    require(plan.get("url_grouping_policy", "exact_v1") in {"exact_v1", "aliyun_tracking_v1"},
            "Unknown URL grouping policy")
    excluded_groups = strings(plan.get("excluded_groups", []), "excluded_groups", nonempty=False)
    excluded_facts = strings(plan.get("excluded_fact_families", []), "excluded_fact_families", nonempty=False)
    for split in SPLITS:
        require(isinstance(plan.get(split), dict), "Missing source-plan split " + split)
        groups = strings(plan[split].get("source_groups"), split + ".source_groups")
        facts = strings(plan[split].get("fact_families"), split + ".fact_families")
        require(not groups & excluded_groups and not facts & excluded_facts,
                "Excluded source/fact family assigned to " + split)
    for key in ("source_groups", "fact_families"):
        require(not set(plan["train"][key]) & set(plan["dev"][key]), "Train/dev overlap: " + key)
    url_groups, doc_groups = {}, {}
    for source in plan.get("sources", []):
        group = source.get("group")
        require(isinstance(group, str) and group.strip(), "Invalid source group")
        for key, mapping in (("urls", url_groups), ("doc_ids", doc_groups)):
            for value in source.get(key, []):
                value = source_group_url_key(value, plan) if key == "urls" else value
                require(value not in mapping or mapping[value] == group, "Source assigned to multiple groups")
                mapping[value] = group
    return url_groups, doc_groups


def validate_inputs(runtime, tasks, task_plan, source_plan):
    from .adaptive_protocol import validate_protocol_version
    from .retrieval_v2 import validate_local_tool_catalog
    validate_protocol_version(runtime.get("protocol_version", "v1"))
    validate_local_tool_catalog(runtime.get("local_tool_catalog", "none"))
    validate_sources(source_plan)
    require(task_plan.get("frozen") is True, "Task plan must be frozen")
    require(task_plan.get("training_scope", "protocol_pilot") in {"protocol_pilot", "main_sft"},
            "Unknown training scope")
    budget = task_plan.get("budget", {})
    for name, maximum in (("teacher_calls", 1000), ("web_http_requests", 1000), ("max_tasks", 64)):
        value = budget.get(name)
        require(type(value) is int and 0 <= value <= maximum, "Invalid bounded budget: " + name)
    require(0 < len(tasks) <= budget["max_tasks"], "Task count exceeds pilot cap")
    require(all(isinstance(t, dict) and set(t) == {"id", "question"} and
                all(isinstance(v, str) and v.strip() for v in t.values()) for t in tasks),
            "Public tasks accept only nonempty id and question")
    ids = [task["id"] for task in tasks]
    require(len(ids) == len(set(ids)), "Duplicate task ids")
    metadata = task_plan.get("tasks", [])
    require(len(metadata) == len(tasks) and {t.get("id") for t in metadata} == set(ids),
            "Public/task-plan ids differ")
    require(len({t["id"] for t in metadata}) == len(metadata), "Duplicate planned ids")
    counts = {s: Counter() for s in SPLITS}
    questions = set()
    for task, meta in ((t, next(m for m in metadata if m["id"] == t["id"])) for t in tasks):
        split = meta.get("split")
        require(split in SPLITS, "Test/sealed tasks cannot be collected")
        require(meta.get("category") in CATEGORIES, "Unknown task category")
        groups = strings(meta.get("source_groups"), "task.source_groups")
        require(groups <= set(source_plan[split]["source_groups"]), "Task source group outside split")
        fact = meta.get("fact_family")
        require(isinstance(fact, str) and fact in source_plan[split]["fact_families"],
                "Task fact family outside split")
        require(type(meta.get("evidence_required")) is bool, "evidence_required must be explicit bool")
        question = " ".join(task["question"].split()).casefold()
        require(question not in questions, "Duplicate normalized question")
        questions.add(question)
        counts[split][meta["category"]] += 1
    quotas = task_plan.get("quotas", {})
    require(set(quotas) <= SPLITS, "Invalid quota split")
    for split in SPLITS:
        expected = quotas.get(split, {})
        require(set(expected) <= CATEGORIES and all(type(v) is int and v >= 0 for v in expected.values()),
                "Invalid category quotas")
        require(dict(counts[split]) == {k: v for k, v in expected.items() if v}, "Task/quota mismatch: " + split)
    require(runtime.get("generation", {}).get("automatic_retries") == 0, "Automatic retries must be zero")
    require(type(runtime["generation"].get("max_tool_calls")) is int and
            0 <= runtime["generation"]["max_tool_calls"] <= 12, "Invalid per-task tool budget")
    require(type(runtime["generation"].get("max_context_tokens")) is int and
            1024 <= runtime["generation"]["max_context_tokens"] <= 131072,
            "Explicit bounded max_context_tokens is required")
    require(runtime.get("retrieval", {}).get("mode") == "sparse", "Pilot supports frozen local sparse index")
    teacher = task_plan.get("teacher", {})
    require(isinstance(teacher, dict), "Teacher configuration must be an object")
    require(not set(teacher) & {"api_key", "key", "token", "authorization"}, "Do not put credentials in configuration")
    return {t["id"]: t for t in metadata}


def teacher_settings(task_plan):
    configured = dict(task_plan.get("teacher", {}))
    model = configured.get("model") or os.environ.get("TEACHER_MODEL", "").strip()
    endpoint = configured.get("base_url") or os.environ.get("TEACHER_BASE_URL", "").strip()
    if endpoint:
        parsed = urlsplit(endpoint)
        require(parsed.scheme == "https" and parsed.hostname and not parsed.username and
                not parsed.password and not parsed.query and not parsed.fragment,
                "Teacher endpoint must be HTTPS without credentials or query")
    maximum = configured.get("max_output_tokens", 1600)
    timeout = configured.get("timeout_seconds", 90)
    require(type(maximum) is int and 1 <= maximum <= 8192, "Invalid teacher token limit")
    require(isinstance(timeout, (int, float)) and not isinstance(timeout, bool) and 0 < timeout <= 180,
            "Invalid teacher timeout")
    return {"model": model, "base_url": endpoint, "max_output_tokens": maximum,
            "timeout_seconds": timeout, "extra_body": configured.get("extra_body", {})}


def preflight(runtime, tasks, task_plan, source_plan):
    from .web_tools import WebTools, required_env_vars
    validate_inputs(runtime, tasks, task_plan, source_plan)
    teacher = teacher_settings(task_plan)
    blockers = []
    for name in ("model", "base_url"):
        if not teacher[name]:
            blockers.append("teacher_" + name + "_not_explicit")
    required = list(dict.fromkeys(["TEACHER_API_KEY"] + required_env_vars(runtime["web"])))
    presence = {name: bool(os.environ.get(name, "").strip()) for name in required}
    blockers.extend(name + "_not_set" for name, value in presence.items() if not value)
    for name in ("model", "index_dir", "dev_index_dir"):
        if not runtime.get(name) or not resolve(runtime[name]).is_dir():
            blockers.append("missing_" + name)
    index_fingerprints = None
    if not any("missing_" + name in blockers for name in ("index_dir", "dev_index_dir")):
        for split in SPLITS:
            directory = resolve(runtime["dev_index_dir"] if split == "dev" else runtime["index_dir"])
            for name in ("chunks.jsonl", "manifest.json"):
                require((directory / name).is_file(), "Missing frozen index artifact: " + split + "/" + name)
            chunks = rows(directory / "chunks.jsonl")
            require(bool(chunks) and all(chunk.get("group") in source_plan[split]["source_groups"] for chunk in chunks),
                    "Local index exposes sources outside " + split)
        index_fingerprints = index_hashes(runtime)
    WebTools(runtime["web"], count_tokens=lambda text: len(text.encode()))
    return {"status": "ready_for_bounded_collection" if not blockers else "configuration_incomplete",
            "blockers": blockers, "credential_presence": presence,
            "teacher": teacher, "tasks": len(tasks), "budget": task_plan["budget"],
            "index_sha256": index_fingerprints,
            "training_scope": task_plan.get("training_scope", "protocol_pilot"),
            "external_requests": 0, "model_generations": 0, "optimizer_updates": 0,
            "automatic_retries": 0, "training_eligible": False}


class RequestLedger:
    def __init__(self, output, caps):
        self.path = Path(output) / "request_reservations.jsonl"
        self.caps = dict(caps)
        previous = rows(self.path)
        self.counts = Counter(row["kind"] for row in previous)
        require(all(self.counts[k] <= caps[k] for k in caps), "Persisted requests exceed budget")
        self.sequence = len(previous)

    def reserve(self, kind, task_id, fingerprint):
        from .adaptive_agent import GenerationRejected
        if self.counts[kind] >= self.caps[kind]:
            raise GenerationRejected(kind + "_global_budget_exhausted")
        self.sequence += 1
        item = {"request_id": self.sequence, "kind": kind, "task_id": task_id,
                "input_sha256": fingerprint, "reserved_at": now()}
        append(self.path, item)  # fsync happens before any request.
        self.counts[kind] += 1
        return item


class AuditedTeacher:
    def __init__(self, settings, output, ledger):
        from openai import OpenAI
        from .agent import APIBackend
        from .adaptive_agent import GenerationRejected
        self.output, self.ledger, self.task_id = Path(output), ledger, None
        self.generations, self.current_response = [], None
        self.context_tokenizer, self.max_context_tokens = None, None
        backend = APIBackend.__new__(APIBackend)
        backend.model = settings["model"]
        backend.max_output_tokens = settings["max_output_tokens"]
        backend.extra_body = settings["extra_body"]
        backend.usage = {"input_tokens": 0, "output_tokens": 0}
        client = OpenAI(api_key=os.environ["TEACHER_API_KEY"], base_url=settings["base_url"],
                        timeout=settings["timeout_seconds"], max_retries=0)
        def create(**kwargs):
            response = client.chat.completions.create(**kwargs)
            usage = response.usage
            self.current_response = {"finish_reason": response.choices[0].finish_reason,
                "model": response.model,
                "usage": usage.model_dump() if usage else None,
                "raw_message": response.choices[0].message.model_dump(exclude_none=True)}
            if response.choices[0].finish_reason not in {"stop", "tool_calls"}:
                if usage:
                    backend.usage["input_tokens"] += usage.prompt_tokens
                    backend.usage["output_tokens"] += usage.completion_tokens
                raise GenerationRejected("teacher_generation_without_stop")
            return response
        backend.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        self.backend = backend
        self.usage = backend.usage

    def configure_context(self, tokenizer, maximum):
        require(type(maximum) is int and 1024 <= maximum <= 131072, "Invalid teacher policy-context cap")
        self.context_tokenizer, self.max_context_tokens = tokenizer, maximum

    def generate(self, messages, tools):
        from transformers.utils import get_json_schema
        from .adaptive_agent import GenerationRejected
        require(self.context_tokenizer is not None and self.max_context_tokens is not None,
                "Teacher context guard must be configured before generation")
        input_tokens = len(self.context_tokenizer.apply_chat_template(messages, tools=tools, tokenize=True,
            add_generation_prompt=True, enable_thinking=False, return_dict=False))
        if input_tokens + self.backend.max_output_tokens > self.max_context_tokens:
            raise GenerationRejected("context_budget_exhausted")
        reservation = self.ledger.reserve("teacher", self.task_id,
            digest({"messages": messages, "tools": [get_json_schema(t) for t in tools]}))
        self.current_response = None
        record = {**reservation, "started_at": now(), "policy_tokenizer_input_tokens": input_tokens,
                  "policy_context_cap": self.max_context_tokens,
                  "reserved_output_tokens": self.backend.max_output_tokens}
        try:
            message = self.backend.generate(messages, tools)
            complete_tokens = len(self.context_tokenizer.apply_chat_template(messages + [message], tools=tools,
                tokenize=True, enable_thinking=False, return_dict=False))
            record["policy_tokenizer_complete_tokens"] = complete_tokens
            # The provider tokenizer can differ from Qwen's. Certify the actual
            # returned trajectory too, without truncating a tool call or final.
            if complete_tokens > self.max_context_tokens:
                raise GenerationRejected("teacher_generation_context_overflow")
            record.update(status="completed", response=message)
            return message
        except Exception as exc:
            record.update(status="failed_no_retry", error_type=type(exc).__name__)
            raise
        finally:
            record.update(finished_at=now(), provider_response=self.current_response)
            append(self.output / "generations.jsonl", record)
            self.generations.append(record)


class AuditedTransport:
    def __init__(self, output, ledger, task_id, transport=None):
        from .web_tools import _transport
        self.output, self.ledger, self.task_id = Path(output), ledger, task_id
        self.transport = transport or _transport

    def __call__(self, url, **kwargs):
        # Headers and exceptions are deliberately never persisted.
        reservation = self.ledger.reserve("web", self.task_id,
            digest({"url": url, "method": kwargs.get("method", "GET"),
                    "body_sha256": hashlib.sha256(kwargs.get("body", b"")).hexdigest()}))
        record = {**reservation, "url": url, "method": kwargs.get("method", "GET")}
        try:
            response = self.transport(url, **kwargs)
            body = response.get("body")
            require(isinstance(body, bytes), "Transport body must be bytes")
            content_sha = hashlib.sha256(body).hexdigest()
            snapshot = self.output / "http_snapshots" / (content_sha + ".raw")
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            if snapshot.exists():
                require(snapshot.read_bytes() == body, "HTTP snapshot hash mismatch")
            else:
                with snapshot.open("xb") as handle:
                    handle.write(body)
                    handle.flush()
                    os.fsync(handle.fileno())
            record.update(status="responded", http_status=response.get("status"),
                          raw_sha256=content_sha, raw_snapshot=str(snapshot),
                          content_type=response.get("headers", {}).get("content-type"))
            return response
        except Exception as exc:
            record.update(status="failed_no_retry", error_type=type(exc).__name__)
            raise
        finally:
            record["finished_at"] = now()
            append(self.output / "http_requests.jsonl", record)


@contextmanager
def locked(output):
    import fcntl
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".collection.lock").open("a") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def index_hashes(runtime):
    result = {}
    for split in sorted(SPLITS):
        directory = resolve(runtime["dev_index_dir"] if split == "dev" else runtime["index_dir"])
        result[split] = {name: file_sha(directory / name) for name in ("chunks.jsonl", "manifest.json")}
    return result


def code_hashes():
    return {name: file_sha(Path(__file__).parent / name) for name in
            ("adaptive_collection.py", "adaptive_agent.py", "adaptive_protocol.py", "agent.py",
             "protocol.py", "web_tools.py", "retrieval_v2.py", "retrieval.py")}


def freeze_inputs(output, runtime, tasks, task_plan, source_plan, teacher):
    inputs = {"runtime_config.json": runtime, "public_tasks.jsonl": tasks,
              "task_plan.json": task_plan, "source_plan.json": source_plan}
    spec = {"schema": "adaptive-collection-v1", "inputs": {k: digest(v) for k, v in inputs.items()},
            "teacher": teacher, "automatic_retries": 0,
            "index_sha256": index_hashes(runtime), "source_sha256": code_hashes()}
    path = output / "collection_manifest.json"
    if path.exists():
        require(read_json(path) == spec, "Frozen collection inputs changed; use a new output directory")
        for name, value in inputs.items():
            actual = rows(output / name) if name.endswith(".jsonl") else read_json(output / name)
            require(actual == value, "Frozen copy changed: " + name)
    else:
        require(not any(output.glob("*.json*")), "Refusing nonempty unfrozen output")
        for name, value in inputs.items():
            atomic(output / name, value, jsonl=name.endswith(".jsonl"))
        atomic(path, spec)


def provenance_errors(candidate, source_plan):
    url_groups, doc_groups = validate_sources(source_plan)
    allowed = set(source_plan[candidate["split"]]["source_groups"])
    errors = []
    excluded = set(source_plan.get("excluded_groups", []))
    for message in candidate["messages"]:
        if message.get("role") != "tool":
            continue
        try:
            payload = json.loads(message["content"])
        except (ValueError, KeyError, TypeError):
            errors.append("malformed_observation")
            continue
        for document in payload.get("documents", []):
            if document.get("source_type") == "web" or str(document.get("chunk_id", "")).startswith("web:"):
                try:
                    group = url_groups.get(source_group_url_key(document.get("requested_url") or document.get("url"), source_plan))
                except ValueError:
                    group = None
            else:
                group = document.get("group") or doc_groups.get(document.get("doc_id"))
            if group not in allowed:
                errors.append("observation_source_group_not_declared")
        for result in payload.get("results", []):
            try:
                group = url_groups.get(source_group_url_key(result.get("url"), source_plan))
            except ValueError:
                group = None
            if group in excluded or (group is not None and group not in source_plan[candidate["split"]]["source_groups"]):
                errors.append("heldout_navigation_source_observed")
    return sorted(set(errors))


def verify_web_snapshots(candidate):
    manifests = {item["chunk_id"]: item for item in candidate.get("web_evidence_manifest", [])}
    for message in candidate["messages"]:
        if message.get("role") != "tool":
            continue
        payload = json.loads(message["content"])
        for document in payload.get("documents", []):
            if not str(document.get("chunk_id", "")).startswith("web:"):
                continue
            record = manifests.get(document["chunk_id"])
            require(record is not None, "Web document lacks actual HTTP evidence manifest")
            for kind in ("raw", "text"):
                path = record.get(kind + "_snapshot")
                require(isinstance(path, str) and Path(path).is_file(), "Missing web snapshot")
                require(file_sha(path) == record[kind + "_sha256"], "Web snapshot hash mismatch")
            require(hashlib.sha256(document["text"].encode()).hexdigest() == record["text_sha256"],
                    "Visible web body differs from recorded snapshot")


def summarize(output, tasks, task_plan):
    candidates = [read_json(path) for path in sorted((output / "tasks").glob("*/candidate.json"))]
    order = {task["id"]: i for i, task in enumerate(tasks)}
    candidates.sort(key=lambda row: order[row["id"]])
    atomic(output / "candidates.jsonl", candidates, jsonl=True)
    previous = {row["id"]: row for row in rows(output / "reviews.jsonl")}
    queue = []
    for row in candidates:
        default = {"id": row["id"], "candidate_sha256": digest(row), "decision": "pending",
                   "reviewer": "", "reviewer_type": "", "independent": False,
                   "semantic": "pending", "citations": "pending", "routing": "pending", "note": ""}
        queue.append(previous.get(row["id"], default))
    atomic(output / "reviews.jsonl", queue, jsonl=True)
    reservations = rows(output / "task_reservations.jsonl")
    done = {row["id"] for row in candidates}
    incomplete = [row["id"] for row in reservations if row["id"] not in done]
    unattempted = [task["id"] for task in tasks if task["id"] not in {r["id"] for r in reservations}]
    requests = Counter(row["kind"] for row in rows(output / "request_reservations.jsonl"))
    summary = {"status": "collected_pending_review" if not incomplete and not unattempted else "incomplete_no_automatic_retry",
               "candidate_count": len(candidates), "planned_count": len(tasks),
               "missing_candidate_ids": incomplete + unattempted,
               "reserved_incomplete_ids": incomplete, "unattempted_ids": unattempted,
               "teacher_requests_reserved": requests["teacher"], "web_requests_reserved": requests["web"],
               "automatic_retries": 0, "training_eligible": False,
               "quotas": task_plan["quotas"], "optimizer_updates": 0}
    atomic(output / "collection_summary.json", summary)
    return summary


def collect(runtime, tasks, task_plan, source_plan, output, *, backend_factory=None,
            tool_factory=None):
    """Collect once; injected factories are solely for isolated offline tests."""
    injected_fixture = backend_factory is not None or tool_factory is not None
    check = preflight(runtime, tasks, task_plan, source_plan)
    require(not check["blockers"], "Collection blocked: " + ", ".join(check["blockers"]))
    metadata = validate_inputs(runtime, tasks, task_plan, source_plan)
    output = Path(output)
    with locked(output):
        freeze_inputs(output, runtime, tasks, task_plan, source_plan, check["teacher"])
        ledger = RequestLedger(output, {"teacher": task_plan["budget"]["teacher_calls"],
                                        "web": task_plan["budget"]["web_http_requests"]})
        factory = backend_factory or AuditedTeacher
        backend = factory(check["teacher"], output, ledger)
        if tool_factory is None:
            from .protocol import setup_tokenizer
            from .retrieval_v2 import RetrieverV2, make_tools
            tokenizer = setup_tokenizer(str(resolve(runtime["model"])))
            if isinstance(backend, AuditedTeacher):
                backend.configure_context(tokenizer, runtime["generation"]["max_context_tokens"])
            count_tokens = lambda value: len(tokenizer.encode(value, add_special_tokens=False))
            retrievers = {split: RetrieverV2(resolve(runtime["dev_index_dir"] if split == "dev" else runtime["index_dir"]),
                          runtime["retrieval"], count_tokens=count_tokens) for split in SPLITS}
            for split, retriever in retrievers.items():
                require(all(chunk.get("group") in source_plan[split]["source_groups"] for chunk in retriever.chunks),
                        "Local index exposes sources outside " + split)
            def tool_factory(task, directory, ledger):
                from .web_tools import WebTools, extract_question_urls
                urls = extract_question_urls(task["question"]) if runtime["web"].get("allow_question_urls") is True else ()
                web = WebTools({**runtime["web"], "artifact_dir": str(directory / "web")},
                    transport=AuditedTransport(output, ledger, task["id"]), count_tokens=count_tokens,
                    question_urls=urls)
                return make_tools(retrievers[metadata[task["id"]]["split"]],
                                  catalog=runtime.get("local_tool_catalog", "none")) + web.make_tools(), web
        from transformers.utils import get_json_schema
        from .adaptive_agent import run_adaptive_agent
        reserved = {row["id"] for row in rows(output / "task_reservations.jsonl")}
        for task in tasks:
            if task["id"] in reserved:
                continue  # Includes crashed/ambiguous attempts; never auto-reissue.
            if ledger.counts["teacher"] >= ledger.caps["teacher"]:
                break
            directory = output / "tasks" / hashlib.sha256(task["id"].encode()).hexdigest()[:20]
            directory.mkdir(parents=True, exist_ok=True)
            append(output / "task_reservations.jsonl", {"id": task["id"], "reserved_at": now()})
            backend.task_id, backend.generations = task["id"], []
            try:
                tools, web = tool_factory(task, directory, ledger)
                result = run_adaptive_agent(task["question"], backend, tools,
                    max_tool_calls=runtime["generation"]["max_tool_calls"],
                    protocol_version=runtime.get("protocol_version", "v1"),
                    evidence_required=metadata[task["id"]]["evidence_required"])
                candidate = {**metadata[task["id"]], "question": task["question"], **result,
                             "tools": [get_json_schema(tool) for tool in tools],
                             "generation_metadata": backend.generations,
                             "web_evidence_manifest": web.manifest_records(),
                             "web_requests_attempted": web.requests_made,
                             "synthetic": injected_fixture, "fixture": injected_fixture,
                             "label_origin": "fixture" if injected_fixture else "teacher_generated",
                             "reviewed": False, "training_eligible": False,
                             "construction": "teacher_policy_actual_host_tools",
                             "teacher_identity": check["teacher"]["model"]}
                candidate["source_provenance_errors"] = provenance_errors(candidate, source_plan)
                atomic(directory / "candidate.json", candidate)
                append(output / "candidate_receipts.jsonl", {"id": candidate["id"], "sha256": digest(candidate)})
                if result["stop_reason"] == "backend_error":
                    break
            except Exception as exc:
                atomic(directory / "failed.json", {"id": task["id"], "error_type": type(exc).__name__,
                       "status": "failed_no_retry", "finished_at": now()})
                break
        return summarize(output, tasks, task_plan)


def export_reviewed(output, reviews_path, destination):
    from .adaptive_protocol import initial_messages, validate_final
    output, destination = Path(output), Path(destination)
    source_plan, runtime = read_json(output / "source_plan.json"), read_json(output / "runtime_config.json")
    task_plan, tasks = read_json(output / "task_plan.json"), rows(output / "public_tasks.jsonl")
    metadata = validate_inputs(runtime, tasks, task_plan, source_plan)
    frozen = read_json(output / "collection_manifest.json")
    for name, value in (("runtime_config.json", runtime), ("source_plan.json", source_plan),
                        ("task_plan.json", task_plan), ("public_tasks.jsonl", tasks)):
        require(frozen["inputs"][name] == digest(value), "Frozen input modified: " + name)
    require(frozen["index_sha256"] == index_hashes(runtime), "Frozen index files changed")
    require(frozen["source_sha256"] == code_hashes(), "Collection code changed; audit before export")
    summary = read_json(output / "collection_summary.json")
    require(not summary["missing_candidate_ids"], "Unresolved/incomplete candidate attempts cannot be exported ready")
    candidates = rows(output / "candidates.jsonl")
    receipts = rows(output / "candidate_receipts.jsonl")
    receipt_map = {r["id"]: r["sha256"] for r in receipts}
    require(len(receipt_map) == len(receipts) == len(candidates), "Missing/duplicate candidate receipts")
    require(len(candidates) == len(tasks) and {r["id"] for r in candidates} == set(metadata),
            "Missing/duplicate candidates")
    reviews = rows(reviews_path)
    by_review = {r.get("id"): r for r in reviews}
    require(len(reviews) == len(by_review) == len(candidates) and set(by_review) == set(metadata),
            "Every candidate requires exactly one review")
    accepted, rejected, reviewers, methods = [], [], set(), set()
    for row in candidates:
        review = by_review[row["id"]]
        original = read_json(output / "tasks" / hashlib.sha256(row["id"].encode()).hexdigest()[:20] / "candidate.json")
        require(original == row and receipt_map.get(row["id"]) == digest(row),
                "Candidate differs from original recorded trajectory")
        require(all(row.get(k) == v for k, v in metadata[row["id"]].items()), "Candidate metadata differs from task plan")
        require(review.get("candidate_sha256") == digest(row), "Review fingerprint mismatch")
        require(review.get("decision") in {"accept", "reject"}, "Pending/unknown review prevents ready export")
        require(isinstance(review.get("reviewer"), str) and review["reviewer"].strip(), "Reviewer identifier required")
        require(review.get("reviewer_type") in {"human", "ai"} and review.get("independent") is True,
                "Independent human or AI review is required")
        require(isinstance(review.get("note"), str) and review["note"].strip(), "Substantive review note required")
        require(not review.get("corrections"), "Original trajectories cannot be edited during review")
        reviewers.add(review["reviewer"])
        methods.add(review["reviewer_type"])
        if review["decision"] == "reject":
            rejected.append({"id": row["id"], "review": review})
            continue
        require(all(review.get(key) == "passed" for key in ("semantic", "citations", "routing")),
                "Accepted candidate must pass separate semantic/citation/routing reviews")
        require(not row.get("fixture") and not row.get("synthetic") and
                row.get("label_origin") == "teacher_generated" and
                row.get("construction") == "teacher_policy_actual_host_tools",
                "Fixture/non-authentic trajectories cannot be exported")
        require(row.get("protocol_version", "v1") == runtime.get("protocol_version", "v1"),
                "Candidate/runtime protocol mismatch")
        require(row["messages"][:2] == initial_messages(row["question"], runtime.get("protocol_version", "v1")),
                "Private metadata or system mismatch")
        require(row["stop_reason"] == "final" and validate_final(row["messages"], row["evidence_required"])["valid"],
                "Accepted candidate failed mechanical validation")
        require(not provenance_errors(row, source_plan), "Observation source groups violate frozen plan")
        verify_web_snapshots(row)
        require(row.get("tools") and row.get("generation_metadata"), "Missing execution provenance")
        approved = {**row, "reviewed": True, "training_eligible": True,
                    "review_provenance": {"status": "approved", "candidate_sha256": digest(row),
                        "reviewer": review["reviewer"], "reviewer_type": review["reviewer_type"],
                        "independent": True, "semantic": "passed", "citations": "passed", "routing": "passed",
                        "note": review["note"], "review_file_sha256": file_sha(reviews_path)}}
        accepted.append(approved)
    by_split = {split: [row for row in accepted if row["split"] == split] for split in SPLITS}
    require(all(by_split.values()), "Both nonempty train and dev accepted trajectories are required")
    for field in ("source_groups", "fact_family"):
        def values(split):
            return {value for row in by_split[split] for value in
                    (row[field] if field == "source_groups" else [row[field]])}
        require(not values("train") & values("dev"), "Accepted source/fact overlap")
    destination.mkdir(parents=True, exist_ok=False)
    for split in sorted(SPLITS):
        atomic(destination / (split + ".sft.jsonl"), by_split[split], jsonl=True)
    # Preserve exact bytes for manifest SHA binding to the collector runtime.
    for name in ("runtime_config.json", "source_plan.json"):
        (destination / name).write_bytes((output / name).read_bytes())
    atomic(destination / "rejected.jsonl", rejected, jsonl=True)
    deficits = {}
    for split in SPLITS:
        counts = Counter(row["category"] for row in by_split[split])
        deficits[split] = {key: value - counts[key] for key, value in task_plan["quotas"].get(split, {}).items()
                           if value > counts[key]}
    scope = task_plan.get("training_scope", "protocol_pilot")
    main_eligible = scope == "main_sft" and not any(deficits.values())
    manifest = {"schema": "adaptive-sft-reviewed-export-v1", "status": "reviewed_ready",
        "training_scope": scope, "main_training_eligible": main_eligible,
        "files": {split + ".sft.jsonl": file_sha(destination / (split + ".sft.jsonl")) for split in sorted(SPLITS)},
        "runtime_sha256": file_sha(destination / "runtime_config.json"),
        "index_sha256": frozen["index_sha256"],
        "source_plan_sha256": file_sha(destination / "source_plan.json"),
        "review_summary": {"approved": True, "train_count": len(by_split["train"]),
            "dev_count": len(by_split["dev"]), "fixture_count": 0, "rejected_count": len(rejected),
            "review_method": "+".join(sorted(methods)), "reviewer_ids": sorted(reviewers)},
        "quota_deficits": deficits, "planned_total": len(tasks), "accepted_total": len(accepted),
        "automatic_retries": 0, "collection_manifest_sha256": file_sha(output / "collection_manifest.json"),
        "reviews_sha256": file_sha(reviews_path), "exported_at": now()}
    atomic(destination / "manifest.json", manifest)
    return manifest
