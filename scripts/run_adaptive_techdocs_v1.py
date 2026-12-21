"""Bounded opt-in development runner; preflight never loads a model or uses network.

Example: .venv/bin/python scripts/run_adaptive_techdocs_v1.py --preflight
Actual runs need --tasks, --output and explicit --allow-live-web. Public JSONL
accepts only id/question. This runner does not generate labels or train models.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def resolve(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def now():
    return datetime.now(timezone.utc).isoformat()


def write(path, value):
    with path.open("x") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def append(handle, value):
    handle.write(json.dumps(value, ensure_ascii=False) + "\n")
    handle.flush()
    os.fsync(handle.fileno())


def preflight(config):
    from techrag.adaptive_protocol import validate_protocol_version
    from techrag.web_tools import WebTools, required_env_vars
    from techrag.retrieval_v2 import RetrieverV2, make_tools, validate_local_tool_catalog

    protocol_version = validate_protocol_version(config.get("protocol_version", "v1"))
    catalog = validate_local_tool_catalog(config.get("local_tool_catalog", "none"))
    missing = []
    for key in ("model", "index_dir"):
        if not resolve(config[key]).is_dir():
            missing.append("missing_" + key)
    if config.get("adapter") and not resolve(config["adapter"]).is_dir():
        missing.append("missing_adapter")
    required_env = required_env_vars(config["web"])
    credential_presence = {name: bool(os.environ.get(name, "").strip()) for name in required_env}
    credential = all(credential_presence.values())
    missing.extend(name + "_not_set" for name, present in credential_presence.items() if not present)
    deps = {name: importlib.util.find_spec(name) is not None
            for name in ("torch", "transformers", "trl", "peft", "safetensors", "rank_bm25")}
    missing.extend("dependency:" + name for name, present in deps.items() if not present)
    # Instantiation only: WebTools must not access network during construction.
    # No text is processed here. A conservative placeholder validates the
    # constructor; actual runs always use the policy's tokenizer below.
    web = WebTools(config["web"], count_tokens=lambda text: len(text.encode("utf-8")))
    schema_names = [tool.__name__ for tool in web.make_tools()]
    if resolve(config["index_dir"]).is_dir():
        retriever = RetrieverV2(resolve(config["index_dir"]), config["retrieval"])
        schema_names = [tool.__name__ for tool in make_tools(retriever, catalog=catalog)] + schema_names
    return {"status": "ready_for_live_diagnostic" if not missing else "configuration_incomplete",
            "protocol_version": protocol_version,
            "local_tool_catalog": catalog,
            "blockers": missing, "credential_present": credential, "dependencies": deps,
            "required_env": required_env, "credential_presence": credential_presence,
            "search_provider": config["web"].get("search_provider", "brave"),
            "read_provider": config["web"].get("read_provider", "direct"),
            "tools": schema_names, "local_retrieval_mode": config["retrieval"]["mode"],
            "tokenizer_budget_live_verified": False,
            "external_requests": 0, "model_generations": 0, "optimizer_updates": 0,
            "note": "Readiness only; credentials, GPU and service availability are not live-verified."}


def load_tasks(path, limit):
    tasks = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not 1 <= len(tasks) <= limit:
        raise ValueError("task count exceeds diagnostic limit")
    for task in tasks:
        if not isinstance(task, dict) or set(task) != {"id", "question"}:
            raise ValueError("public tasks accept only id and question; private labels must stay outside")
        if any(not isinstance(task[field], str) or not task[field].strip() for field in task):
            raise ValueError("invalid public task")
    if len({task["id"] for task in tasks}) != len(tasks):
        raise ValueError("duplicate task id")
    return tasks


def source_hashes():
    paths = ("src/techrag/adaptive_protocol.py", "src/techrag/adaptive_agent.py",
             "src/techrag/web_tools.py", "src/techrag/protocol.py",
             "src/techrag/retrieval_v2.py", "scripts/run_adaptive_techdocs_v1.py")
    return {path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() for path in paths}


def make_task_web(web_config, question, artifact_dir, count_tokens):
    """Construct one session using URLs from original public question text only."""
    from techrag.web_tools import WebTools, extract_question_urls

    urls = extract_question_urls(question) if web_config.get("allow_question_urls") is True else ()
    return WebTools({**web_config, "artifact_dir": str(artifact_dir)},
                    count_tokens=count_tokens, question_urls=urls)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/adaptive-techdocs-v1.json")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--tasks")
    parser.add_argument("--output")
    parser.add_argument("--base", action="store_true", help="Use base Qwen3 without the v6 adapter")
    parser.add_argument("--allow-live-web", action="store_true")
    args = parser.parse_args()
    config = json.loads(resolve(args.config).read_text())
    if args.base:
        config["adapter"] = None
    check = preflight(config)
    if args.preflight:
        print(json.dumps(check, ensure_ascii=False, indent=2))
        return
    if not args.tasks or not args.output:
        parser.error("actual runs require --tasks and --output")
    if not args.allow_live_web:
        parser.error("actual live runs require --allow-live-web; preflight has no external calls")
    if check["blockers"]:
        raise ValueError("preflight not ready: " + ", ".join(check["blockers"]))
    generation = config["generation"]
    if config.get("training_enabled") or config.get("semantic_scoring_enabled"):
        raise ValueError("this runner supports neither training nor automated semantic scoring")
    if generation.get("automatic_retries") != 0:
        raise ValueError("automatic retries are forbidden in this diagnostic")
    tasks = load_tasks(resolve(args.tasks), min(generation["max_tasks"], 20))
    output = resolve(args.output)
    output.mkdir(parents=True, exist_ok=False)
    started = {"started_at": now(), "config": config, "task_count": len(tasks),
               "tasks_sha256": hashlib.sha256(resolve(args.tasks).read_bytes()).hexdigest(),
               "source_sha256": source_hashes(),
               "training_eligible": False, "purpose": "development_live_tool_diagnostic",
               "maximum_http_requests": len(tasks) * config["web"]["max_requests"]}
    write(output / "started.json", started)
    try:
        from transformers import set_seed
        from techrag.adaptive_agent import VerifiedLocalBackend, run_adaptive_agent
        from techrag.retrieval_v2 import RetrieverV2, make_tools

        backend = VerifiedLocalBackend(resolve(config["model"]),
                    resolve(config["adapter"]) if config.get("adapter") else None,
                    max_new_tokens=generation["max_new_tokens"],
                    max_context_tokens=generation["max_context_tokens"])
        write(output / "model_identity.json", backend.identity)
        count_tokens = lambda value: len(backend.tokenizer.encode(value, add_special_tokens=False))
        retriever = RetrieverV2(resolve(config["index_dir"]), config["retrieval"], count_tokens=count_tokens)
        total_http_requests = 0
        with (output / "reservations.jsonl").open("x") as reservations, \
                (output / "results.jsonl").open("x") as results:
            for position, task in enumerate(tasks):
                append(reservations, {"id": task["id"], "position": position, "reserved_at": now()})
                web = make_task_web(config["web"], task["question"],
                                    output / f"web-{position:03d}", count_tokens)
                tools = make_tools(retriever, catalog=config.get("local_tool_catalog", "none")) + web.make_tools()
                set_seed(generation["seed"] + position)
                backend.generations = []
                result = run_adaptive_agent(task["question"], backend, tools,
                                            max_tool_calls=generation["max_tool_calls"],
                                            protocol_version=config.get("protocol_version", "v1"))
                total_http_requests += web.requests_made
                append(results, {"id": task["id"], **result, "generation_metadata": backend.generations,
                                 "http_requests": web.requests_made,
                                 "web_evidence_manifest": web.manifest_records()})
                print(json.dumps({"task": task["id"], "stop": result["stop_reason"],
                                  "route": result["route_observed"], "semantic_status": "unreviewed"}), flush=True)
                # Infrastructure errors stop the batch; malformed or exhausted
                # model responses remain bounded task-level diagnostic failures.
                if result["stop_reason"] == "backend_error":
                    raise RuntimeError("backend_failed_batch_stopped")
        write(output / "complete.json", {"status": "completed_unreviewed_diagnostic", "tasks": len(tasks),
              "finished_at": now(), "optimizer_updates": 0, "teacher_api_requests": 0,
              "http_requests": total_http_requests, "usage": backend.usage,
              "automatic_retries": 0, "training_eligible": False})
    except Exception as exc:
        write(output / "failed.json", {"status": "failed_no_automatic_retry", "error_type": type(exc).__name__,
                                       "finished_at": now()})
        # Avoid serializing service exceptions or request objects into logs.
        raise RuntimeError("Diagnostic failed; inspect persisted records (" + type(exc).__name__ + ")") from None


if __name__ == "__main__":
    main()
