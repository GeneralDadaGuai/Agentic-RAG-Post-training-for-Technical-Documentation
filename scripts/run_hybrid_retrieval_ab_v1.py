"""Phase 2B. Run 'preflight', then 'run' under tmux. Never train or call a judge."""

import argparse
import base64
import fcntl
import hashlib
import json
import os
import shutil
import time
from collections import Counter
from http.client import HTTPException
from pathlib import Path
from urllib.parse import urlsplit

from evaluate_sft_20261206 import ROOT, read, rows, sha, write
from related_docs_retriever import BoundedRetriever

from techrag.io import digest
from techrag.web_tools import WebToolError

DEV = ROOT / "outputs/benchmarks/eval-dev-retrieval-v1"
OUT = ROOT / "outputs/hybrid-retrieval-ab-v1"
CACHE = ROOT / "outputs/agentic-grpo-20261207-eval-v1/transport-cache"
ADAPTER = ROOT / "outputs/agentic-grpo-20261206-v1/training/adapter"
WEIGHTS = "8d389f3ec26db36b6668b52c292deeaff7167bb09f1284831e8c6947e41d5008"
PHASE2A = "0c524cc82ed3a05a68b20df815a0ecc77fee081bc2427c459c3799d763baf014"
PROJECTS = {"sentence-transformers": 22, "mcp": 18}
ARMS = ("A", "C")
TOOLS = ("search_docs", "read_document", "search_web", "read_web")


def verify(path, expected):
    if path.resolve() != path or sha(path) != expected:
        raise ValueError(f"Unexpected path or SHA256: {path}")


def benchmark(directory):
    if Path(directory).absolute() != DEV or DEV.resolve() != DEV:
        raise ValueError("Only the frozen eval-dev-retrieval-v1 directory is allowed")
    from eval_hybrid_retrieval_offline import load_index

    phase = DEV / "offline_retrieval_ab.json"
    verify(phase, PHASE2A)
    prior = read(phase)
    verify(DEV / "manifest.json", prior["benchmark_manifest_sha256"])
    manifest = read(DEV / "manifest.json")
    if manifest["name"] != DEV.name or manifest["locked_no_eval_until_phase3"] is not False:
        raise ValueError("Locked benchmark")
    for name, expected in manifest["files"].items():
        verify(DEV / name, expected)
    # The evaluator has no reason to deserialize private answers.
    tasks = rows(DEV / "public_tasks.jsonl")
    if Counter(t["project"] for t in tasks) != PROJECTS or len({t["id"] for t in tasks}) != 40:
        raise ValueError("Unexpected public cohort")
    indexes = {}
    for project, record in prior["indexes"].items():
        path = DEV / "indexes" / project
        spec = manifest["corpora"][project]
        verify(path / "manifest.json", record["manifest_sha256"])
        verify(path / "vectors.faiss", record["vectors_sha256"])
        verify(path / "chunks.jsonl", spec["sha256"])
        chunks = rows(path / "chunks.jsonl")
        if len(chunks) != record["chunks"] or {c["product"] for c in chunks} != {project}:
            raise ValueError(f"Wrong corpus: {project}")
        expected = {
            "schema_version": 1,
            "count": len(chunks),
            "corpus_sha256": digest(chunks),
            "source_sha256": spec["sha256"],
            "embedding_model": str(ROOT / "models/bge-m3"),
        }
        indexes[project] = load_index(path, expected, 1024)
    return prior, manifest, tasks, indexes


def config(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    runtime = read(ROOT / "configs/related-docs-recollect-v1.json")["runtime"]
    retrieval = runtime["retrieval"]
    if arm == "C":
        retrieval.update(
            mode="hybrid",
            embedding_model=str(ROOT / "models/bge-m3"),
            reranker_model=str(ROOT / "models/bge-reranker-v2-m3"),
            reranker_device="cuda:1",
            reranker_dtype="torch.float32",
        )
    return {
        "model": str(ROOT / "models/Qwen3-8B"),
        "adapter": str(ADAPTER),
        "adapter_sha256": WEIGHTS,
        "device": "cuda:0",
        "base_dtype": "torch.bfloat16",
        "decoding": "greedy",
        "max_new_tokens": 4096,
        "max_context_tokens": 16384,
        "max_tool_calls": 8,
        "automatic_retries": 0,
        "seed": 20261129,
        "protocol_version": "v2",
        "local_tool_catalog": "indexed_products_v1",
        "threads": 8,
        "retrieval": retrieval,
        "preview_tokens": [550, 700],
        "web": {
            **runtime["web"],
            "max_requests": 8,
            "max_results": 8,
            "max_text_chars": 200000,
            "max_text_tokens": None,
        },
    }


def load_models(settings):
    from sentence_transformers import CrossEncoder, SentenceTransformer

    encoder = SentenceTransformer(
        settings["embedding_model"], device=settings["device"], local_files_only=True
    )
    reranker = CrossEncoder(
        settings["reranker_model"], device=settings["reranker_device"], local_files_only=True
    ).float()
    if (
        str(encoder.device) != "cpu"
        or str(reranker.device) != "cuda:1"
        or str(next(reranker.parameters()).dtype) != "torch.float32"
    ):
        raise ValueError("Wrong retrieval placement or dtype")
    return encoder, reranker


class TimedRetriever(BoundedRetriever):
    def search_response(self, *args, **kwargs):
        start = time.perf_counter()
        try:
            return super().search_response(*args, **kwargs)
        finally:
            self.search_times.append(time.perf_counter() - start)


def retrievers(settings, indexes, count):
    # Match phase 2A: initialize BM25 once per corpus and share the expensive models.
    hybrid = settings["mode"] == "hybrid"
    if hybrid:
        encoder, reranker = load_models(settings)
    result = {}
    for project in PROJECTS:
        base = {**settings, "mode": "sparse", "reranker_model": None, "embedding_model": None}
        r = TimedRetriever(DEV / "indexes" / project, base, count_tokens=count)
        r.settings = settings
        r.search_times = []
        if hybrid:
            r.encoder, r.dense, r.reranker = encoder, indexes[project], reranker
        result[project] = r
    return result


def project_tools(project, pool, web, count, directory, catalog):
    from related_docs_tools_v4 import toolset

    from techrag.retrieval_v2 import local_tool_catalog_description

    r = pool[project]
    tools = toolset(project, r, web, count, directory)
    # The historical wrapper replaces the inner tool docstring. Expose the real
    # catalog in the outer description without changing parameters or payloads.
    desc = local_tool_catalog_description(r, catalog)
    tools[0].__doc__ = tools[0].__doc__.replace("\n  Args:", f"\n  {desc}\n\n  Args:", 1)
    if not desc or desc not in tools[0].__doc__:
        raise ValueError("Missing indexed catalog")
    return tools


def cache_hashes(directory):
    return {p.name: sha(p) for p in sorted(directory.glob("*.json"))}


def prepare_cache(source, target):
    if source.resolve() == target.resolve() or source.is_symlink() or target.is_symlink():
        raise ValueError("Cache paths must be distinct")
    initial = cache_hashes(source)
    if not initial:
        raise ValueError("Missing seed cache")
    if not target.exists():
        shutil.copytree(source, target)
    for name, expected in initial.items():
        verify(target / name, expected)
        if (target / name).samefile(source / name):
            raise ValueError("Shared inode in cache")
    return initial


class RecordedTransport:
    """Historical URL/method/body key. Replay transport failures as well as HTTP responses."""

    def __init__(self, directory, fetch):
        self.directory, self.fetch, self.events = directory, fetch, []

    def __call__(self, url, **kw):
        body = kw.get("body") or b""
        if isinstance(body, str):
            body = body.encode()
        method = kw.get("method", "GET")
        key = hashlib.sha256(b"\0".join((url.encode(), method.encode(), body))).hexdigest()
        path = self.directory / (key + ".json")
        start = time.perf_counter()
        event = {"key": key, "host": urlsplit(url).hostname, "method": method, "cached": path.exists()}
        self.events.append(event)
        try:
            if event["cached"]:
                data = read(path)
            else:
                try:
                    response = self.fetch(url, **kw)
                except (OSError, HTTPException, WebToolError) as exc:
                    data = {"network_error": type(exc).__name__}
                else:
                    data = {
                        "status": response["status"],
                        "headers": response["headers"],
                        "body": base64.b64encode(response["body"]).decode(),
                    }
                write(path, data)
            event.update(
                status=data.get("status"), network_error=data.get("network_error"), response_sha256=sha(path)
            )
            if "network_error" in data:
                raise OSError("Transport failure")
            return {
                "status": data["status"],
                "headers": data["headers"],
                "body": base64.b64decode(data["body"]),
            }
        finally:
            event["seconds"] = time.perf_counter() - start


def summarize(records):
    n = len(records)
    calls, statuses, errors = Counter(), Counter(), Counter()
    repeats = 0
    for r in records:
        calls.update(r["executed_tool_calls"])
        seen = set()
        for m in r["messages"]:
            for c in m.get("tool_calls", []):
                key = json.dumps(c["function"], sort_keys=True)
                repeats += int(key in seen)
                seen.add(key)
            if m["role"] == "tool":
                payload = json.loads(m["content"])
                statuses[m["name"], payload.get("status", "unspecified")] += 1
                if payload.get("error"):
                    errors[str(payload["error"])] += 1
    events = [e for r in records for e in r["transport"]]
    live = [e for e in events if not e["cached"]]
    elapsed = sum(r["latency_seconds"] for r in records)
    valid = sum(r["mechanical_validation"]["valid"] for r in records)
    normal = sum(r["stop_reason"] == "final" for r in records)
    empty = statuses["search_docs", "empty"]
    return dict(
        n=n,
        normal_final=normal,
        normal_final_rate=normal / n,
        mechanical_valid=valid,
        mechanical_pass_rate=valid / n,
        tool_calls=sum(calls.values()),
        identical_call_repeats=repeats,
        **{name: calls[name] for name in TOOLS},
        empty_local=empty,
        empty_local_rate=empty / calls["search_docs"] if calls["search_docs"] else None,
        empty_web=statuses["search_web", "empty"],
        empty_total=sum(v for (_, s), v in statuses.items() if s == "empty"),
        tool_statuses={f"{k}.{s}": v for (k, s), v in statuses.items()},
        tool_errors=dict(errors),
        http_requests=len(events),
        live_http_requests=len(live),
        cache_hits=len(events) - len(live),
        live_statuses=dict(Counter(str(e["status"] or e["network_error"]) for e in live)),
        transport_seconds=sum(e["seconds"] for e in events),
        search_seconds=sum(sum(r["search_seconds"]) for r in records),
        generation_seconds=sum(g["latency_seconds"] for r in records for g in r["generation_metadata"]),
        mean_input_tokens=sum(r["usage"]["input_tokens"] for r in records) / n,
        mean_output_tokens=sum(r["usage"]["output_tokens"] for r in records) / n,
        total_seconds=elapsed,
        mean_seconds=elapsed / n,
        gpu_peaks={
            f"cuda:{i}": {
                k: max(r["gpu"][f"cuda:{i}"][k] for r in records)
                for k in ("allocated_bytes", "reserved_bytes")
            }
            for i in range(2)
        },
    )


def preflight():
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "8"
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    prior, manifest, tasks, indexes = benchmark(DEV)
    import faiss
    import torch
    from adaptive_sft_environment import load_search_environment

    torch.set_num_threads(8)
    faiss.omp_set_num_threads(8)
    torch.cuda.set_device(0)
    devices = [torch.cuda.get_device_name(i) for i in range(2)]
    if not all("A800" in d for d in devices) or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expected two A800 GPUs and bf16")
    os.environ.update(load_search_environment(ROOT, os.environ))
    if not os.environ.get("DEEPSEEK_API_KEY", "").strip():
        raise ValueError("Missing web search configuration")
    verify(ADAPTER / "adapter_model.safetensors", WEIGHTS)
    for model in prior["models"].values():
        for name, expected in model["weight_sha256"].items():
            verify(Path(model["path"]) / name, expected)
    configs = {arm: config(arm) for arm in ARMS}
    if configs["A"]["retrieval"] != prior["base_settings"]:
        raise ValueError("Phase 2A settings changed")
    initial = prepare_cache(CACHE, OUT / "transport-cache")
    plan = {
        "arms": configs,
        "devices": devices,
        "benchmark_manifest_sha256": prior["benchmark_manifest_sha256"],
        "files": manifest["files"],
        "indexes": prior["indexes"],
        "retrieval_models": prior["models"],
        "phase2a_sha256": PHASE2A,
        "seed_cache": initial,
        "tasks": len(tasks),
        "training": False,
        "paid_judge_calls": 0,
        "runner_sha256": sha(Path(__file__)),
        "adapter_config_sha256": sha(ADAPTER / "adapter_config.json"),
    }
    path = OUT / "plan.json"
    if path.exists() and read(path) != plan:
        raise ValueError("Plan changed since preflight")
    if not path.exists():
        write(path, plan)
    print("Preflight OK", devices, PROJECTS, "seed cache", len(initial), flush=True)
    return tasks, indexes, plan


def run(tasks, indexes, plan):
    import torch
    from related_docs_pilot_v1_7 import ROUTES, ipv4_transport
    from transformers import set_seed
    from transformers.utils import get_json_schema

    from techrag.adaptive_agent import VerifiedLocalBackend, run_adaptive_agent
    from techrag.web_tools import WebTools

    class OrderedBackend(VerifiedLocalBackend):
        def generate(self, messages, tools):
            observed = any(m["role"] == "tool" and m["name"] == "search_docs" for m in messages)
            tools[2].observe_local_result(observed)
            return super().generate(messages, tools)

    common = plan["arms"]["A"]
    backend = OrderedBackend(
        common["model"],
        common["adapter"],
        max_new_tokens=common["max_new_tokens"],
        max_context_tokens=common["max_context_tokens"],
    )
    if (
        backend.identity["adapter_sha256"] != WEIGHTS
        or backend.model.training
        or any(str(p.device) != "cuda:0" for p in backend.model.parameters())
        or backend.model.get_input_embeddings().weight.dtype != torch.bfloat16
    ):
        raise RuntimeError("Policy verification failed")
    write(
        OUT / "identity.json",
        {**backend.identity, "policy": "grpo_v1", "device": "cuda:0", "base_dtype": "bf16"},
    )

    def count(text):
        return len(backend.tokenizer.encode(text, add_special_tokens=False))

    summary = {}
    schemas = {}
    replay = {}
    for arm, cfg in plan["arms"].items():
        pool = retrievers(cfg["retrieval"], indexes, count)
        records = []
        for i, task in enumerate(tasks, 1):
            project = task["project"]
            directory = OUT / arm / f"task-{i:02d}"
            directory.mkdir(parents=True, exist_ok=True)
            result = directory / "result.json"
            transport = RecordedTransport(OUT / "transport-cache", ipv4_transport)
            web = WebTools(
                {
                    **cfg["web"],
                    "allowed_domains": [ROUTES[project][0]],
                    "artifact_dir": str(directory / "web"),
                },
                transport=transport,
            )
            tools = project_tools(project, pool, web, count, directory, cfg["local_tool_catalog"])
            schema = [get_json_schema(t) for t in tools]
            if schemas.setdefault(project, schema) != schema:
                raise ValueError("Tool schema drift")
            if result.exists():
                r = read(result)
                if any(r[k] != v for k, v in task.items()) or r["tools"] != schema or r["arm"] != arm:
                    raise ValueError("Wrong checkpoint")
            else:
                with (directory / "started.json").open("x") as f:
                    json.dump({"id": task["id"], "arm": arm}, f)
                backend.generations = []
                pool[project].search_times = []
                set_seed(cfg["seed"] + i - 1)
                for j in range(2):
                    torch.cuda.reset_peak_memory_stats(j)
                r = run_adaptive_agent(
                    task["question"],
                    backend,
                    tools,
                    max_tool_calls=cfg["max_tool_calls"],
                    protocol_version=cfg["protocol_version"],
                )
                gpu = {
                    f"cuda:{j}": {
                        "allocated_bytes": torch.cuda.max_memory_allocated(j),
                        "reserved_bytes": torch.cuda.max_memory_reserved(j),
                    }
                    for j in range(2)
                }
                r.update(
                    task,
                    arm=arm,
                    number=i,
                    tools=schema,
                    generation_metadata=backend.generations,
                    http_requests=web.requests_made,
                    transport=transport.events,
                    gpu=gpu,
                    search_seconds=pool[project].search_times,
                    web_evidence_manifest=web.manifest_records(),
                )
                write(result, r)
            if r["http_requests"] != len(r["transport"]):
                raise ValueError("HTTP accounting mismatch")
            for event in r["transport"]:
                if replay.setdefault(event["key"], event["response_sha256"]) != event["response_sha256"]:
                    raise ValueError("Cache drift")
            records.append(r)
            progress = {
                "arm": arm,
                "number": i,
                "completed": ARMS.index(arm) * len(tasks) + i,
                "id": r["id"],
                "stop": r["stop_reason"],
                "valid": r["mechanical_validation"]["valid"],
                "seconds": round(r["latency_seconds"], 2),
                "http": r["http_requests"],
            }
            write(OUT / "progress.json", progress)
            print(json.dumps(progress), flush=True)
        summary[arm] = {
            k: summarize([r for r in records if k == "overall" or r["project"] == k])
            for k in ("overall", *PROJECTS)
        }
        write(OUT / arm / "summary.json", summary[arm])
    verify(ADAPTER / "adapter_model.safetensors", WEIGHTS)
    if cache_hashes(CACHE) != plan["seed_cache"]:
        raise ValueError("Historical cache changed")
    for key, expected in replay.items():
        verify(OUT / "transport-cache" / (key + ".json"), expected)
    write(
        OUT / "mechanical_summary.json",
        {
            "arms": summary,
            "completed": 80,
            "paid_judge_calls": 0,
            "empty_local_rate_definition": "search_docs status=empty / executed search_docs",
            "http_definition": "transport attempts including hits; live_http_requests excludes hits",
            "latency_definition": "agent loop including tools and generation, excluding model loading and persistence",
            "shared_cache_verified": True,
            "unique_requests": len(replay),
        },
    )
    print("Completed 80/80", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["preflight", "run"])
    args = parser.parse_args()
    if OUT.resolve() != OUT:
        raise ValueError("Refusing redirected output")
    OUT.mkdir(exist_ok=True)
    with (OUT / "launcher.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        inputs = preflight()
        if args.mode == "run":
            run(*inputs)
