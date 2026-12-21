"""Verify Phase 3A inputs and replay the frozen judge decisions without any API or GPU."""

import json
from collections import Counter
from pathlib import Path

from agentic_grpo_reward_v3 import score_review
from calibrate_grpo_v3 import BASE as QUALITY
from calibrate_grpo_v3 import CODE, DIR, controls, metrics
from freeze_phase2a_benchmarks import BASE, read, sha
from grpo_v3_api import OUT, save
from prepare_grpo_v3_pool import OLD, public, validate


def load(path):
    return json.loads(path.read_text())


def verify():
    manifest = load(OUT / "manifest.json")
    for group, root in [("files", OUT), ("sources", Path("."))]:
        for path, expected in manifest[group].items():
            if sha(root / path) != expected:
                raise ValueError(f"Input changed: {path}")
    private = read(OUT / "tasks.private.jsonl")
    assert public(private) == read(OUT / "tasks.public.jsonl")
    train = {r["id"]: r for r in read(BASE / "train.jsonl")}
    assert validate(private, train) == manifest["isolation"]
    old = read(OLD)
    assert all(
        all(t[k] == v for k, v in original.items()) for t, original in zip(private[:16], old, strict=True)
    )
    report = load(DIR / "calibration_report.json")
    cases = controls()
    path = DIR / "calibration_cases_70.json"
    assert report["reward_sha256"] == sha(CODE) and report["cases_sha256"] == sha(path)
    assert report["tasks_sha256"] == sha(QUALITY / "tasks.private.jsonl") and load(path) == cases
    tasks = {t["id"]: t for t in old}
    results = report["results"]
    for c, r in zip(cases, results, strict=True):
        assert (c["name"], c["task_id"], c["expected_reward"]) == (r["name"], r["task_id"], r["expected"])
        if r["verdict"] != "INVALID":
            replay = score_review(tasks[c["task_id"]], c["messages"], r.get("decision"))
            assert all(r[k] == v for k, v in replay.items())
        assert r["passed"] == (r["verdict"] != "INVALID" and r["base_reward"] == r["expected"])
    assert report["passed"] and all(report[k] == v for k, v in metrics(results).items())
    index = OUT / "index-train-hybrid"
    meta = load(index / "manifest.json")
    assert sha(index / "chunks.jsonl") == meta["source_sha256"] == sha(meta["source"])
    assert sha(index / "vectors.faiss") == meta["vectors_sha256"]
    import faiss

    dense = faiss.read_index(str(index / "vectors.faiss"))
    assert isinstance(dense, faiss.IndexFlatIP) and (dense.ntotal, dense.d) == (
        meta["count"],
        meta["dimension"],
    )
    assert all(not any(check["overlaps"].values()) for check in meta["isolation"].values())
    adapter = BASE / "checkpoints/checkpoint-306"
    assert load(adapter / "trainer_state.json")["global_step"] == 306
    weights = sha(adapter / "adapter_model.safetensors")
    assert weights == sha(BASE / "adapter/adapter_model.safetensors")
    requests = read(OUT / "api_usage.jsonl")
    reserved = read(OUT / "reservations.jsonl")
    assert (
        sorted(({k: r[k] for k in ("request", "key", "job")} for r in requests), key=lambda r: r["request"])
        == reserved
    )
    counts = Counter(r["job"] for r in requests)
    assert counts == {"calibration": report["requests"], "extraction": manifest["extraction_requests"]}
    assert max(counts.values()) <= 180 and len(requests) <= 360
    return {
        "phase_3a_passed": True,
        "training_started": False,
        "sampling_started": False,
        "sft_checkpoint": str(adapter),
        "adapter_sha256": weights,
        "manifest_sha256": sha(OUT / "manifest.json"),
        "index_manifest_sha256": sha(index / "manifest.json"),
        "reward_sha256": sha(CODE),
        "calibration_cases": len(results),
        "requests": dict(counts),
        "usage_sha256": sha(OUT / "api_usage.jsonl"),
        "transport_errors": dict(Counter(r["error"] for r in requests if "error" in r)),
        "tokens_reported": sum(r["usage"]["total_tokens"] for r in requests if r["usage"]),
        "index_dir": str(index.relative_to(Path.cwd())),
        "retrieval": {
            **load(Path("configs/related-docs-recollect-v1.json"))["runtime"]["retrieval"],
            "mode": "hybrid",
            "embedding_model": meta["embedding_model"],
            "reranker_model": "models/bge-reranker-v2-m3",
            "reranker_device": "cuda:1",
        },
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Checks require assertions enabled")
    result = verify()
    save(OUT / "readiness.json", result)
    print(result)
