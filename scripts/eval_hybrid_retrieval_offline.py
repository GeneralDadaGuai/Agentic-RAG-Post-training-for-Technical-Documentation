"""Offline three-arm retrieval evaluation; explicitly refuses blind benchmarks.

Queries are public questions, never teacher-rewritten queries. No LLM/web tools
are imported. Historical observed-only IDs are reported as proxy labels.
"""

import argparse
import json
import math
import os
import platform
import statistics
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from freeze_phase2a_benchmarks import read, sha

DEV = "eval-dev-retrieval-v1"
ARMS = ("A_sparse", "B_hybrid", "C_hybrid_reranker")


def hub_revision(path):
    metadata = Path(path) / ".cache/huggingface/download/config.json.metadata"
    return metadata.read_text().splitlines()[0] if metadata.exists() else None


def load_benchmark(directory):
    directory = Path(directory)
    # Refuse before opening any task/reference file.
    if directory.name != DEV or directory.resolve().name != DEV:
        raise ValueError("Only eval-dev-retrieval-v1 is authorized for phase 2A evaluation")
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest.get("name") != DEV or manifest.get("locked_no_eval_until_phase3") is not False:
        raise ValueError("Benchmark is locked")
    for filename, expected in manifest["files"].items():
        if sha(directory / filename) != expected:
            raise ValueError(f"Frozen benchmark hash mismatch: {filename}")
    public = read(directory / "public_tasks.jsonl")
    references = {r["id"]: r for r in read(directory / "private_references.jsonl")}
    if len(public) != 40 or len(references) != 40 or {r["id"] for r in public} != set(references):
        raise ValueError("Unexpected development task count or mismatched reference IDs")
    for project, spec in manifest["corpora"].items():
        if sha(spec["chunks_path"]) != spec["sha256"]:
            raise ValueError(f"Frozen corpus hash mismatch: {project}")
    return manifest, public, references


def metrics(ranked, selected, gold):
    gold = set(gold)
    assert gold

    def recall(ids):
        return len(set(ids) & gold) / len(gold)

    dcg = sum(1 / math.log2(i + 2) for i, cid in enumerate(ranked[:10]) if cid in gold)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(10, len(gold))))
    return {
        "recall_at_5": recall(ranked[:5]),
        "recall_at_10": recall(ranked[:10]),
        "ndcg_at_10": dcg / ideal,
        "selected_evidence_recall": recall(selected),
        "empty_retrieval_rate": float(not selected),
        "empty_candidate_rate": float(not ranked),
    }


def load_index(directory, expected, dimension):
    import faiss

    manifest = json.loads((directory / "manifest.json").read_text())
    if any(manifest.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Index manifest mismatch: {directory}")
    if sha(directory / "chunks.jsonl") != expected["source_sha256"]:
        raise ValueError(f"Indexed chunks mismatch: {directory}")
    index = faiss.read_index(str(directory / "vectors.faiss"))
    if not isinstance(index, faiss.IndexFlatIP) or (index.ntotal, index.d) != (expected["count"], dimension):
        raise ValueError(f"Unexpected FAISS type, count or dimension: {directory}")
    return index


def timed_search(retriever, task, synchronize=None):
    if synchronize:
        synchronize()
    start = time.perf_counter()
    response = retriever.search_response(task["question"], product=task["project"])
    json.dumps(response, ensure_ascii=False)
    if synchronize:
        synchronize()
    elapsed = (time.perf_counter() - start) * 1000
    ranked = [c["chunk_id"] for c in retriever.last_candidates]
    selected = [c["chunk_id"] for c in response["documents"]]
    return elapsed, ranked, selected


def aggregate(rows, key="metrics"):
    import numpy as np

    if not rows:
        return {"evaluated_questions": 0}
    result = {"evaluated_questions": len(rows)}
    for metric in rows[0][key]:
        result[metric] = statistics.mean(r[key][metric] for r in rows)
    times = [t for r in rows for t in r["latency_ms"]]
    result.update(
        mean_ms=statistics.mean(times),
        p95_ms=float(np.percentile(times, 95)),
        latency_samples=len(times),
    )
    return result


def run(args):
    if min(args.threads, args.batch_size, args.repeats) < 1:
        raise ValueError("threads, batch-size and repeats must be positive")
    # Override invalid inherited values (this host has OMP_NUM_THREADS=0).
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ["MKL_NUM_THREADS"] = str(args.threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(args.threads)
    import faiss
    import numpy as np
    import sentence_transformers
    import torch
    from related_docs_retriever import BoundedRetriever
    from sentence_transformers import CrossEncoder, SentenceTransformer
    from tokenizers import Tokenizer

    from techrag.io import digest, write_json, write_jsonl

    class MeasuredRetriever(BoundedRetriever):
        def _scoped_candidates(self, query, pairs):
            self.last_candidates = super()._scoped_candidates(query, pairs)
            return self.last_candidates

    torch.set_num_threads(args.threads)
    faiss.omp_set_num_threads(args.threads)
    directory = Path(args.benchmark)
    manifest, public, references = load_benchmark(directory)
    target = directory / "offline_retrieval_ab.json"
    if target.exists() or (directory / "OFFLINE_RETRIEVAL_REPORT.md").exists():
        raise FileExistsError("Refusing to overwrite completed evaluation")
    embedding_path, reranker_path = str(Path(args.embedding).resolve()), str(Path(args.reranker).resolve())
    use_cuda = args.reranker_device == "cuda"
    if use_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    encoder = SentenceTransformer(embedding_path, device="cpu", local_files_only=True)
    reranker = CrossEncoder(reranker_path, device=args.reranker_device, local_files_only=True).float()
    assert encoder.device.type == "cpu" and reranker.device.type == args.reranker_device
    dtype = str(next(reranker.parameters()).dtype)
    # Only read the tokenizer vocabulary and rules for the existing budget contract.
    tokenizer = Tokenizer.from_file("models/Qwen3-8B/tokenizer.json")

    def count_tokens(text):
        return len(tokenizer.encode(text, add_special_tokens=False))

    probe = encoder.encode(["中文检索测试", "English retrieval test"], normalize_embeddings=True)
    scores = reranker.predict(
        [
            ("什么是检索？", "检索用于查找相关资料。"),
            ("What is retrieval?", "Retrieval finds relevant documents."),
        ]
    )
    assert probe.shape[0] == 2 and np.isfinite(probe).all() and np.isfinite(scores).all()
    # Keep the original model validation artifact intact.
    models = {}
    for role, path, pattern in [
        ("embedding", embedding_path, "*.bin"),
        ("reranker", reranker_path, "*.safetensors"),
    ]:
        models[role] = {
            "path": path,
            "revision": hub_revision(path),
            "weight_sha256": {f.name: sha(f) for f in Path(path).glob(pattern)},
        }
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()
        gpu = {
            "name": torch.cuda.get_device_name(),
            "resident_allocated_bytes": torch.cuda.memory_allocated(),
        }
    else:
        gpu = None
    runtime = json.loads(Path("outputs/related-docs-sft-current-20261206-eval-v1/runtime.json").read_text())
    settings = runtime["retrieval"]
    retrievers = {}
    index_records = {}
    for project, spec in manifest["corpora"].items():
        index_dir = directory / "indexes" / project
        chunks = read(spec["chunks_path"])
        assert all(c["product"] == project for c in chunks)
        expected = {
            "schema_version": 1,
            "corpus_sha256": digest(chunks),
            "count": len(chunks),
            "embedding_model": embedding_path,
            "source_sha256": spec["sha256"],
        }
        reused = index_dir.exists()
        if reused:
            index = load_index(index_dir, expected, probe.shape[1])
        else:
            index_dir.mkdir(parents=True)
            texts = [f"{c.get('title', '')}\n{c.get('version', '')}\n{c['text']}" for c in chunks]
            start = time.perf_counter()
            vectors = np.asarray(
                encoder.encode(
                    texts, batch_size=args.batch_size, normalize_embeddings=True, show_progress_bar=True
                ),
                dtype="float32",
            )
            index = faiss.IndexFlatIP(vectors.shape[1])
            index.add(vectors)
            faiss.write_index(index, str(index_dir / "vectors.faiss"))
            write_jsonl(index_dir / "chunks.jsonl", chunks)
            write_json(index_dir / "manifest.json", expected)
        index_records[project] = {
            "path": str(index_dir),
            "chunks": len(chunks),
            "reused": reused,
            "build_seconds": None if reused else time.perf_counter() - start,
            "manifest_sha256": sha(index_dir / "manifest.json"),
            "vectors_sha256": sha(index_dir / "vectors.faiss"),
        }
        # Share the models across projects and keep the production selection path.
        r = MeasuredRetriever(index_dir, settings.copy(), count_tokens=count_tokens)
        retrievers[project] = (r, index)
        print("Reused index" if reused else "Built index", project, len(chunks), flush=True)
    records = []
    excluded = [
        {"id": t["id"], "project": t["project"], "reason": "no_observed_local_gold"}
        for t in public
        if not references[t["id"]]["gold_chunk_ids"]
    ]
    for arm in ARMS:
        for project, (retriever, index) in retrievers.items():
            retriever.encoder = None if arm == "A_sparse" else encoder
            retriever.dense = None if arm == "A_sparse" else index
            retriever.reranker = reranker if arm == "C_hybrid_reranker" else None
            retriever.settings = {
                **settings,
                "mode": "sparse" if arm == "A_sparse" else "hybrid",
                "embedding_model": None if arm == "A_sparse" else embedding_path,
                "reranker_model": reranker_path if arm == "C_hybrid_reranker" else None,
            }
            tasks = [t for t in public if t["project"] == project and references[t["id"]]["gold_chunk_ids"]]
            # One unmeasured warm-up per arm/project, on authorized development task only.
            retriever.search_response(tasks[0]["question"], product=project)
            for t in tasks:
                latency = []
                sync = torch.cuda.synchronize if use_cuda and retriever.reranker is not None else None
                for _ in range(args.repeats):
                    elapsed, ranked_ids, selected_ids = timed_search(retriever, t, sync)
                    latency.append(elapsed)
                ref = references[t["id"]]
                records.append(
                    {
                        "arm": arm,
                        "id": t["id"],
                        "project": project,
                        "gold_quality": ref["gold_quality"],
                        "gold_chunk_ids": ref["gold_chunk_ids"],
                        "observed_ids": ref["observed_local_chunk_ids"],
                        "observed_metrics": metrics(
                            ranked_ids, selected_ids, ref["observed_local_chunk_ids"]
                        ),
                        "ranked_ids": ranked_ids,
                        "selected_ids": selected_ids,
                        "latency_ms": latency,
                        "metrics": metrics(ranked_ids, selected_ids, ref["gold_chunk_ids"]),
                    }
                )
                print(arm, project, t["id"], round(statistics.mean(latency), 1), "ms", flush=True)
    cpu_probes = []
    if use_cuda:
        gpu.update(
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        )
        reranker.to("cpu")
        reranker.predict([("retrieval", "local evidence")])  # Untimed CPU warm-up.
        for project, (retriever, _) in retrievers.items():
            # The last arm is still configured. Probe the first eligible task per project once.
            row = next(r for r in records if r["arm"] == "C_hybrid_reranker" and r["project"] == project)
            task = next(t for t in public if t["id"] == row["id"])
            elapsed, ranked, selected = timed_search(retriever, task)
            cpu_probes.append(
                {
                    "project": project,
                    "id": row["id"],
                    "cpu_ms": elapsed,
                    "gpu_mean_ms": statistics.mean(row["latency_ms"]),
                    "same_ranking": ranked == row["ranked_ids"],
                    "same_selection": selected == row["selected_ids"],
                }
            )
            print("CPU probe", cpu_probes[-1], flush=True)
    summary, strict, observed = {}, {}, {}
    for group in ("overall", "sentence-transformers", "mcp"):
        summary[group], strict[group], observed[group] = {}, {}, {}
        for arm in ARMS:
            subset = [r for r in records if r["arm"] == arm and (group == "overall" or r["project"] == group)]
            summary[group][arm] = aggregate(subset)
            observed[group][arm] = aggregate(subset, "observed_metrics")
            strict[group][arm] = aggregate([r for r in subset if r["gold_quality"] == "cited_local"])
    payload = {
        "schema": "phase2a-offline-retrieval-v1",
        "benchmark_manifest_sha256": sha(directory / "manifest.json"),
        "retrieval_device": "cpu",
        "reranker_device": args.reranker_device,
        "reranker_dtype": dtype,
        "gpu": gpu,
        "arm_c_cpu_probes": cpu_probes,
        "models": models,
        "torch": torch.__version__,
        "faiss": faiss.__version__,
        "sentence_transformers": sentence_transformers.__version__,
        "threads": args.threads,
        "repeats": args.repeats,
        "python": platform.python_version(),
        "cpu": platform.processor()
        or next(
            (
                line.split(":", 1)[1].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")
            ),
            "unknown",
        ),
        "base_settings": settings,
        "query_policy": "public question verbatim, product scope from public project, version empty; no teacher query rewriting",
        "gold_policy": "cited local preferred, otherwise observed local proxy; no relevance adjudication",
        "selection_tokenizer": "models/Qwen3-8B tokenizer only; add_special_tokens=False",
        "latency_policy": "warm CPU query encoding + BM25 + FAISS + RRF + optional reranking + preview + budget selection + JSON; excludes model load/index build; sequential tasks",
        "empty_rate_policy": "fraction of evaluated questions with no selected evidence",
        "total_questions": len(public),
        "excluded": excluded,
        "indexes": index_records,
        "summary": summary,
        "strict_cited_gold_summary": strict,
        "all_observed_summary": observed,
        "queries": records,
        "limitations": [
            "Historical observed-only labels are a retrieval-conditioned proxy, not human relevance gold.",
            "Local gold coverage is incomplete; mixed questions may require unavailable web evidence.",
            "Question-level retrieval does not predict agent query rewriting or end-to-end answer quality.",
            "Timings exclude cold model loading. CPU probes are single calls, outside the main aggregates.",
        ],
    }
    write_json(target, payload)
    lines = [
        "# Phase 2A offline retrieval report",
        "",
        "Only eval-dev-retrieval-v1 was evaluated. No LLM inference, web retrieval or paid API calls.",
        f"Of {len(public)} frozen tasks, {len(public) - len(excluded)} have local labels and {len(excluded)} are excluded.",
        "A uses BM25. B adds BGE-M3, FAISS and RRF. C reranks B's candidates with BGE-Reranker-v2-M3.",
        f"Retrieval runs on CPU ({args.threads} threads). Only C reranks on {args.reranker_device} ({dtype}).",
        "Public questions are used verbatim with project scope and no version filter.",
        f"Each arm and project has one untimed warm-up. Mean and P95 pool {args.repeats} calls per question.",
        "Timing covers search through selection and JSON serialization, excluding model and index loading.",
        "",
        "Base settings `" + json.dumps(settings) + "`",
        "",
        "Recall is the macro-average fraction of target IDs retrieved. nDCG uses binary relevance.",
        "Selected recall uses documents actually returned after 550-token previews and the evidence budget.",
        "Empty means no selected documents. All three label policies score the same retrieval runs.",
        "",
    ]
    if gpu:
        lines += [
            "## Arm C device comparison",
            "",
            (
                f"{gpu['name']} with {dtype}. PyTorch allocated {gpu['resident_allocated_bytes'] / 2**30:.3f} GiB after warm-up, "
                f"peaking at {gpu['peak_allocated_bytes'] / 2**30:.3f} GiB allocated and {gpu['peak_reserved_bytes'] / 2**30:.3f} GiB reserved."
            ),
            "The first eligible task per project was probed once on CPU after a short model warm-up.",
            "GPU means below use the same questions. CPU probes are excluded from the three-arm tables.",
            "",
            "| Project | Task | CPU ms | GPU mean ms | Same ranking | Same selection |",
            "|---|---|---:|---:|---|---|",
        ]
        for r in cpu_probes:
            lines.append(
                f"| {r['project']} | {r['id']} | {r['cpu_ms']:.2f} | {r['gpu_mean_ms']:.2f} | "
                f"{r['same_ranking']} | {r['same_selection']} |"
            )
        lines.append("")
    for label, summaries in [
        ("Frozen labels (cited where available, otherwise observed)", summary),
        ("Strict cited-local subset", strict),
        ("All observed local IDs as proxies, including uncited IDs", observed),
    ]:
        lines += [
            "## " + label,
            "",
            "| Subset | Arm | Reranker | N | Recall@5 | Recall@10 | nDCG@10 | Selected recall | Empty | Mean ms | P95 ms |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for group, arms in summaries.items():
            for arm, row in arms.items():
                device = args.reranker_device if arm == "C_hybrid_reranker" else "—"
                vals = [
                    row[k]
                    for k in (
                        "recall_at_5",
                        "recall_at_10",
                        "ndcg_at_10",
                        "selected_evidence_recall",
                        "empty_retrieval_rate",
                        "mean_ms",
                        "p95_ms",
                    )
                ]
                lines.append(
                    f"| {group} | {arm} | {device} | {row['evaluated_questions']} | "
                    + " | ".join(f"{v:.4f}" for v in vals)
                    + " |"
                )
        lines.append("")
    lines += ["## Limits", ""] + ["- " + s for s in payload["limitations"]]
    lines += [
        "",
        "Index/model provenance and every ranked/selected ID and timing sample are retained in the JSON artifact.",
        "",
    ]
    (directory / "OFFLINE_RETRIEVAL_REPORT.md").write_text("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", default="outputs/benchmarks/eval-dev-retrieval-v1")
    parser.add_argument("--embedding", default="models/bge-m3")
    parser.add_argument("--reranker", default="models/bge-reranker-v2-m3")
    parser.add_argument("--reranker-device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    run(parser.parse_args())
