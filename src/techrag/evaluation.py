from __future__ import annotations

import math
import random
import statistics

from .io import digest, load_jsonl, resolve, write_json, write_jsonl
from .rewards import score_trajectory


def quantile(values, q):
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * q
    lo, hi = math.floor(index), math.ceil(index)
    return ordered[lo] * (hi - index) + ordered[hi] * (index - lo) if lo != hi else ordered[lo]


def summarize(predictions):
    if not predictions:
        raise ValueError("No predictions to evaluate")
    keys = list(predictions[0]["metrics"])
    aggregate = {key: statistics.mean(row["metrics"][key] for row in predictions) for key in keys}
    answered = [row for row in predictions if row["metrics"]["format_valid"] and not row["metrics"]["abstained"]]
    unanswerable = [row for row in predictions if not row["answerable"]]
    aggregate.update(count=len(predictions), answer_coverage=len(answered) / len(predictions),
                     answered_error_proxy=statistics.mean(1 - r["metrics"]["answer_correct_proxy"] for r in answered) if answered else None,
                     unanswerable_abstention_rate=statistics.mean(r["metrics"]["abstained"] for r in unanswerable) if unanswerable else None,
                     latency_p50=quantile([r["latency_seconds"] for r in predictions], 0.5),
                     latency_p95=quantile([r["latency_seconds"] for r in predictions], 0.95),
                     mean_input_tokens=statistics.mean(r["usage"]["input_tokens"] for r in predictions),
                     mean_output_tokens=statistics.mean(r["usage"]["output_tokens"] for r in predictions))
    return aggregate


def evaluate(rows, backend, tools, config, output, mode="agent", adapter=None):
    from .agent import run_agent
    predictions = []
    output = resolve(output)
    output.mkdir(parents=True, exist_ok=True)
    # Fail fast on network/model errors instead of silently dropping failed cases from the denominator.
    for row in rows:
        result = run_agent(row["question"], backend, tools, config["agent"]["max_rounds"], mode)
        predictions.append({"id": row["id"], "question": row["question"], "type": row.get("type", "unknown"),
                            "group": row["group"], "answerable": row["answerable"], **result,
                            "metrics": score_trajectory(result["messages"], row)})
        write_jsonl(output / "predictions.partial.jsonl", predictions)
    write_jsonl(output / "predictions.jsonl", predictions)
    groups = sorted({r["type"] for r in predictions})
    report = {"overall": summarize(predictions),
              "by_type": {g: summarize([r for r in predictions if r["type"] == g]) for g in groups},
              "config": config, "mode": mode, "adapter": adapter, "qa_sha256": digest(rows),
              "synthetic_only": all(r.get("synthetic", False) for r in rows),
              "metric_limitations": "Answer aliases and gold evidence IDs are proxies; quote matching is not entailment. Human review required."}
    write_json(output / "report.json", report)
    return report


def retrieval_evaluate(rows, retriever):
    scores = []
    for row in rows:
        if not row["answerable"]:
            continue
        # Never inject gold version metadata: only the user-visible question is provided.
        ranked = retriever.candidates(row["question"])
        selected = retriever.search(row["question"])
        gold = set(row["evidence_ids"])
        top = ranked[:10]
        hits = [float(c["chunk_id"] in gold) for c in top]
        dcg = sum(hit / math.log2(i + 2) for i, hit in enumerate(hits))
        idcg = sum(1 / math.log2(i + 2) for i in range(min(len(gold), 10)))
        selected_ids = {c["chunk_id"] for c in selected}
        scores.append({"id": row["id"], "recall_at_10": len(gold & {c["chunk_id"] for c in top}) / len(gold),
                       "ndcg_at_10": dcg / idcg, "selected_evidence_recall": len(gold & selected_ids) / len(gold),
                       "all_evidence_selected": float(gold <= selected_ids)})
    if not scores:
        raise ValueError("Retrieval evaluation requires answerable labeled queries")
    return {"count": len(scores), "overall": {k: statistics.mean(s[k] for s in scores) for k in scores[0] if k != "id"},
            "per_question": scores, "corpus": retriever.manifest, "retrieval": retriever.settings}


def paired_comparison(left_path, right_path, metric="answer_correct_proxy", seed=42, samples=2000):
    left_rows, right_rows = load_jsonl(left_path), load_jsonl(right_path)
    left = {r["id"]: r for r in left_rows}
    right = {r["id"]: r for r in right_rows}
    if len(left) != len(left_rows) or len(right) != len(right_rows) or left.keys() != right.keys():
        raise ValueError("Paired comparison requires identical unique evaluation IDs")
    differences = {}
    for key in left:
        if left[key]["question"] != right[key]["question"] or left[key]["group"] != right[key]["group"]:
            raise ValueError("Evaluation question/group mismatch")
        differences.setdefault(left[key]["group"], []).append(right[key]["metrics"][metric] - left[key]["metrics"][metric])
    group_names = sorted(differences)
    rng = random.Random(seed)
    bootstrap = []
    for _ in range(samples):
        selected = rng.choices(group_names, k=len(group_names))
        bootstrap.append(statistics.mean(value for group in selected for value in differences[group]))
    return {"metric": metric, "delta_right_minus_left": statistics.mean(v for values in differences.values() for v in values),
            "cluster_bootstrap_ci95": [quantile(bootstrap, 0.025), quantile(bootstrap, 0.975)],
            "groups": len(group_names), "seed": seed,
            "warning": "Few groups yield unstable confidence intervals; synthetic fixtures are not scientific evidence."}
