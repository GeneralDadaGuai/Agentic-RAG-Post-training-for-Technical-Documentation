#!/usr/bin/env python3
"""Read-only main-data audit; select old questions without converting trajectories.

Only the new output directory is written. No network, model, credentials, or old
files are accessed beyond explicitly listed data/protocol inputs. Candidate
records are an inventory, not an SFT export or new eligibility decision.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from techrag.adaptive_protocol import SYSTEM, validate_final


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def norm(text):
    return " ".join(str(text).split()).casefold()


def resolve(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def rel(path):
    return str(Path(path).resolve().relative_to(ROOT))


def docs_in(row):
    """All targets and actually observed documents, including distractors."""
    docs = []
    errors = []
    evidence = row.get("evidence", [])
    if not isinstance(evidence, list):
        errors.append("non_list_evidence")
    else:
        docs.extend(evidence)
    for message in row.get("messages", []):
        if message.get("role") != "tool":
            continue
        try:
            payload = json.loads(message.get("content", ""))
            if not isinstance(payload, dict):
                raise ValueError("tool result is not object")
            observed = payload.get("documents", [])
            if not isinstance(observed, list):
                raise ValueError("documents is not list")
            docs.extend(observed)
        except (ValueError, TypeError):
            errors.append("unparseable_tool_observation")
    if any(not isinstance(d, dict) or not isinstance(d.get("doc_id"), str) for d in docs):
        errors.append("unmapped_document_record")
    return [d for d in docs if isinstance(d, dict)], errors


def incompatibilities(row, page_groups):
    result = []
    messages = row.get("messages", [])
    if not messages or messages[0] != {"role": "system", "content": SYSTEM}:
        result.append("adaptive_system_mismatch")
    names = [t.get("function", {}).get("name") for t in row.get("tools", [])]
    if names != ["search_docs", "read_document", "search_web", "read_web"]:
        result.append("four_tool_schema_missing_or_mismatch")
    for name in ("fact_family", "category", "evidence_required", "generation_metadata"):
        if name not in row:
            result.append("missing_" + name)
    if set(row.get("source_groups", [])) != set(page_groups):
        result.append("legacy_source_groups_require_page_mapping")
    if row.get("construction") != "teacher_policy_actual_host_tools":
        result.append("not_adaptive_teacher_collection_provenance")
    if row.get("label_origin") != "teacher_generated":
        result.append("no_adaptive_teacher_label_origin")
    if row.get("sft_loss_start_message") is not None:
        result.append("partial_trajectory_loss_boundary")
    if not validate_final(messages)["valid"]:
        result.append("adaptive_mechanical_final_failed")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="outputs/adaptive-main-preparation-v1")
    parser.add_argument("--source-plan", default="outputs/adaptive-domestic-sources-v1/pilot/source_plan.json")
    parser.add_argument("--runtime", default="outputs/adaptive-domestic-sources-v1/pilot/runtime.json")
    parser.add_argument("--max-replay", type=int, default=600)
    args = parser.parse_args()
    if not 1 <= args.max_replay <= 600:
        parser.error("max-replay must be between 1 and 600")
    output = resolve(args.output)
    if output.exists():
        parser.error("Output must be a new directory; prior audits are immutable")
    old = ROOT / "outputs/data-expansion-v6/export-v1/train.jsonl"
    contract_path = ROOT / "outputs/adaptive-sft-v1-plan/data_contract.json"
    exclusions_path = ROOT / "outputs/data-expansion-v6/evidence-use-repair-v1/source_exclusions.json"
    eval_exclusions_path = ROOT / "outputs/data-expansion-v6/evidence-use-repair-v1/eval/source_exclusions_for_train.json"
    plan_path, runtime_path = resolve(args.source_plan), resolve(args.runtime)
    plan, runtime, contract = read(plan_path), read(runtime_path), read(contract_path)
    exclusions, eval_exclusions = read(exclusions_path), read(eval_exclusions_path)
    index = resolve(runtime["index_dir"]) / "chunks.jsonl"
    index_manifest = index.parent / "manifest.json"
    files = [Path(__file__).resolve(), old, contract_path, exclusions_path, eval_exclusions_path,
             plan_path, runtime_path, index, index_manifest, ROOT / "src/techrag/adaptive_protocol.py",
             ROOT / "scripts/train_adaptive_sft.py", ROOT / "src/techrag/adaptive_collection.py"]
    frozen = {rel(p): sha(p) for p in files}
    allowed = set(plan["train"]["source_groups"])
    forbidden = set(plan["excluded_groups"]) | set(plan["dev"]["source_groups"]) | set(plan["reserved_test"]["source_groups"])
    assert not allowed & forbidden
    doc_groups = {}
    for source in plan["sources"]:
        for doc_id in source.get("doc_ids", []):
            if doc_id in doc_groups and doc_groups[doc_id] != source["group"]:
                raise ValueError("Conflicting doc_id source-group mapping")
            doc_groups[doc_id] = source["group"]
    index_doc_ids = set()
    index_chunk_ids = set()
    with index.open() as stream:
        for line in stream:
            chunk = json.loads(line)
            index_doc_ids.add(chunk["doc_id"])
            index_chunk_ids.add(chunk["chunk_id"])
    blocked_doc_ids = set(exclusions.get("blocked", {}).get("doc_ids", []))
    for name in ("eval_source_doc_ids", "eval_source_document_ids", "eval_original_doc_ids"):
        blocked_doc_ids.update(eval_exclusions.get(name, []))
    blocked_questions = {norm(q) for q in plan.get("diagnostic_excluded_questions", [])}
    blocked_facts = set(plan.get("excluded_fact_families", [])) | set(plan["dev"]["fact_families"])
    eligible, rejected = [], []
    all_incompat = Counter()
    question_seen, id_seen, fact_seen = set(), set(), set()
    total = 0
    with old.open("rb") as stream:
        for number, raw in enumerate(stream, 1):
            if not raw.strip():
                continue
            total += 1
            row = json.loads(raw)
            documents, reasons = docs_in(row)
            doc_ids = {d.get("doc_id", "") for d in documents}
            # Never translate c4/c5/c6 IDs heuristically: require an exact mapping.
            groups = {doc_groups[d] for d in doc_ids if d in doc_groups}
            if not doc_ids or not doc_ids <= index_doc_ids:
                reasons.append("document_absent_from_new_train_index")
            if not doc_ids <= set(doc_groups) or not groups <= allowed or groups & forbidden:
                reasons.append("source_not_explicitly_allowed_train_page")
            aliases = {str(d[k]) for d in documents for k in ("doc_id", "original_doc_id") if d.get(k)}
            if aliases & blocked_doc_ids:
                reasons.append("historical_heldout_or_eval_document")
            target_chunks = set(row.get("evidence_ids", []))
            if not target_chunks or not target_chunks <= index_chunk_ids:
                reasons.append("target_chunk_absent_from_new_train_index")
            question = norm(row.get("question", ""))
            facts = tuple(sorted(set(row.get("canonical_fact_family_ids") or row.get("fact_family_ids") or [])))
            if question in blocked_questions or set(facts) & blocked_facts:
                reasons.append("diagnostic_or_development_question_or_fact")
            if not question or not facts:
                reasons.append("missing_original_question_or_fact_ids")
            if row.get("split") != "train" or row.get("reviewed") is not True or row.get("training_eligible") is not True:
                reasons.append("not_approved_legacy_training_row")
            if any(c.get("function", {}).get("name") not in {"search_docs", "read_document"}
                   for m in row.get("messages", []) for c in m.get("tool_calls", [])):
                reasons.append("not_local_tool_trajectory")
            if reasons:
                rejected.append({"original_id": row.get("id"), "line_number": number, "reasons": sorted(set(reasons))})
                continue
            if question in question_seen or row.get("id") in id_seen or facts in fact_seen:
                rejected.append({"original_id": row.get("id"), "line_number": number,
                                 "reasons": ["duplicate_id_question_or_original_fact_tuple"]})
                continue
            question_seen.add(question)
            id_seen.add(row.get("id"))
            fact_seen.add(facts)
            incompatible = incompatibilities(row, groups)
            all_incompat.update(incompatible)
            calls = Counter(c["function"]["name"] for m in row["messages"] for c in m.get("tool_calls", []))
            eligible.append({"schema": "adaptive-replay-question-inventory-v1",
                "status": "source_screened_question_not_converted_or_approved_for_adaptive_sft",
                "original_file": rel(old), "original_file_sha256": frozen[rel(old)],
                "line_number": number, "original_line_sha256": hashlib.sha256(raw).hexdigest(),
                "original_id": row["id"], "question": row["question"],
                "original_question_sha256": hashlib.sha256(row["question"].encode()).hexdigest(),
                "original_messages_sha256": hashlib.sha256(json.dumps(row["messages"], sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest(),
                "original_fact_family_ids": list(facts), "original_kind": row.get("kind"),
                "original_product": row.get("product"), "original_version": row.get("version"),
                "mapped_page_groups": sorted(groups), "doc_ids": sorted(doc_ids),
                "original_target_chunk_ids": sorted(target_chunks), "original_tool_calls": dict(calls),
                "original_evidence_sha256": hashlib.sha256(json.dumps(row.get("evidence", []), sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest(),
                "adaptive_incompatibilities": incompatible,
                "next_use": "Reuse original question and private evidence for a newly frozen, real-tool construction; do not copy old messages as adaptive training data."})
    # Deterministic round robin across page combinations avoids taking only the
    # earliest product block. Original fact tuples are kept, never relabeled.
    buckets = defaultdict(deque)
    for row in eligible:
        buckets[tuple(row["mapped_page_groups"])].append(row)
    selected = []
    while buckets and len(selected) < args.max_replay:
        for group in sorted(list(buckets)):
            selected.append(buckets[group].popleft())
            if not buckets[group]:
                del buckets[group]
            if len(selected) == args.max_replay:
                break
    reject_counts = Counter(reason for row in rejected for reason in row["reasons"])
    selected_incompat = Counter(reason for row in selected for reason in row["adaptive_incompatibilities"])
    latest = ROOT / "outputs/adaptive-sft-pilot-v1/final_status.json"
    request_snapshot = read(latest).get("requests", {}) if latest.exists() else {}
    if latest.exists():
        frozen[rel(latest)] = sha(latest)
    accepted_inventory = []
    for export in [ROOT / "outputs/adaptive-sft-pilot-v1/reviewed-segments-v1/export/train.sft.jsonl"]:
        if export.exists():
            frozen[rel(export)] = sha(export)
            with export.open() as stream:
                accepted_inventory.extend(json.loads(line) for line in stream if line.strip())
    historical_counts = Counter(row.get("category", "unknown") for row in accepted_inventory)
    remaining = {"new_target": contract["new_trajectories"], "replay_target": contract["replay"],
        "main_ready_new": 0, "main_ready_replay": 0,
        "new_still_requires_main_qualification": contract["new_trajectories"],
        "replay_still_requires_adaptive_construction_and_review": contract["replay"],
        "replay_source_screened_question_inventory": len(selected),
        "replay_question_inventory_shortfall": max(0, contract["replay"] - len(selected)),
        "existing_reviewed_pilot_train_by_category": dict(historical_counts),
        "pilot_credit_policy": "Retain original pilot exports; credit only after current protocol compatibility and main source/fact split checks. Current main-ready credit is zero."}
    blockers = ["formal_40_dev_80_test_questions_not_frozen",
        "formal_diverse_web_source_inventory_and_fact_families_not_frozen",
        "formal_1200_new_600_replay_campaign_budget_not_registered",
        "600_replay_not_converted_or_regenerated_under_adaptive_protocol",
        "main_multibatch_review_dedup_export_not_implemented",
        "fresh_vs_continued_adapter_comparison_not_preregistered_or_run"]
    summary = {"schema": "adaptive-main-readiness-v1", "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "preparation_inventory_ready_main_training_blocked", "main_training_ready": False,
        "old_rows_scanned": total, "source_eligible_unique_rows": len(eligible),
        "selected_replay_questions": len(selected), "screened_out_rows": len(rejected),
        "source_eligible_not_selected": len(eligible)-len(selected), "rejection_reason_counts": dict(reject_counts),
        "selected_unique_page_groups": len({g for row in selected for g in row["mapped_page_groups"]}),
        "selected_unique_doc_ids": len({g for row in selected for g in row["doc_ids"]}),
        "selected_original_kind_counts": dict(Counter(row["original_kind"] for row in selected)),
        "selected_original_product_counts": dict(Counter(row["original_product"] or "unspecified" for row in selected)),
        "selected_incompatibility_counts": dict(selected_incompat),
        "all_source_eligible_incompatibility_counts": dict(all_incompat), "remaining": remaining,
        "reserved_test": plan.get("reserved_test"), "evaluation_scope": plan.get("evaluation_scope"),
        "request_accounting_snapshot": request_snapshot, "blockers": blockers,
        "selection_rules": ["Exact doc_id and target chunk membership in frozen new train index",
            "All original evidence and actually observed distractors must map to allowed train page groups",
            "Exclude source-plan dev, reserved test, excluded groups, historical blocked doc aliases and diagnostic questions",
            "Deduplicate original IDs, normalized questions and complete original canonical fact tuples",
            "No messages, factual labels, training labels, or old source files changed"],
        "scope_limitations": ["Source/fact identity checks do not establish new semantic correctness or universal historical non-exposure",
            "Original fact tuples are existing metadata, not new adaptive fact-family approvals",
            "Original multi-document evidence does not automatically satisfy local-plus-web combined quota"],
        "next_executable_stage": {"input": "replay_candidates.jsonl", "batch_max_tasks": 64,
            "actions": ["Freeze main holdout sources and independent development/test questions before further main question construction",
                "Map selected original facts to reviewed main plan; use question alone as teacher policy input",
                "Execute tools against frozen train index with current adaptive four-tool protocol; preserve old row SHA and new trace receipts",
                "Independently review semantics, citation and routing; reject failures without relabeling original trajectories",
                "Merge reviewed batches only after duplicate/source/fact checks; run tokenizer/mask preflight"]},
        "hash_plan": {"audited_inputs_sha256": frozen,
            "future_frozen_artifacts": ["main_source_plan.json", "main_private_eval_rubric.json", "main_public_dev_tasks.jsonl",
                "sealed_test_manifest.json", "campaign_budget.json", "runtime_config.json", "batch_task_plans",
                "candidate_receipts", "independent_reviews", "main_export_manifest.json"]},
        "external_requests": 0, "teacher_calls": 0, "optimizer_updates": 0}
    for name, expected in frozen.items():
        if sha(ROOT / name) != expected:
            raise RuntimeError("Input changed during audit: " + name)
    output.mkdir(parents=True)
    for name, rows in [("replay_candidates.jsonl", selected), ("replay_exclusions.jsonl", rejected)]:
        with (output / name).open("w") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    summary["output_sha256"] = {name: sha(output / name) for name in ("replay_candidates.jsonl", "replay_exclusions.jsonl")}
    (output / "readiness.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    report = f"""# 正式自适应 SFT 数据准备审计

仅执行本地只读筛选。旧 {total} 条样本保持原样；筛出 {len(eligible)} 条来源合规且去重的问题，保存其中 {len(selected)} 条供后续实际工具重新构造，涉及 {summary['selected_unique_page_groups']} 个页面组。它们不是已转换、已审核的自适应训练数据。

筛选同时检查原目标证据与实际观察到的干扰文档，必须逐一命中新 train 索引及页组；排除当前 dev/test/diagnostic 和历史排除记录。去重依据原 ID、标准化问题、原有事实族完整组合。清单保存原文件 SHA、原始行 SHA、行号、原问题、原事实族及页组，不修改原消息或训练标签。

正式目标仍为 1200 新轨迹 + 600 回放；目前 main-ready 均为 0。回放问题库存 {len(selected)}，距 600 的库存缺口 {remaining['replay_question_inventory_shortfall']}；全部 600 仍须新协议构造或经单独认证的回放转换与审核。旧协议 pilot 的通过项保留记录，不自动冲抵正式目标。

四工具协议不兼容统计：
"""
    report += "\n".join(f"- {name}: {count}" for name, count in sorted(selected_incompat.items()))
    report += "\n\n正式阶段阻断项：\n\n" + "\n".join(f"- {item}" for item in blockers)
    report += "\n\n执行顺序：先冻结独立评估来源与新 campaign 请求预算，再以最多64题分片复用清单问题，真实调用新协议工具，独立审核，跨批去重与来源隔离合并，最后 tokenizer/mask 预检及 fresh/v6 对照。原证据只用于私有设计与核验，不作为额外用户信息注入教师策略。多文档本地题不自动计作本地加网页组合题。\n\n详细输入与输出 SHA、计数和当前预算快照见 readiness.json。未调用网络、教师或训练。\n"
    (output / "REPORT.md").write_text(report, encoding="utf-8")
    print(json.dumps({key: summary[key] for key in ("status", "old_rows_scanned", "source_eligible_unique_rows", "selected_replay_questions", "selected_unique_page_groups", "selected_incompatibility_counts", "remaining", "output_sha256")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
