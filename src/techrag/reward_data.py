"""Validated private rubrics for semantic GRPO rewards.

These helpers never infer facts from answer aliases and never turn old SFT
reviews into reviews of newly generated completions. Only ``question`` is model
input; all ``v3_*`` fields are reward-side metadata.
"""
from __future__ import annotations

import copy
import hashlib
import json


SCHEMA_VERSION = "grounded-v3-task-1"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def _digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def validate_reward_rows(rows):
    """Validate private reward inputs before a model or judge is loaded.

    Returns the original rows for convenient use by callers. This is structural
    validation of already reviewed rubrics, not a new semantic endorsement.
    Test rows and SFT completions are deliberately rejected at this boundary.
    """
    _require(isinstance(rows, list) and bool(rows), "Reward rows must be a nonempty list")
    ids = set()
    for row in rows:
        _require(isinstance(row, dict), "Each reward row must be an object")
        qid = row.get("id")
        _require(_nonempty(qid) and qid not in ids, f"Missing or duplicate task id: {qid}")
        ids.add(qid)
        _require(_nonempty(row.get("question")), f"{qid}: question is required")
        _require(row.get("split") in ("train", "dev"), f"{qid}: only train/dev rows allowed")
        _require(not any(k in row for k in ("messages", "answer", "target_citations", "prompt")),
                 f"{qid}: source completion or constructed prompt leaked into reward dataset")
        rubric = row.get("v3_rubric")
        _require(isinstance(rubric, dict), f"{qid}: v3_rubric is required")
        _require(type(rubric.get("answerable")) is bool, f"{qid}: answerable must be bool")
        facts = rubric.get("required_facts")
        _require(isinstance(facts, list) and all(_nonempty(f) for f in facts),
                 f"{qid}: required_facts must contain nonempty strings")
        _require(len(facts) == len(set(facts)), f"{qid}: duplicate required facts")
        _require(rubric.get("question") == row["question"], f"{qid}: rubric/question mismatch")
        if rubric["answerable"]:
            _require(bool(facts), f"{qid}: answerable task needs reviewed facts")
        else:
            _require(not facts, f"{qid}: unanswerable task must not have answerable facts")
            _require(_nonempty(rubric.get("missing_information")),
                     f"{qid}: unanswerable task needs a reviewed missing-information boundary")
        evidence = row.get("v3_reference_evidence")
        _require(isinstance(evidence, list) and bool(evidence), f"{qid}: reference evidence is required")
        chunk_ids = set()
        for doc in evidence:
            _require(isinstance(doc, dict), f"{qid}: evidence must be an object")
            cid = doc.get("chunk_id")
            _require(_nonempty(cid) and cid not in chunk_ids, f"{qid}: duplicate/missing evidence id")
            chunk_ids.add(cid)
            _require(_nonempty(doc.get("text")), f"{qid}: evidence text is required")
            if "split" in doc:
                _require(doc["split"] == row["split"], f"{qid}: evidence partition mismatch")
    return rows


def build_v3_rows(source_rows):
    """Derive reward tasks from eligible, semantically reviewed SFT source rows.

    No missing fact or refusal annotation is filled in automatically. Source
    reviews establish rubric provenance only and are never supplied as reviews
    of policy completions. Efficiency budgets are intentionally absent.
    """
    result = []
    for source in source_rows:
        qid = source.get("id", "<missing>")
        _require(source.get("reviewed") is True and source.get("training_eligible") is True,
                 f"{qid}: source must be reviewed and eligible")
        full = source.get("content_review", {})
        quote = source.get("quote_only_review", {})
        _require(full.get("status") == "reviewed" and quote.get("status") == "reviewed",
                 f"{qid}: both source reviews must be completed")
        for key in ("rubric_supported", "rubric_matches_question"):
            _require(quote.get(key) is True, f"{qid}: missing positive rubric review: {key}")
        facts = source.get("required_facts")
        _require(isinstance(facts, list), f"{qid}: missing reviewed required_facts; no inference allowed")
        checks = full.get("required_facts")
        _require(isinstance(checks, list) and len(checks) == len(facts),
                 f"{qid}: source review must cover every required fact")
        _require(all(isinstance(check, dict) and type(check.get("index")) is int for check in checks)
                 and {check["index"] for check in checks} == set(range(len(facts))),
                 f"{qid}: source fact review indices mismatch")
        for check in checks:
            _require(all(check.get(k) is True for k in
                         ("correct", "supported_by_selected_quotes", "supported_by_observed_documents")),
                     f"{qid}: source fact review is not fully supported")
        if source.get("answerable") is False:
            _require(quote.get("private_refusal_appropriate") is True,
                     f"{qid}: missing positive refusal-boundary review")
        _require(isinstance(source.get("review_provenance"), dict) and source["review_provenance"],
                 f"{qid}: review provenance required")
        row = {k: copy.deepcopy(source[k]) for k in
               ("id", "question", "split", "group", "kind", "product", "corpus_version",
                "canonical_fact_family_ids", "fact_family_ids", "family_id") if k in source}
        row.update({
            "reviewed": True,
            "training_eligible": True,
            "human_validated": source.get("human_validated") is True,
            "v3_rubric": {
                "schema_version": SCHEMA_VERSION,
                "question": source.get("question"),
                "answerable": source.get("answerable"),
                "required_facts": copy.deepcopy(facts),
                "missing_information": source.get("missing_information"),
                "kind": source.get("kind"),
                "version": source.get("version"),
            },
            "v3_reference_evidence": copy.deepcopy(source.get("evidence")),
            "v3_source": {
                "record_sha256": _digest(source),
                "rubric_review_sha256": _digest(quote),
                "review_provenance": copy.deepcopy(source["review_provenance"]),
                "source_eligibility_scope": source.get("eligibility_scope"),
                "scope": "Reused reviewed task rubric only; new policy outputs require new semantic reviews",
            },
        })
        result.append(row)
    return validate_reward_rows(result)
