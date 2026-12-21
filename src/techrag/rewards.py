from __future__ import annotations

import re

from .protocol import final_answer, observed_documents, tool_statistics


def normalize(text):
    return re.sub(r"\s+", "", text.casefold())


def score_trajectory(messages, qa):
    """Deterministic annotation-based proxies, NOT a semantic entailment judge."""
    if qa.get("scoring_parts_json"):
        import json
        from .composite_scoring import score_composite
        plain = {k: v for k, v in qa.items() if k != "scoring_parts_json"}
        return score_composite(messages, plain, json.loads(qa["scoring_parts_json"]))[0]
    answer = final_answer(messages)
    stats = tool_statistics(messages)
    observed = observed_documents(messages)
    expected = set(qa["evidence_ids"])
    base = {"format_valid": float(answer is not None), "answer_correct_proxy": 0.0,
            "evidence_proxy": 0.0, "quote_validity": 0.0, "citation_precision_proxy": 0.0,
            "evidence_recall": 0.0, "retrieved_evidence_recall": len(expected & observed.keys()) / max(1, len(expected)),
            "abstained": 0.0, **stats}
    if answer is None:
        return base
    base["abstained"] = float(answer["abstain"])
    if not qa["answerable"]:
        base["answer_correct_proxy"] = float(answer["abstain"])
        # No citation is required for an appropriately unsupported answer.
        base["evidence_proxy"] = float(answer["abstain"] and not answer["citations"])
        return base
    if answer["abstain"]:
        return base
    version = qa.get("scoring_version", "legacy-v1")
    if version not in {"legacy-v1", "lexical-v2"}:
        raise ValueError(f"Unknown scoring version: {version}")
    text = normalize(answer["answer"])
    required = qa["answer_groups"]
    correct = bool(required) and all(any(normalize(alias) in text for alias in group) for group in required)
    forbidden = any(normalize(term) in text for term in qa.get("forbidden_answers", []))
    if version == "lexical-v2":
        from .scoring_v2 import answer_diagnostics
        correct = answer_diagnostics(answer["answer"], qa)["correct"]
        forbidden = False
    base["answer_correct_proxy"] = float(correct and not forbidden)
    citations = answer["citations"]
    supported_ids = set()
    # Duplicate citations cannot inflate precision or coverage.
    unique = {(c["chunk_id"], c["quote"]) for c in citations}
    valid_quotes = supported = 0
    for chunk_id, quote in unique:
        doc = observed.get(chunk_id)
        if doc and quote.strip() and quote in doc["text"]:
            valid_quotes += 1
            if chunk_id in expected:
                supported += 1
                supported_ids.add(chunk_id)
    precision = supported / max(1, len(unique))
    recall = len(supported_ids) / max(1, len(expected))
    base.update(quote_validity=valid_quotes / max(1, len(unique)), citation_precision_proxy=precision,
                evidence_recall=recall, evidence_proxy=(2 * precision * recall / (precision + recall)
                                                       if precision + recall else 0.0))
    return base


def reward_value(metrics, settings):
    if not metrics["format_valid"]:
        return -1.0
    correct = metrics["answer_correct_proxy"]
    variant = settings["variant"]
    if variant == "answer_only":
        return correct
    if variant not in {"evidence", "evidence_gated", "evidence_unconditional"}:
        raise ValueError(f"Unknown reward variant: {variant}")
    result = correct + settings["evidence_weight"] * metrics["evidence_proxy"]
    qualified = correct >= settings["qualification_threshold"] and metrics["evidence_proxy"] >= settings["qualification_threshold"]
    if variant == "evidence_unconditional" or (variant == "evidence_gated" and qualified):
        # Bound cost pressure; partial-evidence answers can still compete and need separate evaluation.
        penalty = settings["call_cost"] * metrics["calls"] + settings["repeat_cost"] * metrics["repeats"]
        result -= min(0.2, penalty)
    return result


def make_reward(settings):
    def evidence_reward(completions, answerable, answer_groups, evidence_ids, **kwargs):
        values = []
        forbidden = kwargs.get("forbidden_answers", [[] for _ in completions])
        for i, completion in enumerate(completions):
            messages = completion if isinstance(completion, list) else [{"role": "assistant", "content": completion}]
            qa = {"answerable": answerable[i], "answer_groups": answer_groups[i],
                  "evidence_ids": evidence_ids[i], "forbidden_answers": forbidden[i] or []}
            for field in ("scoring_version", "forbidden_contexts", "scoring_parts_json"):
                if field in kwargs:
                    qa[field] = kwargs[field][i]
            values.append(reward_value(score_trajectory(messages, qa), settings))
        return values
    return evidence_reward
