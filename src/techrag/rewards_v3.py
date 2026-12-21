"""Offline v3.1 reward kernel. Not connected to the training callback.

Semantic judgments are explicit, versioned inputs, never inferred from v2 aliases.
Callers must supply a complete same-prompt rollout group (not different policies).
"""
from dataclasses import dataclass
import hashlib
import json
import math
from typing import Callable

from .protocol import final_answer, observed_documents

VERSION = 'grounded-v3.1-offline'


def input_hash(messages, rubric):
    payload = json.dumps({'messages': messages, 'rubric': rubric}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()


@dataclass(frozen=True)
class Review:
    input_hash: str
    reviewer: str
    version: str
    status: str  # reviewed or uncertain
    # One bool per required fact, in the externally reviewed rubric order.
    grounded_facts: tuple[bool, ...]
    # One bool per deduplicated substantive claim in the final answer.
    supported_claims: tuple[bool, ...]
    major_error: bool = False
    abstention_appropriate: bool = False
    explanation_valid: bool = False
    search_adequate: bool = False


@dataclass(frozen=True)
class Quality:
    base: float | None
    success: bool
    status: str
    coverage: float = 0.0
    support: float = 0.0


def assess_quality(messages, rubric, review: Review | None):
    """Rubric requires answerable: bool and required_facts: list[str].

    Semantic review confirms truth AND actual cited support, not merely relevance.
    Missing/uncertain/stale reviews yield no score, rather than an incorrect label.
    """
    answer = final_answer(messages)
    if answer is None:
        return Quality(-1.0, False, 'invalid_format')
    if review is None or review.status != 'reviewed':
        return Quality(None, False, 'needs_review')
    if review.input_hash != input_hash(messages, rubric):
        return Quality(None, False, 'stale_review')
    if not review.reviewer or not review.version:
        raise ValueError('Review provenance is required')
    if type(rubric.get('answerable')) is not bool:
        raise ValueError('answerable must be bool')
    facts = rubric.get('required_facts')
    if not isinstance(facts, list) or any(not isinstance(x, str) or not x.strip() for x in facts):
        raise ValueError('required_facts must be a list of nonempty strings')
    if len(review.grounded_facts) != len(facts):
        raise ValueError('Review must cover every required fact')
    flags = (*review.grounded_facts, *review.supported_claims, review.major_error,
             review.abstention_appropriate, review.explanation_valid, review.search_adequate)
    if any(type(x) is not bool for x in flags):
        raise ValueError('Semantic flags must be actual booleans')
    # A nonempty answer must have an explicit claim inventory. In particular,
    # all(()) must not make a refusal with unreviewed assertions a success.
    if answer['answer'].strip() and not review.supported_claims:
        return Quality(None, False, 'incomplete_claim_review')
    docs = observed_documents(messages)
    citations = answer['citations']
    valid_citations = all(c['chunk_id'] in docs and bool(c['quote'].strip())
                          and c['quote'] in docs[c['chunk_id']]['text'] for c in citations)
    if not rubric['answerable']:
        # No gold citation is required to establish an appropriately limited refusal.
        success = (answer['abstain'] and bool(answer['answer'].strip())
                   and review.abstention_appropriate and review.explanation_valid
                   and review.search_adequate and not review.major_error
                   and all(review.supported_claims) and valid_citations)
        return Quality(float(success), success, 'correct_refusal' if success else 'failed_refusal')
    if not facts:
        raise ValueError('Answerable tasks need a nonempty reviewed fact rubric')
    if answer['abstain'] or review.major_error:
        return Quality(0.0, False, 'wrong_refusal_or_major_error')
    if not answer['answer'].strip() or not citations or not valid_citations:
        return Quality(0.0, False, 'unverified_citations')
    coverage = sum(review.grounded_facts) / len(facts)
    support = sum(review.supported_claims) / max(1, len(review.supported_claims))
    success = coverage == 1 and support == 1
    base = 1.0 if success else 0.4 * min(coverage, support)
    return Quality(base, success, 'success' if success else 'partial', coverage, support)


def observation_cost(messages, encode: Callable[[str], list[int]]):
    """Count executed calls using tool responses and actual visible response tokens.

    Counts repeats and errors. Assumes one tool response per execution; callers
    with a batched/custom executor must instead use execution-event instrumentation.
    Excludes unexecuted tool requests at the trajectory budget limit.
    """
    responses = [m for m in messages if m.get('role') == 'tool']
    return len(responses), sum(len(encode(m.get('content') or '')) for m in responses)


def score_group(qualities, costs, prompt_ids, *, reference_calls=None,
                reference_tokens=None, efficiency_weight=0.1):
    """Return centered, NOT standard-deviation-normalized offline advantages.

    A missing review quarantines the whole group. Missing reference budgets
    disable only efficiency. The caller must guarantee same-policy cohort identity.
    """
    n = len(qualities)
    if not n or len(costs) != n or len(prompt_ids) != n or len(set(prompt_ids)) != 1:
        raise ValueError('Supply one complete, nonempty same-prompt group')
    if not math.isfinite(efficiency_weight) or not 0 <= efficiency_weight <= 0.1:
        raise ValueError('efficiency_weight must be in [0, 0.1]')
    if any(q.base is None for q in qualities):
        return {'status': 'needs_review', 'rewards': None, 'advantages': None}
    for q in qualities:
        if not math.isfinite(q.base) or (q.success and q.base != 1):
            raise ValueError('Invalid quality score')
        if not q.success and q.base != -1 and not 0 <= q.base <= 0.4:
            raise ValueError('Invalid unsuccessful quality score')
    for calls, tokens in costs:
        if any(not math.isfinite(v) or v < 0 for v in (calls, tokens)):
            raise ValueError('Costs must be finite and nonnegative')
    budget_ok = reference_calls is not None and reference_tokens is not None
    if budget_ok and any(not math.isfinite(v) or v <= 0 for v in (reference_calls, reference_tokens)):
        raise ValueError('Reference budgets must be finite and positive')
    qualified = [i for i, q in enumerate(qualities) if q.success]
    efficiency = [0.0] * n
    efficiency_enabled = efficiency_weight > 0 and budget_ok and len(qualified) >= 2
    if efficiency_enabled:
        normalized = [0.5 * c / reference_calls + 0.5 * t / reference_tokens for c, t in costs]
        for i in qualified:
            efficiency[i] = sum(max(-1.0, min(1.0, normalized[j] - normalized[i]))
                                for j in qualified if j != i) / (len(qualified) - 1)
    rewards = [q.base + efficiency_weight * e for q, e in zip(qualities, efficiency)]
    mean = sum(rewards) / n
    return {'status': 'scored', 'rewards': rewards, 'efficiency': efficiency,
            'advantages': [r - mean for r in rewards], 'success_count': len(qualified),
            'efficiency_enabled': efficiency_enabled,
            'version': VERSION}
