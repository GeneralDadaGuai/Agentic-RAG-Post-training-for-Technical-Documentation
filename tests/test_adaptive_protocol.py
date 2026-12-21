"""Offline contract tests; no model, retrieval index, or network is used."""
import json

import pytest

from techrag.adaptive_protocol import SYSTEM, initial_messages, validate_final


def answer(text="An explanation.", abstain=False, citations=None):
    return {"role": "assistant", "content": json.dumps({
        "answer": text, "abstain": abstain, "citations": citations if citations is not None else [],
    })}


def observed(chunk_id="local:1", text="The default is false.\nOnly version 2 is supported.", **metadata):
    return {"role": "tool", "name": "read_document", "content": json.dumps({
        "documents": [{"chunk_id": chunk_id, "text": text, **metadata}],
    })}


def citation(chunk_id="local:1", quote="The default is false."):
    return {"chunk_id": chunk_id, "quote": quote}


def test_initial_messages_only_supply_system_and_question_and_are_fresh():
    first = initial_messages("How do I use this?")
    assert first == [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "How do I use this?"}]
    first[0]["content"] = "changed"
    assert initial_messages("another question")[0]["content"] == SYSTEM


def test_direct_answer_needs_no_tool_or_citation_but_remains_semantically_unjudged():
    result = validate_final(initial_messages("Explain a general concept.") + [answer()])
    assert result == {"valid": True, "errors": [], "final": {
        "answer": "An explanation.", "abstain": False, "citations": [],
    }, "semantic_assessment_required": True}


def test_explicit_evidence_policy_is_not_inferred_from_question():
    messages = initial_messages("Search and verify the latest API version.") + [answer()]
    assert validate_final(messages)["valid"]
    result = validate_final(messages, evidence_required=True)
    assert not result["valid"]
    assert result["errors"] == ["evidence_required_without_citations"]


def test_clarification_may_have_zero_citations_even_under_evidence_policy():
    result = validate_final([answer("Which installed version are you using?", abstain=True)], evidence_required=True)
    assert result["valid"] and result["semantic_assessment_required"]


def test_local_and_web_body_citations_share_observed_chunk_contract():
    messages = [observed(), observed("web:body:1", "The release date is 2026-01-01.", url="https://docs.example/api")]
    messages.append(answer(citations=[citation(), citation("web:body:1", "The release date is 2026-01-01.")]))
    assert validate_final(messages, evidence_required=True)["valid"]


def test_evidence_already_in_context_does_not_require_another_search():
    messages = initial_messages("A follow-up on the document.") + [observed(), answer(citations=[citation()])]
    assert validate_final(messages, evidence_required=True)["valid"]


def test_citation_must_be_from_tool_observation_not_user_or_assistant_memory():
    content = observed()["content"]
    for role in ("user", "assistant", "system"):
        result = validate_final([{"role": role, "content": content}, answer(citations=[citation()])])
        assert result["errors"] == ["citation_0:chunk_not_observed"]


def test_unknown_citation_rejected_even_when_evidence_not_required():
    result = validate_final([answer(citations=[citation()])])
    assert not result["valid"] and result["errors"] == ["citation_0:chunk_not_observed"]
    assert result["final"]["citations"] == [citation()]


@pytest.mark.parametrize("quote", ["The default is true.", "The default is false. Only version 2 is supported."])
def test_citations_must_be_exact_not_paraphrased_or_whitespace_normalized(quote):
    result = validate_final([observed(), answer(citations=[citation(quote=quote)])])
    assert result["errors"] == ["citation_0:quote_not_verbatim"]


@pytest.mark.parametrize("quote", ["", " \n\t", None, 12])
def test_empty_and_nonstr_quotes_rejected(quote):
    result = validate_final([observed(), answer(citations=[citation(quote=quote)])])
    assert result["errors"] == ["citation_0:empty_or_invalid_quote"]


def test_duplicate_chunk_seen_twice_may_cite_either_actual_body():
    messages = [observed(text="Older observed text."), observed(text="Newer observed text.")]
    messages.append(answer(citations=[citation(quote="Older observed text.")]))
    assert validate_final(messages)["valid"]


@pytest.mark.parametrize("raw", [
    '{"answer":"A","answer":"B","abstain":false,"citations":[]}',
    '{"answer":"A","abstain":false,"citations":[{"chunk_id":"x","quote":"A","quote":"B"}]}',
    '{"answer":"A","abstain":false,"citations":[],"extra":NaN}',
    '```json\n{"answer":"A","abstain":false,"citations":[]}\n```',
])
def test_invalid_or_duplicate_json_is_rejected(raw):
    result = validate_final([{"role": "assistant", "content": raw}])
    assert result["errors"] == ["invalid_final_json"] and result["final"] is None


@pytest.mark.parametrize("obj,error", [
    ({"answer": "A", "abstain": 0, "citations": []}, "abstain_must_be_bool"),
    ({"answer": "", "abstain": False, "citations": []}, "answer_must_be_nonempty_string"),
    ({"answer": "A", "abstain": False, "citations": {}}, "citations_must_be_list"),
    ({"answer": "A", "abstain": False, "citations": [], "mode": "direct"}, "invalid_final_fields"),
    ({"answer": "A", "citations": []}, "abstain_must_be_bool"),
])
def test_final_schema_types_and_keys(obj, error):
    result = validate_final([{"role": "assistant", "content": json.dumps(obj)}])
    assert not result["valid"] and error in result["errors"]


@pytest.mark.parametrize("cite,error", [
    ({"chunk_id": "local:1", "quote": "The default is false.", "url": "x"}, "invalid_fields"),
    ({"chunk_id": "local:1"}, "invalid_fields"),
    ("local:1", "invalid_fields"),
    ({"chunk_id": 1, "quote": "text"}, "invalid_chunk_id"),
])
def test_citation_schema(cite, error):
    result = validate_final([observed(), answer(citations=[cite])])
    assert result["errors"] == ["citation_0:" + error]


def test_tool_request_is_not_a_final():
    final = answer()
    final["tool_calls"] = [{"function": {"name": "search_docs", "arguments": {"query": "x"}}}]
    assert validate_final([final])["errors"] == ["final_requests_tools"]


def test_tool_result_after_answer_cannot_backfill_a_citation():
    result = validate_final([answer(citations=[citation()]), observed()])
    assert result["errors"] == ["missing_final_assistant"]


def test_recovered_error_does_not_fail_a_later_answer():
    messages = [{"role": "tool", "content": '{"error":"transient"}'},
                {"role": "tool", "content": "malformed result"}, observed(), answer(citations=[citation()])]
    assert validate_final(messages, evidence_required=True)["valid"]


def test_ambiguous_duplicate_keys_in_tool_document_supply_no_evidence():
    tool = {"role": "tool", "content": '{"documents":[{"chunk_id":"local:1","text":"A","text":"B"}]}'}
    result = validate_final([tool, answer(citations=[citation(quote="B")])])
    assert result["errors"] == ["citation_0:chunk_not_observed"]


def test_abstaining_does_not_allow_fabricated_citations():
    result = validate_final([answer("Cannot tell.", abstain=True, citations=[citation()])])
    assert result["errors"] == ["citation_0:chunk_not_observed"]


def test_mechanically_valid_false_claim_still_requires_semantic_review():
    result = validate_final([observed(), answer("The default is true.", citations=[citation()])])
    assert result["valid"] and result["semantic_assessment_required"]


@pytest.mark.parametrize("messages,error", [([], "missing_final_assistant"),
    ([{"role": "user", "content": "Hi"}], "missing_final_assistant"),
    ([{"role": "assistant", "content": None}], "final_content_must_be_string"),
    ([{"role": "assistant", "content": "[]"}], "final_must_be_object")])
def test_missing_or_nonobject_final(messages, error):
    assert validate_final(messages)["errors"] == [error]


def test_evidence_policy_requires_real_boolean():
    result = validate_final([answer()], evidence_required="false")
    assert result["errors"] == ["evidence_required_must_be_bool"]
