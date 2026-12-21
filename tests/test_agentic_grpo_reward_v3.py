"""Contract and tool integration tests. No external services or model inference."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import agentic_grpo_reward_v3 as reward
from agentic_grpo_environment import make_environment
from related_docs_retriever import BoundedRetriever

from techrag.io import write_jsonl
from techrag.retrieval import build_index

TASK = {
    "kind": "answerable",
    "question": "Which fields?",
    "requirements": [{"id": "a"}, {"id": "b"}],
    "evidence": [{"chunk_id": "ref", "text": "private reference"}],
}


def final(citations=None):
    return {
        "role": "assistant",
        "content": json.dumps({"answer": "a and b", "citations": citations or [], "abstain": False}),
    }


def body(name="search_docs"):
    return {
        "role": "tool",
        "name": name,
        "content": json.dumps({"documents": [{"chunk_id": "doc", "text": "a and b"}]}),
    }


def decision():
    return {
        "checks": [
            {
                "id": i,
                "answered": True,
                "supported": True,
                "available_in_observed": True,
                "evidence_ids": ["doc"],
            }
            for i in "ab"
        ],
        "material_error": False,
        "scope_or_version_error": False,
        "ungrounded_claims": [],
    }


def calls(n):
    return [
        {
            "role": "assistant",
            "tool_calls": [
                {"function": {"name": "search_docs", "arguments": {"query": "same"}}} for _ in range(n)
            ],
        }
    ]


@pytest.mark.parametrize(
    "messages",
    [
        [],
        [{"role": "assistant", "content": "{}"}],
        [body(), final([{"chunk_id": "ref", "quote": "private reference"}])],
        [body(), final([{"chunk_id": "doc", "quote": "b and a"}])],
        [body("search_web"), final([{"chunk_id": "doc", "quote": "a"}])],
    ],
)
def test_mechanical_gate_never_pays(messages):
    judge = Mock()
    r = reward.score_trajectory_v3(TASK, messages, judge)
    judge.assert_not_called()
    assert r["verdict"] == "X_mechanical" and r["base_reward"] == r["final_reward"] == 0


@pytest.mark.parametrize("kind,label", [("direct", "D"), ("missing_private", "C")])
def test_no_evidence_exemptions_and_whole_answer_audit(kind, label):
    value = decision()
    for c in value["checks"]:
        c.update(available_in_observed=False, evidence_ids=[])
    judge = Mock(return_value=value)
    task = {**TASK, "kind": kind}
    assert reward.score_trajectory_v3(task, [final()], judge)["verdict"] == label
    judge.assert_called_once()
    value["ungrounded_claims"] = [
        {"claim": "a", "category": "fabricated_private_value", "reason": "invented"}
    ]
    assert reward.score_trajectory_v3(task, [final()], judge)["verdict"] == "X"


@pytest.mark.parametrize("key", ["material_error", "scope_or_version_error", "unsupported", "none"])
def test_failures_no_shaping(key):
    d = decision()
    if key == "unsupported":
        d["checks"][0]["supported"] = False
    elif key == "none":
        for c in d["checks"]:
            c.update(answered=False, supported=False)
    else:
        d[key] = True
    r = reward.score_review(TASK, [*calls(12), body(), final()], d)
    assert r["verdict"] == "X" and r["efficiency_penalty"] == r["base_reward"] == r["final_reward"] == 0


@pytest.mark.parametrize("early,label,base", [(True, "P_early_stop", 0.05), (False, "P", 0.2)])
def test_partial_and_strict_order(early, label, base):
    messages = [*calls(9), body(), final()]
    d = decision()
    full = reward.score_review(TASK, messages, d)
    assert (full["verdict"], full["base_reward"], full["efficiency_penalty"], full["final_reward"]) == (
        "F",
        1,
        0.08,
        0.92,
    )
    d["checks"][1].update(
        answered=False, supported=False, available_in_observed=early, evidence_ids=["doc"] if early else []
    )
    r = reward.score_review(TASK, messages, d)
    assert (r["verdict"], r["base_reward"], r["efficiency_penalty"], r["final_reward"]) == (
        label,
        base,
        0,
        base,
    )


@pytest.mark.parametrize("status", sorted(reward.INVALID_STATUSES))
def test_invalid_grace_and_tool_count(status):
    bad = {"role": "tool", "content": json.dumps({"status": status})}
    assert reward.efficiency_penalty([bad]) == 0
    assert reward.efficiency_penalty([bad, bad]) == 0.01
    assert reward.efficiency_penalty([bad, bad, body(), body()]) == 0.02


def test_call_order_serialization_and_name():
    functions = [
        {"name": "read_web", "arguments": {"offset": 0, "url": "u"}},
        {"name": "read_web", "arguments": '{"url":"u","offset":0}'},
        {"name": "search_web", "arguments": {"offset": 0, "url": "u"}},
        {"name": "read_web", "arguments": {"offset": 1, "url": "u"}},
    ]
    assert (
        reward.efficiency_penalty([{"role": "assistant", "tool_calls": [{"function": f} for f in functions]}])
        == 0.04
    )


@pytest.mark.parametrize(
    "mutation", ["unknown", "missing", "unavailable", "duplicate", "claim", "category", "flag", "summary"]
)
def test_invalid_contract_quarantined(mutation):
    d = decision()
    first = d["checks"][0]
    if mutation == "unknown":
        first["evidence_ids"] = ["ref"]
    if mutation == "missing":
        first["evidence_ids"] = []
    if mutation == "unavailable":
        first.update(answered=False, supported=False, evidence_ids=[])
    if mutation == "duplicate":
        first["id"] = "b"
    if mutation == "claim":
        d["ungrounded_claims"] = ["text"]
    if mutation == "category":
        d["ungrounded_claims"] = [{"claim": "a", "category": "style", "reason": "tone"}]
    if mutation == "flag":
        first["answered"] = 1
    judge = Mock(return_value=d)
    r = reward.score_trajectory_v3(
        TASK, [body("search_web" if mutation == "summary" else "read_web"), final()], judge
    )
    assert r["verdict"] == "INVALID" and r["final_reward"] == 0
    assert "private reference" not in str(judge.call_args)
    if mutation == "summary":
        assert not judge.call_args.args[1]["observed_documents"]


@pytest.mark.parametrize("device", ["cuda:1", None])
def test_environment_same_tool_schema_and_split_devices(tmp_path, monkeypatch, device):
    source = tmp_path / "chunks.jsonl"
    write_jsonl(
        source,
        [
            {
                "chunk_id": str(i),
                "doc_id": "d",
                "product": "sglang",
                "version": "v1",
                "title": "guide",
                "text": t,
                "url": "https://example.org",
                "source_type": "local",
            }
            for i, t in enumerate(("sample", "aux", "other"))
        ],
    )
    index = tmp_path / "index"
    build_index(source, index)
    manifest = index / "manifest.json"
    manifest.write_text(json.dumps({**json.loads(manifest.read_text()), "embedding_model": "models/bge-m3"}))
    encoder = Mock(return_value=SimpleNamespace(encode=lambda *a, **kw: [[1]]))
    reranker = Mock(return_value=SimpleNamespace(predict=lambda pairs: [1.0] * len(pairs)))
    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(SentenceTransformer=encoder, CrossEncoder=reranker),
    )
    monkeypatch.setitem(
        sys.modules,
        "faiss",
        SimpleNamespace(read_index=lambda _: SimpleNamespace(search=lambda *a: (None, [[0]]))),
    )
    cfg = {"mode": "sparse", "device": "cpu", "top_k": 1, "candidate_k": 1, "rrf_k": 60, "token_budget": 1200}
    tok = SimpleNamespace(encode=lambda text, **kwargs: list(text))

    def local(settings):
        r = BoundedRetriever(index, settings, count_tokens=len)
        env = make_environment(
            r,
            {"web": {"timeout_seconds": 1, "max_download_bytes": 1000}},
            tok,
            tmp_path,
            lambda *a, **kw: pytest.fail("network"),
        )()
        env.reset("sglang")
        assert json.loads(env.read_document("0"))["status"] == "error"
        response = json.loads(env.search_docs("sample"))
        return response, json.loads(env.read_document(response["documents"][0]["chunk_id"]))

    before = local(cfg)
    hybrid = {
        **cfg,
        "mode": "hybrid",
        "embedding_model": "models/bge-m3",
        "reranker_model": "models/bge-reranker-v2-m3",
    }
    if device:
        hybrid["reranker_device"] = device
    assert local(hybrid) == before
    encoder.assert_called_once_with("models/bge-m3", device="cpu")
    reranker.assert_called_once_with("models/bge-reranker-v2-m3", device=device or "cpu")
