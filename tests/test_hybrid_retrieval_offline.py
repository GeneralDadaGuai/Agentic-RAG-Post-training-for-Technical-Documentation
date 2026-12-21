"""No model downloads or GPU required: exercise the actual hybrid constructor."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from related_docs_retriever import BoundedRetriever

from techrag.io import write_jsonl
from techrag.retrieval import build_index
from techrag.retrieval_v2 import RetrieverV2, make_tools

SETTINGS = {
    "mode": "hybrid",
    "embedding_model": "fake",
    "reranker_model": "fake-reranker",
    "device": "cpu",
    "candidate_k": 2,
    "top_k": 2,
    "rrf_k": 60,
    "selector": "coverage",
    "token_budget": 1800,
    "coverage_weight": 0.35,
    "redundancy_weight": 0.25,
}


@pytest.fixture
def hybrid(tmp_path, monkeypatch):
    calls = {"encode": [], "predict": [], "search": []}

    class Encoder:
        def __init__(self, path, device):
            assert path == "fake" and device == "cpu"

        def encode(self, texts, normalize_embeddings):
            calls["encode"].append(texts)
            assert normalize_embeddings
            return np.array([[1.0, 0.0]], dtype="float32")

    class Reranker:
        def __init__(self, path, device):
            assert path == "fake-reranker" and device == "cpu"

        def predict(self, pairs):
            calls["predict"].append(pairs)
            return np.array([10.0 if "target1" in text else 0.0 for _, text in pairs])

    class Dense:
        def search(self, vector, k):
            calls["search"].append(k)
            # Noneligible rows occupy every global top candidate_k position.
            order = [0, 1, 2, 3, 4]
            return np.ones((1, k)), np.array([order[:k]])

    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(SentenceTransformer=Encoder, CrossEncoder=Reranker),
    )
    monkeypatch.setitem(sys.modules, "faiss", SimpleNamespace(read_index=lambda _: Dense()))
    chunks = []
    for i, (product, version) in enumerate(
        [
            ("other", "2025-06-18 specification snapshot"),
            ("mcp", "old"),
            ("other", "old"),
            ("mcp", "2025-06-18 specification snapshot"),
            ("mcp", "2025-06-18 specification snapshot"),
        ]
    ):
        chunks.append(
            {
                "chunk_id": str(i),
                "doc_id": str(i),
                "product": product,
                "version": version,
                "title": f"target{i - 3}",
                "text": ("evidence " * 300),
                "start": 0,
                "end": 2700,
                "archival_secret": "not in tool preview",
            }
        )
    source = tmp_path / "source.jsonl"
    write_jsonl(source, chunks)
    directory = tmp_path / "index"
    build_index(source, directory)
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["embedding_model"] = "fake"
    manifest_path.write_text(json.dumps(manifest))
    return directory, calls


@pytest.mark.parametrize("cls", [RetrieverV2, BoundedRetriever])
def test_hybrid_filters_before_cap_and_reranks_full_text(hybrid, cls):
    directory, calls = hybrid
    r = cls(directory, SETTINGS, count_tokens=len)
    candidates = r.candidates("unseenlexicalquery", "2025-06-18 specification snapshot", "mcp")
    assert [c["chunk_id"] for c in candidates] == ["4", "3"]
    assert calls["search"] == [5]
    assert all("Version: 2025-06-18 specification snapshot" in t for _, t in calls["predict"][0])
    assert all(len(t) > 550 for _, t in calls["predict"][0])
    assert all(c["product"] == "mcp" for c in candidates)
    if cls is BoundedRetriever:
        assert all(c["text_truncated"] and len(c["text"]) <= 550 for c in candidates)
        assert all("archival_secret" not in c for c in candidates)


def test_alias_json_and_budget_after_rerank(hybrid):
    directory, _ = hybrid
    r = BoundedRetriever(directory, SETTINGS, count_tokens=len)
    search, read = make_tools(r)
    response = json.loads(search("unseenlexicalquery", "2025-06-18", "mcp"))
    assert response["status"] == "ok"
    assert response["documents"][0]["chunk_id"] == "4"
    assert response["filter"]["resolved_version"] == "2025-06-18 specification snapshot"
    assert (
        sum(len(json.dumps(c, ensure_ascii=False)) for c in response["documents"]) <= SETTINGS["token_budget"]
    )
    assert len(response["documents"]) <= SETTINGS["top_k"]
    assert "documents" in json.loads(read("4"))
    r.settings = {**SETTINGS, "token_budget": 1}
    assert json.loads(search("unseenlexicalquery", "2025-06-18", "mcp"))["reason"] == "selection_budget"


def test_invalid_scope_never_encodes_or_reranks(hybrid):
    directory, calls = hybrid
    r = BoundedRetriever(directory, SETTINGS)
    assert r.search_response("query", "missing", "mcp")["reason"] == "unknown_version"
    assert r.search_response("query", product="missing")["reason"] == "unknown_product"
    assert not calls["encode"] and not calls["predict"]


def test_rrf_combines_sparse_and_dense(hybrid):
    directory, _ = hybrid
    r = RetrieverV2(directory, {**SETTINGS, "reranker_model": None})
    r.bm25 = SimpleNamespace(get_scores=lambda _: np.array([99.0, 99.0, 99.0, 1.0, 2.0]))
    ranked = r.candidates("query", "2025-06-18 specification snapshot", "mcp")
    assert [c["chunk_id"] for c in ranked] == ["3", "4"]
    assert all(c["score"] == pytest.approx(1 / 61 + 1 / 62) for c in ranked)


def test_four_tool_json_contract_with_hybrid(hybrid, tmp_path):
    from related_docs_tools_v4 import toolset

    directory, _ = hybrid
    r = BoundedRetriever(directory, SETTINGS, count_tokens=len)

    class NoNetwork:
        def search_web(self, *args):
            raise AssertionError("Network forbidden")

        def read_web(self, *args):
            raise AssertionError("Network forbidden")

    tools = toolset("mcp", r, NoNetwork(), len, tmp_path)
    assert [t.__name__ for t in tools] == ["search_docs", "read_document", "search_web", "read_web"]
    response = json.loads(tools[0]("query", "2025-06-18"))
    assert response["status"] == "ok"
    assert response["remaining_tool_calls"] == 5
    assert all(
        set(d)
        <= {
            "chunk_id",
            "doc_id",
            "title",
            "text",
            "url",
            "product",
            "version",
            "source_type",
            "text_truncated",
        }
        for d in response["documents"]
    )
    assert "documents" in json.loads(tools[1]("4"))
    assert (
        json.loads(tools[2]("query", "missing"))["error"] == "local_result_must_be_observed_in_previous_turn"
    )
    assert json.loads(tools[3]("https://mcp-docs.cn/unseen"))["error"] == "undiscovered_or_wrong_project_url"


def test_evaluation_refuses_blind_before_opening_files(tmp_path):
    from eval_hybrid_retrieval_offline import load_benchmark

    with pytest.raises(ValueError, match="Only eval-dev"):
        load_benchmark(tmp_path / "blind-test-v1")


def test_metric_denominators_and_selection():
    from eval_hybrid_retrieval_offline import metrics

    m = metrics(["a", "wrong", "b"], ["wrong"], ["a", "b"])
    assert m["recall_at_5"] == 1
    assert m["ndcg_at_10"] == pytest.approx(1.5 / (1 + 1 / np.log2(3)))
    assert m["selected_evidence_recall"] == 0
    assert m["empty_retrieval_rate"] == 0
    assert metrics([], [], ["a"])["empty_retrieval_rate"] == 1


def test_reuse_matching_index_and_reject_stale_artifacts(tmp_path):
    from eval_hybrid_retrieval_offline import load_index
    from freeze_phase2a_benchmarks import sha

    from techrag.io import digest

    faiss = pytest.importorskip("faiss")
    chunks = [{"chunk_id": "1"}, {"chunk_id": "2"}]
    write_jsonl(tmp_path / "chunks.jsonl", chunks)
    expected = {
        "schema_version": 1,
        "count": len(chunks),
        "corpus_sha256": digest(chunks),
        "embedding_model": "local-encoder",
        "source_sha256": sha(tmp_path / "chunks.jsonl"),
    }
    (tmp_path / "manifest.json").write_text(json.dumps(expected))
    path = tmp_path / "vectors.faiss"
    index = faiss.IndexFlatIP(2)
    index.add(np.eye(2, dtype="float32"))
    faiss.write_index(index, str(path))
    before = sha(path)
    loaded = load_index(tmp_path, expected, 2)
    assert loaded.search(np.array([[0, 1]], dtype="float32"), 1)[1].item() == 1
    for field in expected:
        with pytest.raises(ValueError, match="manifest mismatch"):
            load_index(tmp_path, {**expected, field: "changed"}, 2)
    with pytest.raises(ValueError, match="FAISS"):
        load_index(tmp_path, expected, 3)
    write_jsonl(tmp_path / "chunks.jsonl", chunks[::-1])
    with pytest.raises(ValueError, match="chunks mismatch"):
        load_index(tmp_path, expected, 2)
    assert sha(path) == before


def test_timed_search_synchronizes_only_when_requested():
    from eval_hybrid_retrieval_offline import timed_search

    events = []

    def search(question, product):
        events.append((question, product))
        return {"documents": [{"chunk_id": "b"}]}

    r = SimpleNamespace(search_response=search, last_candidates=[{"chunk_id": "a"}, {"chunk_id": "b"}])
    task = {"question": "query", "project": "mcp"}
    elapsed, ranked, selected = timed_search(r, task, lambda: events.append("sync"))
    assert elapsed >= 0 and ranked == ["a", "b"] and selected == ["b"]
    assert events == ["sync", ("query", "mcp"), "sync"]
    events.clear()
    timed_search(r, task)
    assert events == [("query", "mcp")]


def test_citations_and_all_observed_use_same_latency_samples():
    from eval_hybrid_retrieval_offline import aggregate, metrics

    rows = [
        {
            "metrics": metrics(["a"], ["a"], ["a"]),
            "observed_metrics": metrics(["a"], ["a"], ["a", "b"]),
            "latency_ms": [1, 2, 3],
        },
        {
            "metrics": metrics(["b"], [], ["b"]),
            "observed_metrics": metrics(["b"], [], ["b"]),
            "latency_ms": [4, 5, 6],
        },
    ]
    primary = aggregate(rows)
    observed = aggregate(rows, "observed_metrics")
    assert primary["selected_evidence_recall"] == 0.5
    assert observed["selected_evidence_recall"] == 0.25
    assert primary["latency_samples"] == observed["latency_samples"] == 6
    assert primary["mean_ms"] == observed["mean_ms"] == 3.5
    assert primary["p95_ms"] == observed["p95_ms"] == pytest.approx(5.75)


def test_locked_manifest_refused_before_opening_tasks(tmp_path):
    from eval_hybrid_retrieval_offline import DEV, load_benchmark

    development = tmp_path / DEV
    development.mkdir()
    (development / "manifest.json").write_text(json.dumps({"name": DEV, "locked_no_eval_until_phase3": True}))
    with pytest.raises(ValueError, match="locked"):
        load_benchmark(development)
