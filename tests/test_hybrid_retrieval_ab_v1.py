"""Synthetic inputs only. No live network, checkpoints, GPU, or benchmark reads."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_hybrid_retrieval_ab_v1 as ab

from techrag.io import write_jsonl
from techrag.retrieval import build_index


def test_refuse_before_io(tmp_path, monkeypatch):
    monkeypatch.setattr(ab, "read", lambda *_: pytest.fail("read before guard"))
    with pytest.raises(ValueError, match="Only"):
        ab.benchmark(tmp_path / "blind-test-v1")
    fake = tmp_path / ab.DEV.name
    fake.symlink_to(tmp_path / "blind-test-v1")
    monkeypatch.setattr(ab, "DEV", fake)
    with pytest.raises(ValueError, match="Only"):
        ab.benchmark(fake)


def test_configs():
    a, c = ab.config("A"), ab.config("C")
    sparse, hybrid = a.pop("retrieval"), c.pop("retrieval")
    assert a == c
    assert (a["max_new_tokens"], a["max_context_tokens"], a["max_tool_calls"], a["automatic_retries"]) == (
        4096,
        16384,
        8,
        0,
    )
    assert a["adapter_sha256"] == ab.WEIGHTS and a["device"] == "cuda:0"
    assert (a["protocol_version"], a["local_tool_catalog"], a["decoding"]) == (
        "v2",
        "indexed_products_v1",
        "greedy",
    )
    assert sparse["mode"] == "sparse" and hybrid["mode"] == "hybrid"
    assert hybrid["reranker_device"] == "cuda:1" and hybrid["device"] == "cpu"
    for k, v in {
        "top_k": 2,
        "candidate_k": 24,
        "rrf_k": 60,
        "selector": "coverage",
        "token_budget": 1200,
        "coverage_weight": 0.35,
        "redundancy_weight": 0.25,
    }.items():
        assert sparse[k] == hybrid[k] == v
    with pytest.raises(ValueError):
        ab.config("B")


def test_devices(monkeypatch):
    class Model:
        def __init__(self, path, device, local_files_only):
            assert local_files_only
            self.device = device

        def float(self):
            self.dtype = "torch.float32"
            return self

        def parameters(self):
            yield self

    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=Model, CrossEncoder=Model)
    )
    e, r = ab.load_models(ab.config("C")["retrieval"])
    assert (e.device, r.device, r.dtype) == ("cpu", "cuda:1", "torch.float32")


def test_project_and_tool_contract(tmp_path, monkeypatch):
    from related_docs_tools_v4 import toolset
    from transformers.utils import get_json_schema

    monkeypatch.setattr(ab, "DEV", tmp_path)
    indexes = {}
    for project in ab.PROJECTS:
        source = tmp_path / "source.jsonl"
        write_jsonl(
            source,
            [
                {
                    "chunk_id": project,
                    "doc_id": "doc",
                    "product": project,
                    "version": "1.0",
                    "title": "sample",
                    "text": "sample evidence",
                    "url": "https://example.org",
                    "source_type": "local",
                }
            ],
        )
        # A single document gives BM25 a negative IDF for every query term.
        row = ab.rows(source)[0]
        write_jsonl(
            source,
            [row, *[{**row, "title": "other", "text": word, "chunk_id": word} for word in ("aux1", "aux2")]],
        )
        build_index(source, tmp_path / "indexes" / project)
        indexes[project] = SimpleNamespace(search=lambda *_: (None, [[0]]))
    encoder = SimpleNamespace(encode=lambda *_a, **_k: [[1]])
    ranker = SimpleNamespace(predict=lambda pairs: [1.0] * len(pairs))
    monkeypatch.setattr(ab, "load_models", lambda *_: (encoder, ranker))
    schemas = {}
    for arm in ab.ARMS:
        cfg = ab.config(arm)
        pool = ab.retrievers(cfg["retrieval"], indexes, len)
        for project, r in pool.items():
            assert (r.dense is indexes[project]) == (arm == "C")
            tools = ab.project_tools(project, pool, None, len, tmp_path, cfg["local_tool_catalog"])
            schema = [get_json_schema(t) for t in tools]
            assert schemas.setdefault(project, schema) == schema
            assert "Complete indexed product/version catalog" in schema[0]["function"]["description"]
            original = toolset(project, r, None, len, tmp_path)
            assert tuple(t.__name__ for t in tools) == ab.TOOLS
            for i, arg in [(0, "sample"), (1, project)]:
                data = json.loads(tools[i](arg))
                assert data == json.loads(original[i](arg))
                assert data["documents"][0]["chunk_id"] == project
                assert "score" not in data["documents"][0]
            assert json.loads(tools[0]("sample", "nonexistent"))["status"] == "empty"


@pytest.mark.parametrize("failed", [True, False])
def test_seed_cache_and_replay(tmp_path, failed):
    source, target = tmp_path / "src", tmp_path / "dst"
    source.mkdir()

    def fetch(url, **kw):
        if failed:
            raise TimeoutError("sensitive information")
        return {"status": 200, "headers": {}, "body": b"body"}

    (source / "seed.json").write_text("{}")
    initial = ab.prepare_cache(source, target)
    for cached in (False, True):
        t = ab.RecordedTransport(target, fetch if not cached else lambda *_a, **_k: pytest.fail("cache miss"))
        if failed:
            with pytest.raises(OSError, match="Transport failure"):
                t("https://example.org", method="POST", body="query")
        else:
            assert t("https://example.org", method="POST", body="query")["body"] == b"body"
        assert t.events[0]["cached"] == cached
        assert "sensitive" not in str(t.events)
    assert initial == ab.cache_hashes(source)
    (target / "seed.json").write_text("changed")
    with pytest.raises(ValueError, match="SHA256"):
        ab.prepare_cache(source, target)


def test_summary_counts_and_repeat_scope():
    call = {"function": {"name": "search_docs", "arguments": {"query": "x"}}}
    result = {
        "executed_tool_calls": {"search_docs": 2, "search_web": 1},
        "messages": [
            {"role": "assistant", "tool_calls": [call, call]},
            {"role": "tool", "name": "search_docs", "content": '{"status":"empty"}'},
            {"role": "tool", "name": "search_web", "content": '{"status":"empty"}'},
        ],
        "transport": [{"cached": True, "seconds": 0.01}],
        "latency_seconds": 2,
        "stop_reason": "final",
        "mechanical_validation": {"valid": False},
        "usage": {"input_tokens": 5, "output_tokens": 4},
        "generation_metadata": [],
        "search_seconds": [0.2],
        "gpu": {f"cuda:{i}": {"allocated_bytes": 10, "reserved_bytes": 20} for i in range(2)},
    }
    s = ab.summarize([result, result])
    assert (s["tool_calls"], s["identical_call_repeats"], s["empty_total"], s["empty_local_rate"]) == (
        6,
        2,
        4,
        0.5,
    )
    assert (s["normal_final"], s["mechanical_valid"], s["http_requests"], s["live_http_requests"]) == (
        2,
        0,
        2,
        0,
    )
