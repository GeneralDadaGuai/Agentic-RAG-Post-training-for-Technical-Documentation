import json
from pathlib import Path

import pytest

from techrag.io import write_jsonl
from techrag.retrieval import Retriever, build_index
from techrag.retrieval_v2 import RetrieverV2, make_tools


SETTINGS = {"mode": "sparse", "candidate_k": 10, "top_k": 3, "rrf_k": 60,
            "selector": "coverage", "token_budget": 4000,
            "redundancy_weight": 0.25, "coverage_weight": 0.35}


def create(tmp_path, pairs, settings=None):
    chunks = [{"chunk_id": f"{i}:000", "doc_id": f"doc-{i}", "title": f"Package {i}",
               "product": product, "version": version, "text": f"marker{i} exact evidence {i}", "start": 0}
              for i, (product, version) in enumerate(pairs)]
    source = tmp_path / "chunks.jsonl"
    write_jsonl(source, chunks)
    directory = tmp_path / "index"
    build_index(source, directory)
    return RetrieverV2(directory, settings or SETTINGS), chunks


def test_unique_release_and_exact_label_preserve_original_documents(tmp_path):
    retriever, _ = create(tmp_path, [("alpha", "alpha-2.50.0"), ("beta", "v1.2.0"), ("gamma", "5.1.2")])
    original = Retriever(retriever.directory, SETTINGS)
    for query, bare, canonical in [("marker0", "2.50.0", "alpha-2.50.0"),
                                    ("marker1", "1.2.0", "v1.2.0"),
                                    ("marker2", "5.1.2", "5.1.2")]:
        expected = original.search(query, canonical)
        assert expected
        assert retriever.search(query, bare) == expected
        assert retriever.search(query, canonical) == expected
        assert retriever.search(query) == original.search(query)


def test_bare_canonical_cannot_override_another_products_alias(tmp_path):
    retriever, _ = create(tmp_path, [("alpha", "1.2.0"), ("beta", "beta-1.2.0"), ("gamma", "v9.0.0")])
    result = retriever.search_response("marker0", "1.2.0")
    assert result["documents"] == []
    assert result["reason"] == "ambiguous_version"
    assert result["options"] == [{"product": "alpha", "version": "1.2.0"}, {"product": "beta", "version": "beta-1.2.0"}]
    assert retriever.search("marker0", "1.2.0", "alpha")[0]["product"] == "alpha"
    assert retriever.search("marker1", "1.2.0", "beta")[0]["product"] == "beta"
    assert retriever.search("marker1", "beta-1.2.0")[0]["product"] == "beta"


def test_product_filter_applies_before_candidate_cap(tmp_path):
    settings = {**SETTINGS, "candidate_k": 1}
    retriever, _ = create(tmp_path, [("alpha", "1.2.0"), ("beta", "1.2.0"), ("gamma", "3.0.0")], settings)
    assert retriever.search_response("marker0", "1.2.0")["reason"] == "ambiguous_version"
    assert retriever.search("marker1", "1.2.0", "beta")[0]["product"] == "beta"
    assert retriever.search("marker0", "1.2.0", "beta") == []
    assert retriever.search("marker0", product="alpha")[0]["product"] == "alpha"


def test_prefix_comes_from_product_metadata_only(tmp_path):
    retriever, _ = create(tmp_path, [("alpha", "foreign-2.50.0"), ("beta", "beta-3.0.0"), ("mcp", "2025-06-18 specification snapshot")])
    assert retriever.search_response("marker0", "2.50.0")["reason"] == "unknown_version"
    assert retriever.search("marker0", "foreign-2.50.0")[0]["version"] == "foreign-2.50.0"
    assert retriever.search("marker1", "3.0.0")[0]["version"] == "beta-3.0.0"
    assert retriever.search_response("marker2", "2025-06-18")["reason"] == "unknown_version"
    assert retriever.search("marker2", "2025-06-18 specification snapshot")


def test_unknown_filter_does_not_fallback_or_guess_from_query(tmp_path):
    retriever, _ = create(tmp_path, [("alpha", "alpha-1.2.0"), ("beta", "beta-1.2.0"), ("gamma", "9.0.0")])
    assert retriever.search_response("alpha marker0", "1.2.0")["reason"] == "ambiguous_version"
    result = retriever.search_response("marker0", "1.2.1", "alpha")
    assert result["documents"] == [] and result["reason"] == "unknown_version"
    assert result["options"] == [{"product": "alpha", "version": "alpha-1.2.0"}]
    assert retriever.search_response("marker0", "alpha-1.2.0", "beta")["reason"] == "unknown_version"
    assert retriever.search_response("marker0", product="alph")["reason"] == "unknown_product"


def test_empty_feedback_and_selection_budget(tmp_path):
    retriever, _ = create(tmp_path, [("alpha", "alpha-1.2.0"), ("beta", "v2.0.0"), ("gamma", "3.0.0")])
    assert retriever.search_response("", "1.2.0")["reason"] == "empty_query"
    assert retriever.search_response("unseenuniqueterm", "1.2.0")["reason"] == "no_matching_terms"
    retriever.settings = {**SETTINGS, "token_budget": 1}
    result = retriever.search_response("marker0", "1.2.0")
    assert result["reason"] == "selection_budget" and not result["documents"]
    assert result["filter"]["resolved_version"] == "alpha-1.2.0"
    assert "error" not in result


def test_custom_token_counter_and_read_body_unchanged(tmp_path):
    retriever, _ = create(tmp_path, [("alpha", "alpha-1.2.0"), ("beta", "v2.0.0"), ("gamma", "3.0.0")])
    custom = lambda _: 7
    settings = {**SETTINGS, "token_budget": 7}
    original = Retriever(retriever.directory, settings, count_tokens=custom)
    fixed = RetrieverV2(retriever.directory, settings, count_tokens=custom)
    assert fixed.search("marker0", "1.2.0") == original.search("marker0", "alpha-1.2.0")
    search, read = make_tools(fixed)
    result = json.loads(search("marker0", "1.2.0"))
    assert len(result["documents"]) == 1
    assert json.loads(read("0:000")) == original.read("0:000")
    assert json.loads(read("invented")) == original.read("invented")


def test_diagnostics_and_argument_lengths_are_bounded(tmp_path):
    retriever, _ = create(tmp_path, [(f"package-{i}", f"package-{i}-1.2.0") for i in range(30)])
    search, read = make_tools(retriever)
    result = json.loads(search("marker0", "1.2.0"))
    assert result["option_count"] == 30 and len(result["options"]) == 8
    assert result["options_truncated"] and len(json.dumps(result)) < 2000
    for arguments in [("x" * 2001,), ("marker0", "v" * 101), ("marker0", "", "p" * 101), (None,)]:
        result = json.loads(search(*arguments))
        assert "error" in result and not result.get("documents")
        assert len(json.dumps(result)) < 1000
    assert json.loads(read("x" * 301)) == retriever.read("x" * 301)


def test_frozen_c6_failed_query_equivalent_to_correct_canonical_filter():
    root = Path(__file__).resolve().parents[1]
    directory = root / "data/llm-expansion-v6/index/train-dev"
    diagnostic = root / "outputs/data-expansion-v6/behavior-eval-v1/diagnostics/version-filter.json"
    config_path = root / "outputs/data-expansion-v6/behavior-eval-v1/config.json"
    if not (directory.is_dir() and diagnostic.exists() and config_path.exists()):
        pytest.skip("local frozen C6 evaluation assets unavailable")
    settings = json.loads(config_path.read_text())["retrieval"]
    old = Retriever(directory, settings)
    fixed = RetrieverV2(directory, settings)
    data = json.loads(diagnostic.read_text())
    details = data["evidence"]["rollout_snapshot"]["v6-greedy"]["details"]
    queries = [call["arguments"]["query"] for record in details for call in record["executed_tools"]
               if call["function"] == "search_docs" and call["arguments"].get("version") == "2.50.0"]
    assert queries, "diagnostic must contain the observed failed version-filter query"
    query = queries[0]
    assert old.search(query, "2.50.0") == []
    expected = old.search(query, "ray-2.50.0")
    assert expected
    assert fixed.search(query, "2.50.0") == expected
    assert fixed.search(query, "2.50.0", "ray") == expected
    assert all(doc["product"] == "ray" and doc["version"] == "ray-2.50.0" for doc in expected)
