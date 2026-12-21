"""Offline provider contract and evidence-provenance regression checks."""
import hashlib
import json
from pathlib import Path

import pytest

from techrag.web_tools import WebTools, required_env_vars

AUTHORIZATION = " ".join(("Bearer", "fixture-secret"))


@pytest.fixture
def config(tmp_path):
    return {"search_provider": "deepseek", "read_provider": "deepseek",
            "allowed_domains": ["docs.example.com"], "max_results": 2,
            "timeout_seconds": 4, "max_requests": 4, "max_download_bytes": 20000,
            "max_text_chars": 2000, "artifact_dir": str(tmp_path / "snapshots")}


def response(payload, status=200, headers=None):
    return {"status": status, "headers": {"content-type": "application/json", **(headers or {})},
            "body": json.dumps(payload, ensure_ascii=False).encode("utf-8")}


def search_response(url="https://docs.example.com/a"):
    return response({"results": [{"url": url, "title": "Official guide", "snippet": "Navigation only.",
                                  "summary": "Summary only.", "content": "Unrequested provider text."}]})


class FakeTransport:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def __call__(self, url, **kwargs):
        self.calls.append((url, kwargs))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def make(config, replies, monkeypatch, *, resolver=lambda host: ["8.8.8.8"], count_tokens=None):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fixture-secret")
    transport = FakeTransport(replies)
    return WebTools(config, transport, resolver=resolver, count_tokens=count_tokens), transport


@pytest.mark.parametrize("configuration,expected", [
    ({}, ["BRAVE_SEARCH_API_KEY"]),
    ({"search_provider": "deepseek"}, ["DEEPSEEK_API_KEY"]),
    ({"search_provider": "deepseek", "read_provider": "deepseek"}, ["DEEPSEEK_API_KEY"]),
    ({"search_provider": "brave", "read_provider": "deepseek"}, ["BRAVE_SEARCH_API_KEY", "DEEPSEEK_API_KEY"]),
])
def test_required_credentials_are_provider_specific_and_deduplicated(configuration, expected):
    assert required_env_vars(configuration) == expected


@pytest.mark.parametrize("field", ["search_provider", "read_provider"])
def test_provider_typo_never_falls_back(config, field):
    config[field] = "unknown"
    with pytest.raises(ValueError, match="no provider fallback"):
        WebTools(config)


def test_search_posts_exact_query_with_no_content_and_never_exposes_snippet_as_evidence(config, monkeypatch):
    web, transport = make(config, [search_response()], monkeypatch)
    result = web.search_web("Qwen 文档 site:docs.example.com")
    assert result["status"] == "ok" and result["search_provider"] == "deepseek"
    assert result["documents"] == [] and web.observed_document_ids() == []
    assert result["results"][0] == {"title": "Official guide", "url": "https://docs.example.com/a",
                                    "snippet": "Navigation only.", "evidence_eligible": False}
    url, kwargs = transport.calls[0]
    assert url == "https://api.deepseek.com/v1/tools/search" and kwargs["method"] == "POST"
    assert kwargs["headers"]["Authorization"] == AUTHORIZATION
    assert json.loads(kwargs["body"]) == {"query": "Qwen 文档 site:docs.example.com", "count": 2, "need_content": False}
    assert "fixture-secret" not in json.dumps(result)


def test_search_summary_fallback_still_navigation(config, monkeypatch):
    payload = {"results": [{"title": "Guide", "url": "https://docs.example.com/a", "summary": "Long summary"}]}
    web, _ = make(config, [response(payload)], monkeypatch)
    result = web.search_web("guide")
    assert result["results"][0]["snippet"] == "Long summary"
    assert result["documents"] == []


@pytest.mark.parametrize("query", ["", "  \t", "字" * 129, "😀" * 129])
def test_invalid_query_makes_no_request_and_never_truncates(config, monkeypatch, query):
    config["max_query_chars"] = 2000
    web, transport = make(config, [], monkeypatch)
    assert web.search_web(query)["status"] == "error"
    assert web.request_count == 0 and transport.calls == []


def test_query_limit_counts_unicode_characters_not_encoded_bytes(config, monkeypatch):
    web, transport = make(config, [search_response()], monkeypatch)
    query = "字" * 128
    assert web.search_web(query)["status"] == "ok"
    assert json.loads(transport.calls[0][1]["body"])["query"] == query
    search, _ = web.make_tools()
    assert "128 Unicode characters" in search.__doc__ and "docs.example.com" in search.__doc__


def test_missing_deepseek_key_does_not_fallback_to_brave(config, monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setenv("BRAVE_SEARCH_API_KEY", "unrelated-secret")
    transport = FakeTransport([])
    web = WebTools(config, transport, resolver=lambda host: ["8.8.8.8"])
    result = web.search_web("API")
    assert result["error"] == "missing_api_key" and result["required_env"] == "DEEPSEEK_API_KEY"
    assert web.request_count == 0 and transport.calls == []


def test_whitespace_credentials_never_reach_transport(config, monkeypatch):
    web, transport = make(config, [search_response()], monkeypatch)
    monkeypatch.setenv("DEEPSEEK_API_KEY", " \t ")
    assert web.search_web("guide")["error"] == "missing_api_key"
    assert web.request_count == 0
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fixture-secret")
    assert web.search_web("guide")["status"] == "ok"
    monkeypatch.setenv("DEEPSEEK_API_KEY", "\n ")
    assert web.read_web("https://docs.example.com/a")["error"] == "missing_api_key"
    assert len(transport.calls) == web.request_count == 1


def test_fetch_records_markdown_and_api_json_without_claiming_final_source_url(config, monkeypatch):
    fetched = response({"title": "Guide", "content": "# Guide\n\nMust not change.\n\n```py\nif x:\n    run()\n```"})
    web, transport = make(config, [search_response(), fetched], monkeypatch)
    assert web.search_web("guide")["status"] == "ok"
    result = web.read_web("https://docs.example.com/a#section")
    doc = result["documents"][0]
    assert doc["url"] == doc["requested_url"] == "https://docs.example.com/a"
    assert doc["final_url"] is None and doc["url_role"] == "requested_source_url"
    assert not doc["source_final_url_verified"] and not doc["source_redirects_verified"]
    assert doc["read_provider"] == "deepseek" and doc["content_type"] == "text/markdown"
    assert doc["raw_payload_kind"] == "provider_json" and doc["raw_content_type"] == "application/json"
    assert "Must not change." in doc["text"] and "    run()" in doc["text"]
    assert doc["raw_sha256"] == hashlib.sha256(fetched["body"]).hexdigest()
    url, kwargs = transport.calls[1]
    assert url == "https://api.deepseek.com/v1/tools/fetch" and kwargs["method"] == "POST"
    assert json.loads(kwargs["body"]) == {"url": "https://docs.example.com/a"}
    record = web.manifest_records()[0]
    assert record["provider_endpoint"] == url and record["final_url"] is None and record["redirects"] is None
    assert Path(record["raw_snapshot"]).read_bytes() == fetched["body"]
    assert Path(record["text_snapshot"]).read_text() == doc["text"]
    assert result["redirects"] is None and web.request_count == 2


@pytest.mark.parametrize("status,code", [(401, "invalid_api_key"), (402, "insufficient_balance"), (429, "rate_limited")])
@pytest.mark.parametrize("operation", ["search", "fetch"])
def test_provider_http_errors_are_safe_structured_and_never_retried(config, monkeypatch, status, code, operation):
    replies = [search_response()] if operation == "fetch" else []
    replies.append(response({"error": {"message": f"Authorization {AUTHORIZATION}"}}, status=status))
    web, transport = make(config, replies, monkeypatch)
    if operation == "fetch":
        web.search_web("guide")
        result = web.read_web("https://docs.example.com/a")
    else:
        result = web.search_web("guide")
    assert result["http_status"] == status and result["error_code"] == code
    assert result["documents"] == [] and web.observed_document_ids() == []
    assert len(transport.calls) == (2 if operation == "fetch" else 1)
    assert "fixture-secret" not in json.dumps(result) + json.dumps(web.manifest_records())


@pytest.mark.parametrize("location", ["/new", "https://api.deepseek.com/new", "https://evil.test/new"])
def test_post_redirect_is_refused_even_with_same_host(config, monkeypatch, location):
    web, transport = make(config, [response({}, status=307, headers={"location": location})], monkeypatch)
    result = web.search_web("guide")
    assert result["error_code"] == "redirect_refused" and result["http_status"] == 307
    assert len(transport.calls) == web.request_count == 1


def test_fetch_requires_search_and_key_and_respects_budget(config, monkeypatch):
    config["max_requests"] = 1
    web, transport = make(config, [search_response()], monkeypatch)
    assert "not returned" in web.read_web("https://docs.example.com/a")["error"]
    web.search_web("guide")
    monkeypatch.delenv("DEEPSEEK_API_KEY")
    assert web.read_web("https://docs.example.com/a")["error"] == "missing_api_key"
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fixture-secret")
    assert web.read_web("https://docs.example.com/a")["error"] == "Request budget exhausted"
    assert len(transport.calls) == web.request_count == 1


def test_fetch_rechecks_source_dns_but_does_not_claim_to_control_provider_redirects(config, monkeypatch):
    source = ["8.8.8.8"]
    web, transport = make(config, [search_response()], monkeypatch,
                          resolver=lambda host: ["8.8.8.8"] if host == "api.deepseek.com" else source)
    web.search_web("guide")
    source[:] = ["127.0.0.1"]
    assert web.read_web("https://docs.example.com/a")["error"] == "Non-public source address"
    assert len(transport.calls) == 1


def test_fetch_truncation_and_token_budget_are_explicit(config, monkeypatch):
    config.update(max_text_chars=20, max_text_tokens=7)
    web, _ = make(config, [search_response(), response({"title": "", "content": "abcdefghijklmnopqrstuvwxyz"})],
                  monkeypatch, count_tokens=len)
    web.search_web("guide")
    doc = web.read_web("https://docs.example.com/a")["documents"][0]
    assert 0 < len(doc["text"]) <= 7 and doc["text_truncated"] and doc["full_text_chars"] == 26


@pytest.mark.parametrize("payload", [{"title": "x"}, {"title": "x", "content": None}, {"content": ""}, ["bad"]])
def test_fetch_malformed_or_empty_content_never_becomes_evidence(config, monkeypatch, payload):
    web, _ = make(config, [search_response(), response(payload)], monkeypatch)
    web.search_web("guide")
    result = web.read_web("https://docs.example.com/a")
    assert result["status"] == "error" and result["documents"] == []
    assert web.observed_document_ids() == web.manifest_records() == []


def test_deepseek_search_can_explicitly_keep_direct_reading(config, monkeypatch):
    config["read_provider"] = "direct"
    direct = {"status": 200, "headers": {"content-type": "text/plain"}, "body": b"Direct evidence"}
    web, transport = make(config, [search_response(), direct], monkeypatch)
    web.search_web("guide")
    result = web.read_web("https://docs.example.com/a")
    assert result["documents"][0]["read_provider"] == "direct"
    assert result["documents"][0]["source_final_url_verified"]
    assert transport.calls[1][0] == "https://docs.example.com/a"
    assert transport.calls[1][1]["headers"] == {} and "method" not in transport.calls[1][1]


def test_transport_exception_cannot_leak_bearer_token(config, monkeypatch):
    web, transport = make(config, [RuntimeError(f"Authorization: {AUTHORIZATION}")], monkeypatch)
    result = web.search_web("guide")
    assert result["error"] == "Network transport failed" and "fixture-secret" not in json.dumps(result)
    assert len(transport.calls) == 1
