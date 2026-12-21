from copy import deepcopy
import hashlib
import json
from pathlib import Path
import pytest
from techrag.web_tools import WebTools


@pytest.fixture
def config(tmp_path):
    return {"allowed_domains": ["docs.example.com"], "max_results": 2,
            "timeout_seconds": 4, "max_requests": 20, "max_download_bytes": 20000,
            "max_text_chars": 2000, "artifact_dir": str(tmp_path / "snapshots")}


def response(body, kind="text/plain", status=200, headers=None):
    return {"status": status, "headers": {"content-type": kind, **(headers or {})}, "body": body}


def search_response(urls=None):
    urls = urls or ["https://docs.example.com/a"]
    return response(json.dumps({"web": {"results": [{"url": url, "title": "Official guide",
                    "description": "Navigation snippet."} for url in urls]}}).encode(), "application/json")


class FakeTransport:
    def __init__(self, reply):
        self.reply = reply
        self.calls = []
    def __call__(self, url, **kwargs):
        self.calls.append((url, deepcopy(kwargs)))
        return self.reply(url, kwargs) if callable(self.reply) else deepcopy(self.reply)


def make(config, reply, resolver=lambda host: ["8.8.8.8"]):
    transport = FakeTransport(reply)
    return WebTools(config, transport, resolver=resolver), transport


def authorized(config, reply, monkeypatch, urls=None, resolver=lambda host: ["8.8.8.8"], count_tokens=None):
    monkeypatch.setenv("BRAVE_SEARCH_API_KEY", "fixture-secret")
    def dispatch(url, kwargs):
        if url.startswith("https://api.search.brave.com/"):
            return search_response(urls)
        return reply(url, kwargs) if callable(reply) else deepcopy(reply)
    transport = FakeTransport(dispatch)
    web = WebTools(config, transport, resolver=resolver, count_tokens=count_tokens)
    result = web.search_web("official API")
    assert result["status"] == "ok"
    return web, transport


def test_missing_brave_key_is_structured_and_consumes_no_requests(config, monkeypatch):
    monkeypatch.delenv("BRAVE_SEARCH_API_KEY", raising=False)
    web, transport = make(config, response(b"unused"))
    result = web.search_web("API")
    assert result["error"] == "missing_api_key"
    assert result["required_env"] == "BRAVE_SEARCH_API_KEY"
    assert result["results"] == result["documents"] == []
    assert web.requests_made == 0 and not transport.calls


def test_no_provider_fallback(config):
    config["search_provider"] = "something_else"
    with pytest.raises(ValueError, match="Only Brave"):
        WebTools(config)


def test_search_then_read_keeps_snippets_out_of_citation_evidence(config, monkeypatch):
    raw = b"# Title\r\nA MUST be true.\r\n"
    web, transport = authorized(config, response(raw, "text/markdown"), monkeypatch)
    assert web.observed_document_ids() == web.manifest_records() == []
    assert "X-Subscription-Token" in transport.calls[0][1]["headers"]
    result = web.read_web("https://docs.example.com/a#heading")
    doc = result["documents"][0]
    assert doc["text"] == "# Title\nA MUST be true."
    assert doc["source_type"] == "web" and doc["retrieved_at"]
    assert doc["raw_sha256"] == hashlib.sha256(raw).hexdigest()
    assert doc["chunk_id"] in web.observed_document_ids()
    assert transport.calls[1][1]["headers"] == {}
    assert transport.calls[1][1]["addresses"] == ("8.8.8.8",)
    records = web.manifest_records()
    assert Path(records[0]["raw_snapshot"]).read_bytes() == raw
    assert Path(records[0]["text_snapshot"]).read_text() == doc["text"]
    records[0]["raw_sha256"] = "mutated"
    assert web.manifest_records()[0]["raw_sha256"] == doc["raw_sha256"]
    assert "fixture-secret" not in json.dumps(result) + json.dumps(web.manifest_records())


@pytest.mark.parametrize("url", ["http://docs.example.com/a", "https://docs.example.com:444/a",
    "https://user:secret@docs.example.com/a", "file:///etc/passwd", "https://docs.example.com.evil.test/a",
    "https://evil.test/a", "https://127.0.0.1/a", "https://docs.example.com./a", "https://docs.example.com/\nHeader"])
def test_disallowed_url_never_reaches_transport(config, url):
    web, transport = make(config, response(b"unused"))
    assert web.read_web(url)["status"] == "error"
    assert web.requests_made == 0 and not transport.calls


def test_unsearched_official_url_is_rejected(config):
    web, transport = make(config, response(b"unused"))
    assert "not returned by search_web" in web.read_web("https://docs.example.com/a")["error"]
    assert not transport.calls


@pytest.mark.parametrize("address", ["127.0.0.1", "10.0.0.1", "169.254.169.254", "::1", "fc00::1", "224.0.0.1"])
def test_search_filters_private_addresses_even_under_allowed_domain(config, monkeypatch, address):
    monkeypatch.setenv("BRAVE_SEARCH_API_KEY", "fixture-secret")
    web, transport = make(config, search_response(), resolver=lambda host: ["8.8.8.8"] if host == "api.search.brave.com" else [address])
    result = web.search_web("API")
    assert result["status"] == "empty" and result["documents"] == []
    assert len(transport.calls) == 1


def test_read_rechecks_dns_after_search(config, monkeypatch):
    addresses = ["8.8.8.8"]
    web, transport = authorized(config, response(b"unused"), monkeypatch, resolver=lambda host: addresses)
    addresses[:] = ["10.0.0.1"]
    assert web.read_web("https://docs.example.com/a")["error"] == "Non-public source address"
    assert len(transport.calls) == 1


def test_search_navigation_schema_and_allowlist(config, monkeypatch):
    monkeypatch.setenv("BRAVE_SEARCH_API_KEY", "fixture-secret")
    web, transport = make(config, search_response(["https://evil.test/a", "https://docs.example.com/a", "https://docs.example.com/b", "https://docs.example.com/c"]))
    result = web.search_web("API")
    assert result["status"] == "ok" and len(result["results"]) == 2
    assert result["documents"] == [] and result["filtered_results"] == 1
    assert all(r["evidence_eligible"] is False and "chunk_id" not in r for r in result["results"])
    assert transport.calls[0][0].startswith("https://api.search.brave.com/res/v1/web/search?")


def test_html_extraction_preserves_code_table_and_negation(config, monkeypatch):
    html = b'''<html><head><title>API guide</title></head><body><nav>noise</nav><main>
    <p>Must <b>not</b> change.</p><pre>if enabled:\n    run()</pre>
    <table><tr><th>name</th><th>default</th></tr><tr><td>x</td><td>0</td></tr></table>
    <script>bad()</script></main><footer>foot noise</footer></body></html>'''
    web, _ = authorized(config, response(html, "text/html"), monkeypatch)
    doc = web.read_web("https://docs.example.com/a")["documents"][0]
    assert doc["title"] == "API guide" and "Must not change." in doc["text"]
    assert "if enabled:\n    run()" in doc["text"] and "name\tdefault" in doc["text"]
    assert all(x not in doc["text"] for x in ("noise", "bad()"))


def test_read_redirects_revalidate_domain_and_are_counted(config, monkeypatch):
    def reply(url, kwargs):
        return response(b"ok") if url.endswith("/next") else response(b"", status=302, headers={"location": "/next"})
    web, transport = authorized(config, reply, monkeypatch)
    result = web.read_web("https://docs.example.com/a")
    assert result["documents"][0]["url"] == "https://docs.example.com/next"
    assert web.requests_made == 3 and len(transport.calls) == 3
    web, transport = authorized(config, response(b"", status=302, headers={"location": "https://evil.test/x"}), monkeypatch)
    assert web.read_web("https://docs.example.com/a")["status"] == "error"
    assert len(transport.calls) == 2


def test_authenticated_redirect_cannot_forward_brave_secret(config, monkeypatch):
    monkeypatch.setenv("BRAVE_SEARCH_API_KEY", "fixture-secret")
    web, transport = make(config, response(b"", status=302, headers={"location": "https://other.api.search.brave.com/x"}))
    result = web.search_web("API")
    assert result["status"] == "error" and "another host" in result["error"]
    assert len(transport.calls) == 1
    assert "fixture-secret" not in json.dumps(result)


def test_request_budget_counts_redirect_and_failure_without_retry(config, monkeypatch):
    config["max_requests"] = 2
    web, transport = authorized(config, response(b"", status=302, headers={"location": "/next"}), monkeypatch)
    result = web.read_web("https://docs.example.com/a")
    assert result["error"] == "Request budget exhausted" and web.requests_made == 2
    assert len(transport.calls) == 2
    assert web.read_web("https://docs.example.com/a")["error"] == "Request budget exhausted"
    assert len(transport.calls) == 2


def test_transport_exception_never_leaks_secret_or_retries(config, monkeypatch):
    monkeypatch.setenv("BRAVE_SEARCH_API_KEY", "fixture-secret")
    def fail(url, kwargs):
        raise RuntimeError("X-Subscription-Token: fixture-secret")
    web, transport = make(config, fail)
    result = web.search_web("API")
    assert result["error"] == "Network transport failed"
    assert "fixture-secret" not in json.dumps(result)
    assert len(transport.calls) == web.requests_made == 1


@pytest.mark.parametrize("reply,error", [
    (response(b"x" * 20001), "Source exceeds max_download_bytes"),
    (response(b"binary", "application/pdf"), "Only HTML and plain-text documents are supported"),
    (response(b"x", headers={"content-encoding": "gzip"}), "Compressed responses are not accepted"),
    (response(b"not found", status=404), "Source HTTP status 404"),
    (response(b""), "No readable document text"),
])
def test_read_error_does_not_create_citable_evidence(config, monkeypatch, reply, error):
    web, transport = authorized(config, reply, monkeypatch)
    result = web.read_web("https://docs.example.com/a")
    assert result["error"] == error and result["documents"] == []
    assert web.observed_document_ids() == web.manifest_records() == []
    assert len(transport.calls) == 2


def test_text_budget_is_body_only_and_explicitly_truncated(config, monkeypatch):
    config.update(max_text_chars=20, max_text_tokens=7)
    web, _ = authorized(config, response(b"abcdefghijklmnopqrstuvwxyz"), monkeypatch, count_tokens=len)
    doc = web.read_web("https://docs.example.com/a")["documents"][0]
    assert 0 < len(doc["text"]) <= 7 and doc["text_truncated"] and doc["full_text_chars"] == 26
    assert doc["text_tokens"] <= 7 and "metadata excluded" in doc["text_budget_scope"]
    with pytest.raises(ValueError, match="count_tokens"):
        WebTools(config)


def test_json_tool_callables_and_standard_docstrings(config, monkeypatch):
    web, _ = authorized(config, response(b"evidence"), monkeypatch)
    search, read = web.make_tools()
    assert search.__name__ == "search_web" and read.__name__ == "read_web"
    assert "Args:" in search.__doc__ and "Args:" in read.__doc__
    assert json.loads(read("https://docs.example.com/a"))["status"] == "ok"
    assert json.loads(search(""))["status"] == "error"


def test_same_host_brave_redirect_preserves_only_request_credentials(config, monkeypatch):
    monkeypatch.setenv("BRAVE_SEARCH_API_KEY", "fixture-secret")
    def reply(url, kwargs):
        if url.endswith("/redirected"):
            return search_response()
        return response(b"", status=302, headers={"location": "/redirected", "x-response-only": "never-forward"})
    web, transport = make(config, reply)
    result = web.search_web("API")
    assert result["status"] == "ok" and web.requests_made == 2
    assert transport.calls[1][1]["headers"] == {"X-Subscription-Token": "fixture-secret", "Accept": "application/json"}
    assert "x-response-only" not in transport.calls[1][1]["headers"]
