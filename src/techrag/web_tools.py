"""Opt-in bounded public-web tools. Importing this module performs no I/O.

Only read_web returns citation-bearing documents. Search snippets are navigation
hints and cannot become final-answer evidence. Dependencies are Python stdlib.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from html.parser import HTMLParser
import http.client
import ipaddress
import json
from pathlib import Path
import re
import socket
import ssl
from urllib.parse import urlencode, urljoin, urlsplit, urlunsplit
import os


class WebToolError(ValueError):
    def __init__(self, message, *, error_code=None, http_status=None):
        super().__init__(message)
        self.error_code = error_code
        self.http_status = http_status


def required_env_vars(config):
    """Return credentials for the explicitly selected providers, without I/O."""
    search = config.get("search_provider", "brave")
    read = config.get("read_provider", "direct")
    if search not in {"brave", "deepseek"}:
        raise ValueError("Only Brave or DeepSeek Search is supported; no provider fallback")
    if read not in {"direct", "deepseek"}:
        raise ValueError("Only direct or DeepSeek reading is supported; no provider fallback")
    names = ["BRAVE_SEARCH_API_KEY" if search == "brave" else "DEEPSEEK_API_KEY"]
    if read == "deepseek":
        names.append("DEEPSEEK_API_KEY")
    return list(dict.fromkeys(names))


def _now():
    return datetime.now(timezone.utc).isoformat()


def _canonical(url):
    if not isinstance(url, str) or not url or any(ord(c) < 32 for c in url):
        raise WebToolError("URL must be a nonempty string without control characters")
    try:
        parsed = urlsplit(url)
        host = (parsed.hostname or "").lower()
        port = parsed.port
    except ValueError as exc:
        raise WebToolError("Malformed URL") from exc
    if parsed.scheme != "https" or not host or parsed.username or parsed.password or port not in (None, 443):
        raise WebToolError("Only HTTPS URLs without credentials on port 443 are supported")
    try:
        host = host.encode("idna").decode("ascii")
    except UnicodeError as exc:
        raise WebToolError("Invalid hostname") from exc
    if host.endswith(".") or "\\" in host or "%" in host:
        raise WebToolError("Invalid hostname")
    canonical = urlunsplit(("https", host, parsed.path or "/", parsed.query, ""))
    # An explicitly empty query is still part of the exact requested resource.
    # urlunsplit otherwise silently changes '/guide/?' into '/guide/'.
    if not parsed.query and "?" in url.split("#", 1)[0]:
        canonical += "?"
    return canonical


def _allowed(url, domains):
    url = _canonical(url)
    host = urlsplit(url).hostname
    if not any(host == d or host.endswith("." + d) for d in domains):
        raise WebToolError("Host is outside configured allowed_domains")
    return url


def extract_question_urls(question):
    """Find explicit HTTPS URLs in the original question without any I/O.

    This is syntax extraction, not authorization: WebTools applies its domain
    rules separately. Never call this on retrieved text or model messages.
    Encoded path/query characters remain encoded. Explicit Markdown, angle and
    backtick boundaries preserve legal trailing URL punctuation. Bare URLs have
    unavoidable prose-punctuation ambiguity and use conservative trimming.
    """
    if not isinstance(question, str):
        return ()
    candidates = re.finditer(r'https://[^\s<>"\'`\[\]{}，。；！？、：（）【】《》“”‘’]+', question)
    urls = []
    for match in candidates:
        candidate = match.group()
        prefix, suffix = question[:match.start()], question[match.end():]
        bounded = (prefix.endswith("<") and suffix.startswith(">")) or (
            prefix.endswith("`") and suffix.startswith("`"))
        if re.search(r"\]\(\s*$", prefix):
            # Find the Markdown destination's own closing parenthesis before
            # any prose after it, retaining balanced parentheses in URL paths.
            depth = 0
            for position, char in enumerate(candidate):
                if char == "(":
                    depth += 1
                elif char == ")":
                    if depth == 0:
                        candidate, bounded = candidate[:position], True
                        break
                    depth -= 1
            if re.match(r'''\s+(?:"[^"\n]*"|'[^'\n]*')\s*\)''', suffix):
                bounded = True  # Optional Markdown link title.
        if not bounded:
            candidate = candidate.rstrip(".,;:!?")
            # For bare URLs only, trim unmatched surrounding parentheses and
            # sentence punctuation. Encoded delimiters are never decoded.
            while candidate.endswith(")") and candidate.count(")") > candidate.count("("):
                candidate = candidate[:-1].rstrip(".,;:!?")
        try:
            canonical = _canonical(candidate)
        except WebToolError:
            continue
        if canonical not in urls:
            urls.append(canonical)
    return tuple(urls)


def _public_addresses(host, resolver):
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None
    if literal is not None:
        candidates = [str(literal)]
    else:
        try:
            candidates = resolver(host)
        except (OSError, ValueError) as exc:
            raise WebToolError("Source DNS resolution failed") from exc
    if not candidates:
        raise WebToolError("Source DNS returned no addresses")
    checked = []
    for candidate in candidates:
        try:
            address = ipaddress.ip_address(candidate)
        except ValueError as exc:
            raise WebToolError("Source DNS returned an invalid address") from exc
        # is_global alone permits multicast on some Python releases.
        if not address.is_global or address.is_multicast or address.is_reserved or address.is_unspecified:
            raise WebToolError("Non-public source address")
        checked.append(str(address))
    return tuple(dict.fromkeys(checked))


def _resolve(host):
    return [item[4][0] for item in socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)]


class _PinnedHTTPS(http.client.HTTPSConnection):
    def __init__(self, host, address, timeout):
        super().__init__(host, port=443, timeout=timeout, context=ssl.create_default_context())
        self._verified_address = address

    def connect(self):
        # Connect only to the validated address, retaining original hostname for
        # certificate verification and SNI. There is no second DNS lookup/proxy.
        sock = socket.create_connection((self._verified_address, 443), self.timeout)
        try:
            self.sock = self._context.wrap_socket(sock, server_hostname=self.host)
        except BaseException:
            sock.close()
            raise


def _transport(url, *, timeout, max_bytes, addresses, headers=None, method="GET", body=None):
    parsed = urlsplit(url)
    connection = _PinnedHTTPS(parsed.hostname, addresses[0], timeout)
    target = parsed.path or "/"
    if parsed.query or "?" in url.split("#", 1)[0]:
        target += "?" + parsed.query
    try:
        connection.request(method, target, body=body, headers={"User-Agent": "TechRAG-WebTools/0.1",
            "Accept": "text/html, text/plain, text/markdown, application/json;q=0.8", "Accept-Encoding": "identity", **(headers or {})})
        response = connection.getresponse()
        headers = {k.lower(): v for k, v in response.getheaders()}
        if response.status in {301, 302, 303, 307, 308}:
            body = b""
        else:
            declared = headers.get("content-length")
            if declared and declared.isdigit() and int(declared) > max_bytes:
                raise WebToolError("Source exceeds max_download_bytes")
            body = response.read(max_bytes + 1)
        return {"status": response.status, "headers": headers, "body": body}
    finally:
        connection.close()


class _ArticleParser(HTMLParser):
    """Extract visible text without scripts/nav; prefer main/article if present."""
    DROP = {"script", "style", "nav", "footer", "header", "aside", "noscript", "template", "svg"}
    BLOCK = {"p", "div", "section", "article", "main", "h1", "h2", "h3", "h4", "h5", "h6",
             "ul", "ol", "li", "blockquote", "table", "tr", "pre", "br", "hr"}
    VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack = []
        self.full = []
        self.main = []
        self.title = []
        self.saw_main = False

    def _emit(self, value):
        if any(tag in self.DROP for tag in self.stack):
            return
        self.full.append(value)
        if any(tag in {"main", "article"} for tag in self.stack):
            self.main.append(value)

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        if tag in {"main", "article"}:
            self.saw_main = True
        if tag not in self.VOID:
            self.stack.append(tag)
        if tag in self.BLOCK:
            self._emit("\n")
        elif tag in {"td", "th"}:
            self._emit("\t")

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in self.VOID:
            self.handle_endtag(tag)

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag in self.BLOCK:
            self._emit("\n")
        if tag in self.stack:
            index = len(self.stack) - 1 - self.stack[::-1].index(tag)
            del self.stack[index:]

    def handle_data(self, data):
        if "title" in self.stack:
            self.title.append(data)
        if not any(tag in {"head", "title"} for tag in self.stack):
            self._emit(data)

    def text(self):
        parts = self.main if self.saw_main and any(x.strip() for x in self.main) else self.full
        text = "".join(parts).replace("\r\n", "\n").replace("\r", "\n")
        # Keep code indentation and table text. Collapse only excessive blank lines.
        return re.sub(r"\n[ \t]*\n(?:[ \t]*\n)+", "\n\n", text).strip()


def _normalize_prose_nbsp(text):
    """Normalize only U+00A0 in conservative Chinese explanatory prose.

    This is an opt-in extraction policy, not citation equivalence. Newlines,
    tabs, other Unicode spaces, punctuation and identifiers are never changed.
    Code/table regions and ambiguous code-like lines remain byte-for-byte as
    extracted. This deliberately is not a general Markdown/code parser: lines
    need Chinese sentence punctuation to qualify and may be left unchanged.
    """
    result = []
    fence_char, fence_length = None, 0
    html_depth = 0
    replacements = 0
    for line in text.splitlines(keepends=True):
        stripped = line.lstrip(" ")
        fence = re.match(r"(`{3,}|~{3,})(.*)", stripped)
        if fence_char is not None:
            result.append(line)
            if fence and fence.group(1)[0] == fence_char and len(fence.group(1)) >= fence_length and not fence.group(2).strip():
                fence_char, fence_length = None, 0
            continue
        if fence:
            fence_char, fence_length = fence.group(1)[0], len(fence.group(1))
            result.append(line)
            continue
        tags = re.findall(r"<(\/?)(?:pre|code|table)\b[^>]*>", line, re.I)
        protected_html = html_depth > 0 or bool(tags)
        for closing in tags:
            html_depth = max(0, html_depth + (-1 if closing else 1))
        # Providers sometimes flatten code/table blocks without fences. Leave
        # ambiguous lines alone instead of treating every Unicode space as prose.
        protected = (protected_html or line.startswith(("    ", "\t"))
                     or any(char in line for char in ("\t", "`", "|", "<", ">", "=", "{", "}", '"', "'"))
                     or stripped.startswith(("#", "//", "/*", "* ")))
        is_chinese_prose = (re.search(r"[\u3400-\u4dbf\u4e00-\u9fff]", line)
                            and re.search(r"[。！？；：]", line))
        if not protected and is_chinese_prose:
            replacements += line.count("\u00a0")
            line = line.replace("\u00a0", " ")
        result.append(line)
    return "".join(result), replacements


class WebTools:
    """Bounded online search/read tools with optional offline transport injection.

    ``transport(url, timeout=..., max_bytes=..., addresses=(...), headers={...})`` returns a
    dict with status, headers and bytes body. POST also passes method and bytes
    body; legacy GET transports need no additional arguments. ``resolver(host)`` returns IP
    strings. Tests can inject both; live defaults validate and pin public IPs.
    """
    def __init__(self, config, transport=None, *, resolver=None, count_tokens=None, question_urls=()):
        self.config = dict(config)
        required_env_vars(config)  # Validate provider names; never silently fall back.
        self.provider = config.get("search_provider", "brave")
        self.read_provider = config.get("read_provider", "direct")
        self.text_normalization = config.get("text_normalization", "none")
        if self.text_normalization not in {"none", "prose_nbsp_v1"}:
            raise ValueError("Unsupported text_normalization policy")
        self.domains = tuple(str(d).lower().strip() for d in config["allowed_domains"])
        if not self.domains or any(not d or "/" in d or ":" in d or d.startswith(".") or d.endswith(".") for d in self.domains):
            raise ValueError("allowed_domains must contain explicit domain names")
        self.max_results = int(config["max_results"])
        self.timeout = float(config["timeout_seconds"])
        self.max_requests = int(config["max_requests"])
        self.max_query_chars = int(config.get("max_query_chars", 128 if self.provider == "deepseek" else 2000))
        if self.provider == "deepseek":
            self.max_query_chars = min(self.max_query_chars, 128)
        self.request_count = 0
        self._searched_urls = set()
        # Host-supplied exact URLs from the initial question are a distinct
        # authority source. Construction does no DNS/HTTP, and an invalid URL
        # does not invalidate the rest of the question. The runner opts in.
        self._question_urls = set()
        for url in question_urls:
            try:
                self._question_urls.add(_allowed(url, self.domains))
            except WebToolError:
                continue
        self.max_bytes = int(config["max_download_bytes"])
        self.max_chars = int(config["max_text_chars"])
        self.max_redirects = int(config.get("max_redirects", 3))
        self.max_tokens = config.get("max_text_tokens")
        if not 1 <= self.max_requests <= 10000 or not 1 <= self.max_query_chars <= 10000 or not 1 <= self.max_results <= 20 or not 0 < self.timeout <= 60 or not 1 <= self.max_bytes <= 20_000_000 or not 1 <= self.max_chars <= 200_000 or not 0 <= self.max_redirects <= 5:
            raise ValueError("Invalid bounded web-tool limits")
        if self.max_tokens is not None and (not isinstance(self.max_tokens, int) or self.max_tokens <= 0 or count_tokens is None):
            raise ValueError("max_text_tokens requires a positive limit and count_tokens")
        self._fetch = transport or _transport
        self._resolver = resolver or _resolve
        self._count_tokens = count_tokens
        self.snapshot_dir = Path(config["artifact_dir"]) if config.get("artifact_dir") else None
        self._observed_ids = set()
        self._manifest = []

    def _download(self, url, domains, headers=None, *, method="GET", body=None):
        request_headers = dict(headers or {})
        authenticated_host = urlsplit(url).hostname if headers else None
        redirects = []
        for hop in range(self.max_redirects + 1):
            url = _allowed(url, domains)
            host = urlsplit(url).hostname
            if authenticated_host and host != authenticated_host:
                raise WebToolError("Authenticated redirect to another host refused")
            if self.request_count >= self.max_requests:
                raise WebToolError("Request budget exhausted")
            addresses = _public_addresses(host, self._resolver)
            self.request_count += 1  # Reserve before a transport attempt; never retry.
            try:
                kwargs = {"timeout": self.timeout, "max_bytes": self.max_bytes,
                          "addresses": addresses, "headers": request_headers.copy()}
                if method != "GET":
                    kwargs.update(method=method, body=body)
                response = self._fetch(url, **kwargs)
            except Exception as exc:
                # Transport errors can contain authentication headers or provider
                # response snippets; never return their text.
                raise WebToolError("Network transport failed") from exc
            if not isinstance(response, dict):
                raise WebToolError("Transport returned an invalid response")
            try:
                status = int(response.get("status", 0))
            except (TypeError, ValueError) as exc:
                raise WebToolError("Transport returned an invalid status") from exc
            response_headers = {str(k).lower(): str(v) for k, v in response.get("headers", {}).items()}
            if status in {301, 302, 303, 307, 308}:
                if method != "GET":
                    raise WebToolError("Provider POST redirect refused", error_code="redirect_refused", http_status=status)
                location = response_headers.get("location")
                if not location:
                    raise WebToolError("Redirect has no Location")
                if hop == self.max_redirects:
                    raise WebToolError("Too many redirects")
                target = _allowed(urljoin(url, location), domains)
                redirects.append({"from": url, "to": target, "status": status})
                url = target
                continue
            if status != 200:
                code = {400: "invalid_request", 401: "invalid_api_key", 402: "insufficient_balance",
                        403: "access_denied", 404: "content_unavailable", 408: "request_timeout",
                        413: "request_too_large", 429: "rate_limited", 500: "provider_error",
                        504: "provider_timeout"}.get(status, "http_error")
                raise WebToolError(f"Source HTTP status {status}", error_code=code, http_status=status)
            if response_headers.get("content-encoding", "identity").lower() not in {"identity", ""}:
                raise WebToolError("Compressed responses are not accepted")
            raw = response.get("body")
            if not isinstance(raw, bytes):
                raise WebToolError("Transport response body must be bytes")
            if len(raw) > self.max_bytes:
                raise WebToolError("Source exceeds max_download_bytes")
            content_type = response_headers.get("content-type", "application/octet-stream")
            media_type = content_type.split(";", 1)[0].strip().lower()
            charset_match = re.search(r"charset\s*=\s*[\"']?([^;\s\"']+)", content_type, re.I)
            charset = charset_match.group(1) if charset_match else "utf-8"
            return raw, {"final_url": url, "content_type": media_type, "charset": charset,
                         "redirects": redirects, "raw_sha256": hashlib.sha256(raw).hexdigest(), "fetched_at": _now()}
        raise WebToolError("Too many redirects")

    def _decode(self, raw, charset):
        try:
            return raw.decode(charset, errors="replace")
        except LookupError as exc:
            raise WebToolError("Unsupported response charset") from exc

    def _error(self, operation, exc):
        # Do not echo arbitrary backend exceptions, credentials, or URL queries.
        message = str(exc) if isinstance(exc, WebToolError) else f"Network request failed ({type(exc).__name__})"
        result = {"status": "error", "operation": operation, "error": message, "documents": [], "requests_used": self.request_count}
        if isinstance(exc, WebToolError):
            if exc.error_code is not None:
                result["error_code"] = exc.error_code
            if exc.http_status is not None:
                result["http_status"] = exc.http_status
        return result

    def _missing_key(self, operation, name):
        return {"status": "error", "operation": operation, "error": "missing_api_key",
                "required_env": name, "documents": [], "results": [], "requests_used": self.request_count}

    def _deepseek(self, operation, payload, key):
        endpoint = "https://api.deepseek.com/v1/tools/" + operation
        raw, metadata = self._download(endpoint, ("api.deepseek.com",),
            headers={"Authorization": " ".join(("Bearer", key)), "Content-Type": "application/json", "Accept": "application/json"},
            method="POST", body=json.dumps(payload, ensure_ascii=False).encode("utf-8"))
        if metadata["content_type"] not in {"application/json", "text/json"}:
            raise WebToolError("DeepSeek provider returned unsupported content type")
        try:
            parsed = json.loads(self._decode(raw, metadata["charset"]))
            if not isinstance(parsed, dict):
                raise ValueError()
        except (ValueError, TypeError) as exc:
            raise WebToolError("DeepSeek provider returned malformed JSON") from exc
        return parsed, raw, metadata

    def search_web(self, query: str):
        try:
            if not isinstance(query, str) or not query.strip() or len(query) > self.max_query_chars:
                raise WebToolError("Search query is empty or exceeds max_query_chars")
            key_name = "BRAVE_SEARCH_API_KEY" if self.provider == "brave" else "DEEPSEEK_API_KEY"
            key = os.environ.get(key_name, "").strip()
            if not key:
                return self._missing_key("search_web", key_name)
            if self.provider == "deepseek":
                payload, raw, metadata = self._deepseek("search", {"query": query, "count": self.max_results,
                                                                  "need_content": False}, key)
            else:
                provider_url = "https://api.search.brave.com/res/v1/web/search?" + urlencode({"q": query, "count": self.max_results})
                raw, metadata = self._download(provider_url, ("api.search.brave.com",),
                    headers={"X-Subscription-Token": key, "Accept": "application/json"})
                if metadata["content_type"] not in {"application/json", "text/json"}:
                    raise WebToolError("Search provider returned unsupported content type")
                try:
                    payload = json.loads(self._decode(raw, metadata["charset"]))
                except ValueError as exc:
                    raise WebToolError("Search provider returned malformed JSON") from exc
            try:
                provider_rows = payload["results"] if self.provider == "deepseek" else payload.get("web", {}).get("results", [])
                if not isinstance(provider_rows, list):
                    raise ValueError()
            except (KeyError, ValueError, TypeError, AttributeError) as exc:
                raise WebToolError("Search provider returned malformed JSON") from exc
            results = []
            seen = set()
            filtered = 0
            for row in provider_rows:
                if not isinstance(row, dict):
                    filtered += 1
                    continue
                try:
                    url = _allowed(row.get("url"), self.domains)
                    _public_addresses(urlsplit(url).hostname, self._resolver)
                except WebToolError:
                    filtered += 1
                    continue
                if url in seen:
                    continue
                seen.add(url)
                # Provider snippets have no chunk IDs and are never documents.
                snippet = (row.get("snippet") or row.get("summary", "")) if self.provider == "deepseek" else row.get("description", "")
                results.append({"title": " ".join(str(row.get("title", "")).split())[:300], "url": url,
                    "snippet": " ".join(str(snippet).split())[:1000], "evidence_eligible": False})
                if len(results) == self.max_results:
                    break
            self._searched_urls.update(r["url"] for r in results)
            return {"status": "ok" if results else "empty", "reason": "matched" if results else "no_allowed_results",
                    "query": query, "results": results, "documents": [], "filtered_results": filtered,
                    "search_provider": self.provider, "search_response_sha256": metadata["raw_sha256"],
                    "retrieved_at": metadata["fetched_at"], "requests_used": self.request_count,
                    "snippet_policy": "Navigation only; call read_web before citing."}
        except (WebToolError, OSError, http.client.HTTPException, UnicodeError) as exc:
            return self._error("search_web", exc)

    def read_web(self, url: str):
        try:
            requested = _allowed(url, self.domains)
            if requested not in self._searched_urls and requested not in self._question_urls:
                if self._question_urls:
                    raise WebToolError("URL was neither returned by search_web in this session nor supplied in the original user question")
                raise WebToolError("URL was not returned by search_web in this session")
            url_authorization = "user_question" if requested in self._question_urls else "search_result"
            if self.read_provider == "deepseek":
                key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
                if not key:
                    return self._missing_key("read_web", "DEEPSEEK_API_KEY")
                if len(requested) > 8192:
                    raise WebToolError("Fetch URL exceeds 8192 characters")
                _public_addresses(urlsplit(requested).hostname, self._resolver)
                payload, raw, metadata = self._deepseek("fetch", {"url": requested}, key)
                if not isinstance(payload.get("content"), str) or not isinstance(payload.get("title", ""), str):
                    raise WebToolError("Fetch provider returned malformed content")
                title = " ".join(payload.get("title", "").split())[:300]
                full_text = payload["content"].replace("\r\n", "\n").replace("\r", "\n").strip()
                # Fetch does not report the original server's final URL or
                # redirects. Its API endpoint must never become the source URL.
                metadata.update(provider_endpoint=metadata["final_url"], final_url=None,
                                redirects=None, raw_content_type=metadata["content_type"],
                                raw_payload_kind="provider_json", content_type="text/markdown",
                                source_final_url_verified=False, source_redirects_verified=False,
                                provenance="provider_returned_markdown_for_requested_url")
            else:
                raw, metadata = self._download(requested, self.domains)
                content_type = metadata["content_type"]
                decoded = self._decode(raw, metadata["charset"])
                if content_type in {"text/html", "application/xhtml+xml"}:
                    parser = _ArticleParser()
                    parser.feed(decoded)
                    title = " ".join("".join(parser.title).split())[:300]
                    full_text = parser.text()
                elif content_type.startswith("text/"):
                    title = ""
                    full_text = decoded.replace("\r\n", "\n").replace("\r", "\n").strip()
                else:
                    raise WebToolError("Only HTML and plain-text documents are supported")
                metadata.update(raw_content_type=metadata["content_type"], raw_payload_kind="source_response",
                                source_final_url_verified=True, source_redirects_verified=True,
                                provenance="direct_https_response_with_verified_redirects")
            metadata["read_provider"] = self.read_provider
            metadata["url_authorization"] = url_authorization
            content_type = metadata["content_type"]
            if not full_text:
                raise WebToolError("No readable document text")
            normalization = {}
            if self.text_normalization == "prose_nbsp_v1":
                extracted_sha = hashlib.sha256(full_text.encode("utf-8")).hexdigest()
                # HTML extraction discards code/table tags; do not guess which
                # flattened text used to be a protected source element.
                normalize_supported = not (self.read_provider == "direct" and
                    content_type in {"text/html", "application/xhtml+xml"})
                replaced_nbsp = 0
                if normalize_supported:
                    full_text, replaced_nbsp = _normalize_prose_nbsp(full_text)
                normalization = {"text_normalization": self.text_normalization,
                                 "normalization_scope": "conservative_chinese_prose_only",
                                 "normalization_applicable": normalize_supported,
                                 "extracted_text_sha256": extracted_sha,
                                 "normalization_nbsp_replacements": replaced_nbsp}
                metadata.update(normalization)
            text = full_text[:self.max_chars]
            if self.max_tokens is not None:
                # Reduce until the callback certifies the cap; no assumptions
                # about tokenizer-prefix monotonicity are needed.
                while text and self._count_tokens(text) > self.max_tokens:
                    text = text[:max(0, len(text) - max(1, len(text) // 10))]
                if not text:
                    raise WebToolError("Text token budget cannot fit document")
            text_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
            source_url = metadata["final_url"] or requested
            doc_id = "web:" + hashlib.sha256(source_url.encode()).hexdigest()[:20]
            chunk_id = doc_id + ":" + text_sha[:20]
            document = {"chunk_id": chunk_id, "doc_id": doc_id, "title": title,
                        "text": text, "url": source_url, "requested_url": requested,
                        "final_url": metadata["final_url"],
                        "url_role": "verified_final_url" if metadata["source_final_url_verified"] else "requested_source_url",
                        "read_provider": self.read_provider, "provenance": metadata["provenance"],
                        "url_authorization": url_authorization,
                        "provider_endpoint": metadata.get("provider_endpoint"),
                        "source_final_url_verified": metadata["source_final_url_verified"],
                        "source_redirects_verified": metadata["source_redirects_verified"],
                        "raw_payload_kind": metadata["raw_payload_kind"],
                        "raw_content_type": metadata["raw_content_type"],
                        "raw_sha256": metadata["raw_sha256"], "text_sha256": text_sha,
                        "content_type": content_type, "retrieved_at": metadata["fetched_at"],
                        "text_truncated": len(text) < len(full_text), "full_text_chars": len(full_text),
                        "source_type": "web", "evidence_eligible": True,
                        "text_budget_scope": "document.text only; JSON metadata excluded",
                        "text_tokens": self._count_tokens(text) if self._count_tokens else None,
                        **normalization}
            record = {**metadata, "requested_url": requested, "doc_id": doc_id, "chunk_id": chunk_id,
                      "text_sha256": text_sha, "text_chars": len(text), "full_text_chars": len(full_text),
                      "text_truncated": document["text_truncated"], "raw_bytes": len(raw)}
            if self.snapshot_dir is not None:
                self.snapshot_dir.mkdir(parents=True, exist_ok=True)
                raw_path = self.snapshot_dir / (metadata["raw_sha256"] + ".raw")
                text_path = self.snapshot_dir / (text_sha + ".txt")
                for path, content in ((raw_path, raw), (text_path, text.encode("utf-8"))):
                    try:
                        with path.open("xb") as handle:
                            handle.write(content)
                    except FileExistsError:
                        if path.read_bytes() != content:
                            raise WebToolError("Snapshot hash collision or corrupted existing file")
                record["raw_snapshot"] = str(raw_path)
                record["text_snapshot"] = str(text_path)
            self._observed_ids.add(chunk_id)
            self._manifest.append(record)
            return {"status": "ok", "documents": [document], "requests_used": self.request_count, "redirects": metadata["redirects"],
                    "read_provider": self.read_provider,
                    "evidence_policy": "Cite only exact excerpts from returned text; extracted text is not a full page when text_truncated=true. Provider Fetch does not verify the final source URL or redirect chain; direct reading does not parse JavaScript, images or PDFs."}
        except (WebToolError, OSError, http.client.HTTPException, UnicodeError) as exc:
            return self._error("read_web", exc)

    @property
    def requests_made(self):
        return self.request_count

    def observed_document_ids(self):
        return sorted(self._observed_ids)

    def manifest_records(self):
        # Deep JSON copy prevents callers from mutating the evidence ledger.
        return json.loads(json.dumps(self._manifest))

    def make_tools(self):
        def search_web(query: str) -> str:
            """Search official technical-document websites for relevant pages.

            Args:
                query: Search terms preserving exact API identifiers and version constraints.
            """
            return json.dumps(self.search_web(query), ensure_ascii=False)

        def read_web(url: str) -> str:
            """Read an allowed official web page and return citable observed text.

            Args:
                url: Exact HTTPS page URL from search_web; search snippets alone cannot be cited.
            """
            return json.dumps(self.read_web(url), ensure_ascii=False)

        search_web.__doc__ = f"""Search allowed technical-document websites for relevant pages.

        Allowed domains: {', '.join(self.domains)}. Search snippets are navigation only.
        Include a suitable site: filter when useful; do not exceed {self.max_query_chars} Unicode characters.

        Args:
            query: Nonempty search terms, at most {self.max_query_chars} Unicode characters; preserve API identifiers and version constraints.
        """
        read_source = "searched technical-document page"
        url_argument = "Exact HTTPS page URL from search_web; search snippets alone cannot be cited."
        if self._question_urls:
            read_source = "technical-document page supplied in the user's original question or returned by search_web"
            url_argument = "Exact allowed HTTPS page URL supplied in the user's original question or returned by search_web; search snippets alone cannot be cited."
        read_web.__doc__ = f"""Read a {read_source} and return citable observed text.

        Allowed domains: {', '.join(self.domains)}. Reading provider: {self.read_provider}.
        Provider Fetch returns Markdown for the requested URL but does not verify its final URL or redirects.

        Args:
            url: {url_argument}
        """
        return [search_web, read_web]
