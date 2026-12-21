"""Bounded source acquisition. No network activity occurs on import."""
from __future__ import annotations

import hashlib
import ipaddress
import json
import os
import socket
import time
from datetime import datetime, timezone
from urllib.error import HTTPError
from urllib.parse import urlencode, urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .io import load_jsonl, resolve


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def validate_url(url, domains, resolve_dns=True):
    parsed = urlsplit(url)
    host = parsed.hostname or ""
    if parsed.scheme != "https" or parsed.username or parsed.password or parsed.port not in (None, 443):
        raise ValueError("Only HTTPS URLs without credentials on port 443 are supported")
    if not domains or not any(host == d or host.endswith("." + d) for d in domains):
        raise ValueError(f"Host is outside allowed_domains: {host}")
    if resolve_dns:
        addresses = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
        if not addresses or any(not ipaddress.ip_address(item[4][0]).is_global for item in addresses):
            raise ValueError("Non-public source address")
    return parsed


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def download(url, config, domains=None, headers=None):
    domains = config["allowed_domains"] if domains is None else domains
    opener = build_opener(NoRedirect())
    for _ in range(6):
        validate_url(url, domains)
        request = Request(url, headers={"User-Agent": "TechRAG-Dataset/0.1", **(headers or {})})
        try:
            response = opener.open(request, timeout=config["request_timeout_seconds"])
        except HTTPError as exc:
            if exc.code in (301, 302, 303, 307, 308):
                location = exc.headers.get("Location")
                if not location:
                    raise ValueError("Redirect has no Location") from exc
                next_url = urljoin(url, location)
                # Never forward provider credentials to a different host.
                if headers and urlsplit(next_url).netloc != urlsplit(url).netloc:
                    raise ValueError("Authenticated redirect to a different host refused") from exc
                url = next_url
                continue
            raise RuntimeError(f"Source HTTP status {exc.code}") from None
        with response:
            content = response.read(config["max_download_bytes"] + 1)
            if len(content) > config["max_download_bytes"]:
                raise ValueError("Source exceeds max_download_bytes")
            return content, {"final_url": url, "content_type": response.headers.get_content_type(),
                             "charset": response.headers.get_content_charset() or "utf-8",
                             "fetched_at": utc_now(), "sha256": hashlib.sha256(content).hexdigest()}
    raise ValueError("Too many redirects")


def extract_text(raw, metadata):
    text = raw.decode(metadata.get("charset", "utf-8"), errors="replace")
    if metadata["content_type"] in {"text/html", "application/xhtml+xml"}:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(text, "html.parser")
        title = soup.title.get_text(" ", strip=True) if soup.title else ""
        for element in soup.select("script, style, nav, footer, header, aside"):
            element.decompose()
        body = soup.find("main") or soup.find("article") or soup.body or soup
        # Preserve preformatted code; rendering JavaScript and OCR are deliberately out of scope.
        for pre in body.find_all("pre"):
            pre.replace_with("\n\n```\n" + pre.get_text() + "\n```\n\n")
        return title, body.get_text("\n", strip=True)
    if metadata["content_type"].startswith("text/"):
        return "", text
    raise ValueError("Only HTML and text sources are supported; PDFs need a separate parser")


def acquire_source(source, config, snapshots):
    if bool(source.get("url")) == bool(source.get("path")):
        raise ValueError("Each source must have exactly one of url/path")
    if not source.get("group") or not source.get("id"):
        raise ValueError("Source requires an explicit id and document-family group")
    document = {}
    if source.get("path"):
        path = resolve(source["path"])
        if path.stat().st_size > config["max_download_bytes"]:
            raise ValueError("Local source exceeds max_download_bytes; split the file or change config")
        raw = path.read_bytes()
        if path.suffix == ".jsonl":
            matches = [r for r in load_jsonl(path) if r.get("doc_id") == source.get("document_id")]
            if len(matches) != 1:
                raise ValueError("JSONL source requires a unique document_id")
            document = matches[0]
            title, text = document.get("title", ""), document.get("text", document.get("content", ""))
        elif path.suffix in {".md", ".txt"}:
            title, text = path.stem, raw.decode("utf-8")
        else:
            raise ValueError("Local pipeline sources must be .md/.txt/.jsonl")
        metadata = {"sha256": hashlib.sha256(raw).hexdigest(), "fetched_at": utc_now(), "local_path": str(path)}
    else:
        raw, metadata = download(source["url"], config)
        title, text = extract_text(raw, metadata)
        time.sleep(config["request_interval_seconds"])
    if not isinstance(text, str) or len(text.strip()) < config["min_document_chars"]:
        raise ValueError("Empty/short extracted document; inspect the raw source")
    snapshot = snapshots / (metadata["sha256"] + ".raw")
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    if not snapshot.exists():
        temporary = snapshot.with_suffix(".tmp")
        temporary.write_bytes(raw)
        temporary.replace(snapshot)
    return {**document, "doc_id": source["id"], "group": source["group"], "title": source.get("title") or title,
            "text": text.replace("\r\n", "\n").strip(), "url": source.get("url") or source.get("source_url") or document.get("url", ""),
            "product": source.get("product", ""), "version": str(source.get("version", "")),
            "source_type": source.get("source_type", "local"), "source_metadata": metadata,
            "snapshot": str(snapshot), "synthetic": bool(document.get("synthetic", False))}


def discover_query(item, config):
    if config["discovery"]["provider"] != "brave":
        raise ValueError("This adapter supports Brave Search only")
    key = os.environ.get("BRAVE_SEARCH_API_KEY")
    if not key:
        raise ValueError("Set BRAVE_SEARCH_API_KEY in the remote environment")
    count = config["discovery"]["max_results_per_query"]
    if not 1 <= count <= 20:
        raise ValueError("Brave result count must be between 1 and 20")
    url = "https://api.search.brave.com/res/v1/web/search?" + urlencode({"q": item["query"], "count": count})
    raw, _ = download(url, config, ["api.search.brave.com"], {"X-Subscription-Token": key, "Accept": "application/json"})
    result = []
    for entry in json.loads(raw).get("web", {}).get("results", []):
        try:
            validate_url(entry["url"], config["allowed_domains"], resolve_dns=False)
        except ValueError:
            continue
        result.append({"id": hashlib.sha256(entry["url"].encode()).hexdigest()[:16], "url": entry["url"],
                       "title": entry.get("title", ""), "group": item["group"], "product": item.get("product", ""),
                       "version": item.get("version", ""), "source_type": "search_candidate",
                       "discovery_query": item["query"], "reviewed": False})
    return result
