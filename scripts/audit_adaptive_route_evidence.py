#!/usr/bin/env python3
"""Offline evidence/route inventory; never grants semantic or training approval."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

BODY_TOOLS = {"search_docs": "local", "read_document": "local", "read_web": "web"}


def sha(value):
    return hashlib.sha256(value).hexdigest()


def fingerprint(value):
    return sha(json.dumps(value, ensure_ascii=False, sort_keys=True,
                          separators=(",", ":")).encode())


def decode(value):
    if isinstance(value, dict):
        return value
    try:
        result = json.loads(value)
        return result if isinstance(result, dict) else {}
    except (ValueError, TypeError):
        return {}


def source_url(value):
    """Strip fragments, but preserve queries and pinned versions."""
    if not isinstance(value, str) or not value:
        return None
    try:
        p = urlsplit(value)
        if p.scheme not in {"http", "https"} or not p.netloc:
            return None
        return urlunsplit((p.scheme.lower(), p.netloc.lower(), p.path, p.query, ""))
    except ValueError:
        return None


def aliases(source):
    keys = set()
    if source.get("group"):
        keys.add("group:" + source["group"])
    if source.get("url"):
        keys.add("url:" + source["url"])
    if source.get("doc_id"):
        keys.add(source["kind"] + "-doc:" + source["doc_id"])
    return keys


def independent_sources(sources):
    """Two chunks/calls are one source when any source identity overlaps."""
    components = []
    for source in sources:
        keys = aliases(source)
        if not keys:
            continue  # An unidentified chunk cannot establish independence.
        touching = [c for c in components if keys & c]
        for component in touching:
            keys |= component
            components.remove(component)
        components.append(keys)
    return len(components)


def audit_candidate(candidate):
    messages = candidate.get("messages", [])
    finals = [(i, decode(m.get("content"))) for i, m in enumerate(messages)
              if m.get("role") == "assistant" and not m.get("tool_calls")]
    finals = [(i, value) for i, value in finals if "answer" in value and "citations" in value]
    final_index, final = finals[-1] if finals else (len(messages), {})
    errors, body, observed, path, actions = [], [], [], [], []
    for i, message in enumerate(messages[:final_index]):
        for call in message.get("tool_calls", []):
            actions.append(call.get("function", {}).get("name"))
        if message.get("role") != "tool":
            continue
        name = message.get("name")
        path.append(name)
        payload = decode(message.get("content"))
        if not payload:
            errors.append("unreadable_tool_payload")
        # Search-web snippets never become citable body evidence here.
        if name not in BODY_TOOLS or payload.get("status") not in {None, "ok"}:
            continue
        documents = payload.get("documents", [])
        if not isinstance(documents, list):
            errors.append("invalid_documents_payload")
            continue
        for j, document in enumerate(documents):
            if not isinstance(document, dict):
                errors.append("invalid_document")
                continue
            text = document.get("text", "")
            text = text if isinstance(text, str) else ""
            source = {"kind": BODY_TOOLS[name], "tool": name, "message_index": i,
                      "document_index": j, "chunk_id": document.get("chunk_id"),
                      "doc_id": document.get("doc_id"), "group": document.get("group"),
                      "url": source_url(document.get("url") or document.get("requested_url")),
                      "has_text": bool(text), "text_sha256": sha(text.encode())}
            observed.append(source)
            body.append((source, text))
    if not finals:
        errors.append("missing_final_json")
    citations = final.get("citations", [])
    if not isinstance(citations, list):
        errors.append("invalid_citations_list")
        citations = []
    verified, cited, citation_errors = [], [], []
    for i, citation in enumerate(citations):
        if not isinstance(citation, dict) or not citation.get("chunk_id") or not isinstance(
                citation.get("quote"), str) or not citation["quote"].strip():
            citation_errors.append({"index": i, "reason": "malformed_citation"})
            continue
        matches = [s for s, text in body if s["chunk_id"] == citation["chunk_id"]
                   and citation["quote"] in text]
        if not matches:
            citation_errors.append({"index": i, "chunk_id": citation["chunk_id"],
                                    "reason": "quote_not_in_observed_body"})
            continue
        verified.append({"index": i, "chunk_id": citation["chunk_id"],
                         "quote_sha256": sha(citation["quote"].encode()), "matches": matches})
        cited.extend(matches)
    if citation_errors:
        errors.append("unverified_citations")
    kinds = sorted({s["kind"] for s in cited})
    local_count = independent_sources([s for s in cited if s["kind"] == "local"])
    total_count = independent_sources(cited)
    category, subtype = candidate.get("category"), candidate.get("subtype")
    fit, reasons = "needs_content_review", []
    if category == "direct":
        fit = "consistent_no_tool" if not path and not actions else "needs_content_review"
        if path or actions:
            reasons.append("tool_use_requires_question_level_necessity_review")
    elif category == "clarification":
        reasons.append("must_distinguish_public_facts_from_missing_private_information")
    elif category == "web":
        fit = "supported_structure" if "web" in kinds else "declared_structure_mismatch"
        if "web" not in kinds:
            reasons.append("no_verified_web_body_citation")
        if subtype == "discover_official_source" and "search_web" not in path:
            fit = "declared_structure_mismatch"
            reasons.append("no_executed_web_search_for_discovery_label")
    elif category == "combined" and subtype in {"local_web", "local_local"}:
        valid = ({"local", "web"}.issubset(kinds) and total_count >= 2
                 if subtype == "local_web" else local_count >= 2)
        fit = "supported_structure" if valid else "declared_structure_mismatch"
        if not valid:
            reasons.append("requires_distinct_cited_local_and_web_sources" if subtype == "local_web"
                           else "requires_two_distinct_cited_local_sources")
    elif category == "local":
        fit = "supported_structure" if "local" in kinds else "declared_structure_mismatch"
    declared = set(candidate.get("source_groups", []))
    cited_groups = {s["group"] for s in cited if s["kind"] == "local" and s["group"]}
    extra = sorted(cited_groups - declared)
    return {"id": candidate["id"], "split": candidate["split"],
            "candidate_canonical_sha256": fingerprint(candidate),
            "planned_category": category, "planned_subtype": subtype,
            "action_path": actions, "executed_tool_path": path,
            "observed_sources": observed, "verified_citations": verified,
            "citation_errors": citation_errors, "mechanical_errors": sorted(set(errors)),
            "citation_integrity": "failed" if errors else "passed",
            "cited_kinds": kinds, "independent_cited_local_sources": local_count,
            "independent_cited_sources": total_count,
            "declared_structure_status": fit, "route_review_reasons": reasons,
            "declared_source_groups": sorted(declared),
            "observed_local_groups": sorted({s["group"] for s in observed if s["group"]}),
            "cited_local_groups": sorted(cited_groups), "undeclared_cited_local_groups": extra,
            "metadata_status": "needs_reconciliation" if extra else "no_cited_local_group_mismatch",
            "semantic_status": "unreviewed", "independent_approval": False,
            "training_eligible": False}


def audit_records(candidates):
    if any(c.get("split") not in {"train", "dev"} for c in candidates):
        raise ValueError("Only train/dev staging inputs are allowed; sealed test must remain closed")
    if len({c["id"] for c in candidates}) != len(candidates):
        raise ValueError("Duplicate candidate IDs; resolve lineage before auditing")
    audited = [audit_candidate(c) for c in candidates]
    membership = defaultdict(lambda: defaultdict(set))
    for candidate, result in zip(candidates, audited):
        keys = {"group:" + x for x in candidate.get("source_groups", [])}
        if candidate.get("fact_family"):
            keys.add("fact:" + candidate["fact_family"])
        for source in result["observed_sources"]:
            keys |= aliases(source)
        for key in keys:
            membership[key][candidate["split"]].add(candidate["id"])
    conflicts = [{"identity": key, "splits": {s: sorted(ids) for s, ids in splits.items()}}
                 for key, splits in sorted(membership.items()) if len(splits) > 1]
    summary = {"schema": "adaptive-route-evidence-audit-v1", "candidates": len(audited),
               "splits": dict(Counter(x["split"] for x in audited)),
               "categories": dict(Counter(x["planned_category"] for x in audited)),
               "citation_integrity": dict(Counter(x["citation_integrity"] for x in audited)),
               "declared_structure": dict(Counter(x["declared_structure_status"] for x in audited)),
               "structure_mismatch_ids": [x["id"] for x in audited
                   if x["declared_structure_status"] == "declared_structure_mismatch"],
               "metadata_reconciliation_ids": [x["id"] for x in audited
                   if x["metadata_status"] == "needs_reconciliation"],
               "actual_paths": [{"path": list(k), "count": v} for k, v in
                   Counter(tuple(x["executed_tool_path"]) for x in audited).items()],
               "split_check": {"basis": "declared groups/facts and observed groups/documents/URLs",
                   "conflicts": conflicts, "status": "conflicts_found" if conflicts else
                   ("no_conflicts_in_present_splits" if len({x['split'] for x in audited}) > 1
                    else "single_split_only_not_a_holdout_audit")},
               "coverage_complete": len(audited) == len(candidates), "silent_drops": 0,
               "semantic_status": "unreviewed", "semantic_deduplication_pending": True,
               "training_eligible": False, "independent_approval": False,
               "external_requests": 0, "model_generations": 0, "optimizer_updates": 0,
               "sealed_test_opened": False, "shutdown_enabled": False}
    return audited, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    raw = args.candidates.read_bytes()
    candidates = [json.loads(line) for line in raw.splitlines() if line.strip()]
    audited, summary = audit_records(candidates)
    summary.update({"at": datetime.now(timezone.utc).isoformat(),
                    "input_file": str(args.candidates), "input_sha256": sha(raw),
                    "script_sha256": sha(Path(__file__).read_bytes()),
                    "scope": "Structural evidence/route inventory only; not semantic approval"})
    if sha(args.candidates.read_bytes()) != summary["input_sha256"]:
        raise ValueError("Input changed during audit")
    args.output.mkdir(parents=True, exist_ok=False)
    sidecar = args.output / "evidence_route_audit.jsonl"
    sidecar.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in audited))
    summary["sidecar_sha256"] = sha(sidecar.read_bytes())
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
