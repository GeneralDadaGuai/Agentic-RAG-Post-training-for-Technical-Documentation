"""Opt-in model-visible document projection with a complete audit sidecar.

Apply only after retrieval/selection, immediately before serializing a tool
response for the model. Never replace the retriever's corpus or by_id index
with this view. Callers must persist the sidecar outside model messages.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json


DOCUMENT_FIELDS = ("chunk_id", "doc_id", "title", "text", "url", "product", "version")
SCHEMA_VERSION = 1
PROJECTION = "document-fields-v1"


def _digest(value):
    # This is a JSON-content identity, not a byte-for-byte wire serialization.
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _visible(response):
    if not isinstance(response, dict):
        raise ValueError("Tool response must be a JSON object")
    if any(not isinstance(key, str) for key in response):
        raise ValueError("Tool response keys must be strings")
    result = deepcopy(response)
    if "documents" not in response:
        return result
    documents = response["documents"]
    if not isinstance(documents, list) or any(not isinstance(doc, dict) for doc in documents):
        raise ValueError("documents must be a list of JSON objects")
    if any(not isinstance(key, str) for doc in documents for key in doc):
        raise ValueError("Document keys must be strings")
    # Keep original key order and all source strings exactly. Missing optional
    # fields remain missing; this layer does not invent attribution or defaults.
    result["documents"] = [
        {key: deepcopy(value) for key, value in doc.items() if key in DOCUMENT_FIELDS}
        for doc in documents
    ]
    return result


def project_tool_payload(response: dict) -> tuple[dict, dict]:
    """Return an independent model view and an independent complete sidecar.

    Every top-level field is retained, including error/status/filter/options.
    Only fields inside top-level ``documents`` are projected. Empty responses,
    missing documents, duplicate IDs, document ordering and text are preserved.
    Malformed response shapes raise ValueError; they are not silently repaired.
    Sidecars retain all original fields and are JSON serializable. The caller
    must keep them out of the model context and log them for provenance.
    """
    visible = _visible(response)
    original = deepcopy(response)
    sidecar = {
        "schema_version": SCHEMA_VERSION,
        "projection": PROJECTION,
        "original_sha256": _digest(original),
        "visible_sha256": _digest(visible),
        "original_response": original,
    }
    return visible, sidecar


def restore_tool_payload(visible: dict, sidecar: dict) -> dict:
    """Verify the view/sidecar binding and return a fresh original response.

    Hashes detect accidental corruption, not adversarial re-signing. Equality
    is checked against a fresh projection as well as stored content hashes.
    Restoration is JSON-lossless, not a promise about original wire whitespace.
    """
    if not isinstance(sidecar, dict) or sidecar.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported tool-payload sidecar schema")
    if sidecar.get("projection") != PROJECTION or "original_response" not in sidecar:
        raise ValueError("Invalid tool-payload sidecar")
    original = sidecar["original_response"]
    expected = _visible(original)
    if _digest(original) != sidecar.get("original_sha256"):
        raise ValueError("Original tool response hash mismatch")
    if _digest(visible) != sidecar.get("visible_sha256"):
        raise ValueError("Visible tool response hash mismatch")
    if visible != expected:
        raise ValueError("Visible response does not match original projection")
    return deepcopy(original)
