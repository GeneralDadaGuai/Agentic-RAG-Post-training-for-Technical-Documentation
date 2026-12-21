"""Opt-in routing changes must preserve protocol, provenance, and supervision gates."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import socket

import pytest

from techrag.adaptive_agent import run_adaptive_agent
from techrag.adaptive_protocol import (
    SYSTEM, SYSTEM_V2, initial_messages, system_for_version,
    validate_final, validate_protocol_version,
)

ROOT = Path(__file__).resolve().parents[1]


def load_module(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


legacy = load_module("adaptive_version_test_helpers", "tests/test_adaptive_sft_entry.py")
runner = load_module("adaptive_version_runner", "scripts/run_adaptive_techdocs_v1.py")
entry = legacy.entry
package = legacy.package


@pytest.fixture(autouse=True)
def prohibit_network(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Network access forbidden in protocol version tests")
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)


def test_default_system_is_historical_v1():
    # SHA recorded before introducing the opt-in v2 routing text.
    assert hashlib.sha256(SYSTEM.encode()).hexdigest() == "4f100bc781022668088e3d5882f0f9c42dc9c78d7a474f86e0e5b2ca454bbee6"
    assert system_for_version() == system_for_version("v1") == SYSTEM
    assert initial_messages("original question") == initial_messages("original question", "v1")


def test_v2_changes_only_routing_and_keeps_strict_citations():
    assert SYSTEM_V2 != SYSTEM
    for delimiter in ("A web search result identifies a candidate source;",):
        assert SYSTEM.split(delimiter, 1)[1] == SYSTEM_V2.split(delimiter, 1)[1]
    assert "a failed local search is not a prerequisite" in SYSTEM_V2
    assert "read it directly with read_web without searching" in SYSTEM_V2
    assert "Public search cannot reveal a user's private settings" in SYSTEM_V2
    assert initial_messages("Q", "v2")[0]["content"] == SYSTEM_V2
    # An observed but altered quote is still rejected under v2.
    messages = initial_messages("Q", "v2") + [
        {"role": "tool", "name": "read_web", "content": json.dumps({"documents": [
            {"chunk_id": "web:1", "text": "Only when enabled."}]})},
        {"role": "assistant", "content": json.dumps({"answer": "Always.", "abstain": False,
            "citations": [{"chunk_id": "web:1", "quote": "Always enabled."}]})}]
    assert "citation_0:quote_not_verbatim" in validate_final(messages)["errors"]


@pytest.mark.parametrize("version", [None, True, 2, "", "V2", "v3", {}, []])
def test_unknown_version_fails_before_execution(version):
    with pytest.raises(ValueError, match="protocol_version"):
        validate_protocol_version(version)
    with pytest.raises(ValueError, match="protocol_version"):
        initial_messages("Q", version)
    with pytest.raises(ValueError, match="protocol_version"):
        run_adaptive_agent("Q", object(), [], protocol_version=version)
    with pytest.raises(ValueError, match="protocol_version"):
        runner.preflight({"protocol_version": version})


class CapturingBackend:
    def __init__(self):
        self.usage = {}
        self.observed = None

    def generate(self, messages, tools):
        self.observed = copy.deepcopy(messages)
        return {"role": "assistant", "content": json.dumps({
            "answer": "Please provide the private deployment setting.",
            "abstain": True, "citations": []})}


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_runtime_uses_selected_system_without_leaking_private_fields(version):
    backend = CapturingBackend()
    result = run_adaptive_agent("Original public question", backend, [],
        evidence_required=True, protocol_version=version)
    assert result["protocol_version"] == version
    assert backend.observed == initial_messages("Original public question", version)
    assert result["mechanical_validation"]["valid"]
    assert set(json.loads(result["messages"][-1]["content"])) == {"answer", "abstain", "citations"}
    assert "evidence_required" not in json.dumps(backend.observed)
    assert "protocol_version" not in json.dumps(backend.observed)


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_training_runtime_selects_version_and_preserves_action_mask(package, version):
    row = legacy.tool_row(package)
    row["messages"][:2] = initial_messages(row["question"], version)
    row["protocol_version"] = version
    encoded, audit = entry.encode_checked(row, legacy.Tokenizer(), row["tools"], 16384,
                                           protocol_version=version)
    supervised = bytes(x for x in encoded["labels"] if x != -100).decode()
    assert "UNIQUE_TOOL_OBSERVATION" not in supervised
    assert "read_web" in supervised and "Use the declared version." in supervised
    assert audit["masked_tool_tokens"] > 0 and audit["final_tokens"] > 0


@pytest.mark.parametrize("runtime_version,row_version", [("v1", "v2"), ("v2", "v1")])
def test_row_cannot_self_select_different_protocol(package, runtime_version, row_version):
    row = legacy.tool_row(package)
    row["messages"][:2] = initial_messages(row["question"], row_version)
    row["protocol_version"] = row_version
    with pytest.raises(ValueError, match="differs from runtime"):
        entry.validate_messages(row, row["tools"], protocol_version=runtime_version)
    del row["protocol_version"]
    with pytest.raises(ValueError, match="SYSTEM"):
        entry.validate_messages(row, row["tools"], protocol_version=runtime_version)


def test_claimed_v2_does_not_override_default_v1(package):
    row = legacy.tool_row(package)
    row["protocol_version"] = "v2"
    row["messages"][:2] = initial_messages(row["question"], "v2")
    with pytest.raises(ValueError, match="differs from runtime"):
        entry.encode_checked(row, legacy.Tokenizer(), row["tools"], 16384)


def test_preflight_selects_v2_from_hashed_runtime(package, monkeypatch):
    package["runtime"]["protocol_version"] = "v2"
    for rows in package["rows"].values():
        rows[0]["messages"][:2] = initial_messages(rows[0]["question"], "v2")
    legacy.save_package(package)
    monkeypatch.setattr(entry, "load_tokenizer", lambda _: legacy.Tokenizer())
    result = entry.preflight(package["directory"] / "manifest.json",
                             package["directory"] / "training_config.json")
    assert result["summary"]["protocol_version"] == "v2"
    assert result["summary"]["mask_verified"]
    assert result["summary"]["counts"] == {"train": 1, "dev": 1}


def test_preflight_unknown_runtime_rejected_before_tokenizer(package, monkeypatch):
    package["runtime"]["protocol_version"] = "v3"
    legacy.save_package(package)
    def forbidden(*args):
        raise AssertionError("Tokenizer should not load for an unknown protocol")
    monkeypatch.setattr(entry, "load_tokenizer", forbidden)
    with pytest.raises(ValueError, match="protocol_version"):
        entry.preflight(package["directory"] / "manifest.json",
                         package["directory"] / "training_config.json")


def test_runtime_change_cannot_reinterpret_old_rows(package, monkeypatch):
    package["runtime"]["protocol_version"] = "v2"
    legacy.save_package(package)
    monkeypatch.setattr(entry, "load_tokenizer", lambda _: legacy.Tokenizer())
    with pytest.raises(ValueError, match="SYSTEM"):
        entry.preflight(package["directory"] / "manifest.json",
                         package["directory"] / "training_config.json")


@pytest.mark.skipif(not (ROOT / "models/Qwen3-8B/tokenizer.json").exists(), reason="Local tokenizer unavailable")
def test_real_tokenizer_v2_preserves_tool_action_and_masks_observation(package):
    tokenizer = entry.load_tokenizer(package["runtime"]["model"])
    row = legacy.tool_row(package)
    row["messages"][:2] = initial_messages(row["question"], "v2")
    factory, _ = entry.make_schema_factory(package["runtime"], tokenizer)
    row["tools"] = factory(row["question"])
    encoded, audit = entry.encode_checked(row, tokenizer, row["tools"], 8192, protocol_version="v2")
    supervised = tokenizer.decode([x for x in encoded["labels"] if x != -100])
    assert "UNIQUE_TOOL_OBSERVATION" not in supervised
    assert "read_web" in supervised and "Use the declared version." in supervised
    assert audit["final_tokens"] > 0 and audit["masked_tool_tokens"] > 0
