"""Offline export gates and exact real-tokenizer supervision; never train a model."""
import copy
import importlib.util
import json
from pathlib import Path
import socket

import pytest

from techrag.adaptive_protocol import initial_messages
from techrag.io import digest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("adaptive_sft_entry", ROOT / "scripts/train_adaptive_sft.py")
entry = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(entry)


@pytest.fixture(autouse=True)
def prohibit_network(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Network access forbidden in offline SFT tests")
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)


class Tokenizer:
    pad_token_id = 0

    def encode(self, text, **kwargs):
        return list(text.encode())

    def apply_chat_template(self, messages, add_generation_prompt=False, **kwargs):
        text = "".join("<" + m["role"] + ">" + m.get("content", "")
                       + (json.dumps(m["tool_calls"]) if m.get("tool_calls") else "") + "|" for m in messages)
        if add_generation_prompt:
            text += "<assistant>"
        return list(text.encode())


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False) + "\n")


def dump_rows(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


@pytest.fixture
def package(tmp_path):
    index = tmp_path / "index"
    index.mkdir()
    chunks = [{"chunk_id": "local:1", "doc_id": "doc", "text": "A local observed source body.",
               "title": "Guide", "product": "project", "version": "1.0", "group": "train-source"}]
    dump_rows(index / "chunks.jsonl", chunks)
    write(index / "manifest.json", {"corpus_sha256": digest(chunks), "count": 1, "embedding_model": None})
    runtime = {"model": str(ROOT / "models/Qwen3-8B"), "index_dir": str(index),
        "retrieval": {"mode": "sparse", "candidate_k": 4, "top_k": 2, "token_budget": 1600,
                      "rrf_k": 60, "selector": "coverage", "coverage_weight": .35, "redundancy_weight": .25},
        "web": {"search_provider": "deepseek", "read_provider": "deepseek", "allowed_domains": ["docs.example.com"],
                "max_results": 4, "timeout_seconds": 10, "max_requests": 4, "max_download_bytes": 20000,
                "max_text_chars": 4000, "max_text_tokens": 1600, "allow_question_urls": True}}
    factory, _ = entry.make_schema_factory(runtime, Tokenizer())
    rows = {}
    for split in ("train", "dev"):
        question = "Clarify the missing private setting for " + split
        rows[split] = [{"id": split + "-1", "question": question, "split": split,
            "source_groups": [split + "-source"], "fact_family": split + "-fact",
            "messages": initial_messages(question) + [{"role": "assistant", "content": json.dumps(
                {"answer": "Which private setting and deployment do you mean?", "abstain": True, "citations": []})}],
            "tools": factory(question), "reviewed": True, "training_eligible": True,
            "review_provenance": {"status": "approved", "reviewer": "offline-unit-test"}}]
    plan = {"frozen": True, "excluded_groups": ["sealed-source"], "excluded_fact_families": ["sealed-fact"],
            **{split: {"source_groups": [split + "-source"], "fact_families": [split + "-fact"]} for split in rows}}
    config = {"model": runtime["model"], "seed": 42,
        "lora": {"r": 16, "lora_alpha": 32, "target_modules": "all-linear"},
        "sft": {"num_train_epochs": 2, "learning_rate": 1e-5, "per_device_train_batch_size": 1,
                "gradient_accumulation_steps": 4, "max_length": 16384, "warmup_steps": 10,
                "save_steps": 50, "logging_steps": 5}}
    obj = {"directory": tmp_path, "runtime": runtime, "plan": plan, "rows": rows, "config": config,
           "manifest": {"status": "reviewed_ready", "training_scope": "main_sft", "main_training_eligible": True,
                        "quota_deficits": {"train": {}, "dev": {}}, "review_summary": {"approved": True, "train_count": 1,
                        "dev_count": 1, "fixture_count": 0, "rejected_count": 0,
                        "review_method": "unit test fixture only", "reviewer_ids": ["unit-test"]}}}
    save_package(obj)
    return obj


def save_package(package):
    directory = package["directory"]
    for split, rows in package["rows"].items():
        dump_rows(directory / (split + ".sft.jsonl"), rows)
    write(directory / "runtime_config.json", package["runtime"])
    write(directory / "source_plan.json", package["plan"])
    write(directory / "training_config.json", package["config"])
    manifest = package["manifest"]
    manifest["files"] = {split + ".sft.jsonl": entry.sha256(directory / (split + ".sft.jsonl"))
                         for split in ("train", "dev")}
    manifest["runtime_sha256"] = entry.sha256(directory / "runtime_config.json")
    manifest["source_plan_sha256"] = entry.sha256(directory / "source_plan.json")
    manifest["index_sha256"] = {split: {name: entry.sha256(Path(package["runtime"].get("dev_index_dir", package["runtime"]["index_dir"])
                                  if split == "dev" else package["runtime"]["index_dir"]) / name)
                                  for name in ("chunks.jsonl", "manifest.json")} for split in ("train", "dev")}
    write(directory / "manifest.json", manifest)


def test_approved_export_preflight_never_opens_test_or_loads_weights(package, monkeypatch):
    monkeypatch.setattr(entry, "load_tokenizer", lambda _: Tokenizer())
    (package["directory"] / "sealed_test.jsonl").write_text("THIS IS NOT VALID JSON")
    result = entry.preflight(package["directory"] / "manifest.json", package["directory"] / "training_config.json")
    assert result["summary"]["counts"] == {"train": 1, "dev": 1}
    assert result["summary"]["mask_verified"] is True
    assert result["summary"]["http_requests"] == result["summary"]["optimizer_updates"] == 0
    assert result["summary"]["sealed_test_opened"] is False


@pytest.mark.parametrize("name", ["train.sft.jsonl", "dev.sft.jsonl", "runtime_config.json", "source_plan.json"])
def test_tampered_frozen_input_rejected(package, name):
    path = package["directory"] / name
    path.write_text(path.read_text() + " ")
    with pytest.raises(ValueError, match="hash mismatch"):
        entry.load_export(package["directory"] / "manifest.json")


@pytest.mark.parametrize("name", ["chunks.jsonl", "manifest.json"])
def test_replaced_index_is_rejected_even_with_frozen_runtime_path(package, name):
    path = Path(package["runtime"]["index_dir"]) / name
    path.write_text(path.read_text() + " ")
    with pytest.raises(ValueError, match="hash mismatch"):
        entry.load_export(package["directory"] / "manifest.json")


def test_dev_uses_its_separate_frozen_index(package, monkeypatch):
    index = package["directory"] / "dev-index"
    index.mkdir()
    chunks = [{"chunk_id": "dev:1", "doc_id": "devdoc", "text": "Development source body.",
               "title": "Dev guide", "product": "project", "version": "2.0", "group": "dev-source"}]
    dump_rows(index / "chunks.jsonl", chunks)
    write(index / "manifest.json", {"corpus_sha256": digest(chunks), "count": 1, "embedding_model": None})
    package["runtime"]["dev_index_dir"] = str(index)
    save_package(package)
    monkeypatch.setattr(entry, "load_tokenizer", lambda _: Tokenizer())
    result = entry.preflight(package["directory"] / "manifest.json", package["directory"] / "training_config.json")
    assert result["index_manifest"]["train"]["corpus_sha256"] != result["index_manifest"]["dev"]["corpus_sha256"]
    assert result["summary"]["counts"] == {"train": 1, "dev": 1}


@pytest.mark.parametrize("mutation,match", [
    (lambda p: p["manifest"].update(status="unreviewed"), "reviewed_ready"),
    (lambda p: p["manifest"]["review_summary"].update(approved=False), "review_summary"),
    (lambda p: p["manifest"]["review_summary"].update(train_count=2), "count mismatch"),
    (lambda p: p["manifest"]["review_summary"].update(fixture_count=1), "review_summary"),
    (lambda p: p["rows"]["train"][0].update(reviewed=False), "Unreviewed"),
    (lambda p: p["rows"]["train"][0].update(training_eligible=False), "ineligible"),
    (lambda p: p["rows"]["train"][0].update(review_provenance={}), "review_provenance"),
    (lambda p: p["rows"]["train"][0].update(fixture=True), "Fixtures"),
    (lambda p: p["rows"]["train"][0].update(synthetic=True), "Fixtures"),
    (lambda p: p["rows"]["train"][0].update(split="test"), "test row"),
    (lambda p: p["rows"]["train"][0].update(source_groups=["sealed-source"]), "frozen split"),
    (lambda p: p["rows"]["train"][0].update(fact_family="sealed-fact"), "frozen split"),
    (lambda p: p["plan"].update(frozen=False), "frozen"),
    (lambda p: p["plan"]["dev"]["source_groups"].append("train-source"), "overlap"),
    (lambda p: p["plan"]["dev"]["fact_families"].append("train-fact"), "overlap"),
    (lambda p: p["plan"]["train"]["source_groups"].append("sealed-source"), "excluded"),
    (lambda p: p["rows"]["dev"][0].update(id="train-1"), "Duplicate"),
    (lambda p: p["rows"]["dev"][0].update(question=p["rows"]["train"][0]["question"]), "Duplicate"),
])
def test_export_refuses_unreviewed_fixture_test_and_contamination(package, mutation, match):
    mutation(package)
    save_package(package)
    with pytest.raises(ValueError, match=match):
        entry.load_export(package["directory"] / "manifest.json")


@pytest.mark.parametrize("field", ["learning_rate", "num_train_epochs", "warmup_steps", "max_length"])
def test_training_budget_requires_explicit_values(package, field):
    del package["config"]["sft"][field]
    with pytest.raises(ValueError, match="Explicit SFT"):
        entry.validate_training_config(package["config"])


@pytest.mark.parametrize("change", [{"warmup_ratio": .05}, {"max_steps": 50}, {"learning_rate": float("nan")},
                                    {"warmup_steps": -1}, {"gradient_accumulation_steps": True}])
def test_budget_cannot_be_implicitly_overridden(package, change):
    package["config"]["sft"].update(change)
    with pytest.raises(ValueError):
        entry.validate_training_config(package["config"])


@pytest.mark.parametrize("mutation,match", [
    (lambda r: r["messages"][0].update(content="old fixed corpus SYSTEM"), "SYSTEM"),
    (lambda r: r["messages"][1].update(content="private gold added"), "original question"),
    (lambda r: r.update(tools=r["tools"][:2]), "schema"),
    (lambda r: r["tools"][2]["function"].update(description="invented tool"), "schema"),
    (lambda r: r.update(sft_loss_start_message=2), "loss boundary"),
    (lambda r: r["messages"][-1].update(content='{"answer":"a","abstain":false,"citations":[{"chunk_id":"fake","quote":"q"}]}'), "chunk_not_observed"),
])
def test_wrong_protocol_or_supervision_rejected(package, mutation, match):
    row = package["rows"]["train"][0]
    schemas = copy.deepcopy(row["tools"])
    mutation(row)
    with pytest.raises(ValueError, match=match):
        entry.encode_checked(row, Tokenizer(), schemas, 16384)


def tool_row(package, name="read_web"):
    row = copy.deepcopy(package["rows"]["train"][0])
    row["question"] = "Read https://docs.example.com/v1/page/ and state its rule."
    factory, _ = entry.make_schema_factory(package["runtime"], Tokenizer())
    row["tools"] = factory(row["question"])
    row["messages"] = initial_messages(row["question"]) + [
        {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {
            "name": name, "arguments": {"url": "https://docs.example.com/v1/page/"}}}]},
        {"role": "tool", "name": name, "content": json.dumps({"documents": [{
            "chunk_id": "web:doc:body", "text": "UNIQUE_TOOL_OBSERVATION. Use the declared version."}]})},
        {"role": "assistant", "content": json.dumps({"answer": "Use the declared version.", "abstain": False,
            "citations": [{"chunk_id": "web:doc:body", "quote": "Use the declared version."}]})}]
    return row


def test_question_url_changes_schema_without_network_or_key(package):
    factory, _ = entry.make_schema_factory(package["runtime"], Tokenizer())
    normal = factory("Explain a stable concept")
    explicit = factory("Read https://docs.example.com/v1/page/")
    assert normal != explicit
    assert "original question" in explicit[3]["function"]["description"]
    assert [x["function"]["name"] for x in explicit] == list(entry.TOOL_NAMES)


def test_overlength_rejected_and_tool_tokens_masked(package):
    row = tool_row(package)
    encoded, audit = entry.encode_checked(row, Tokenizer(), row["tools"], 16384)
    supervised = bytes(x for x in encoded["labels"] if x != -100).decode()
    assert "UNIQUE_TOOL_OBSERVATION" not in supervised
    assert "read_web" in supervised and "Use the declared version." in supervised
    assert audit["final_tokens"] > 0 and audit["masked_tool_tokens"] > 0
    with pytest.raises(ValueError, match="Overlength"):
        entry.encode_checked(row, Tokenizer(), row["tools"], 100)


@pytest.mark.parametrize("mutation,match", [
    (lambda r: r["messages"][2]["tool_calls"][0]["function"].update(name="invented_tool"), "Unknown tool"),
    (lambda r: r["messages"][2]["tool_calls"][0]["function"].update(arguments={"url": 4}), "Invalid tool arguments"),
    (lambda r: r["messages"][3].update(name="search_web"), "pending calls"),
    (lambda r: r["messages"].pop(2), "orphan tool"),
    (lambda r: r["messages"][2]["tool_calls"][0]["function"].update(name="read_document", arguments={"chunk_id": "invented"}), "unobserved chunk"),
])
def test_invalid_tool_sequence_or_arguments_rejected(package, mutation, match):
    row = tool_row(package)
    mutation(row)
    with pytest.raises(ValueError, match=match):
        entry.encode_checked(row, Tokenizer(), row["tools"], 16384)


@pytest.mark.skipif(not (ROOT / "models/Qwen3-8B/tokenizer.json").exists(), reason="Local Qwen tokenizer unavailable")
def test_real_qwen_tokenizer_keeps_action_and_final_but_masks_observation(package):
    tokenizer = entry.load_tokenizer(package["runtime"]["model"])
    row = tool_row(package)
    factory, _ = entry.make_schema_factory(package["runtime"], tokenizer)
    encoded, audit = entry.encode_checked(row, tokenizer, factory(row["question"]), 8192)
    text = tokenizer.decode([x for x in encoded["labels"] if x != -100])
    assert "read_web" in text and '"abstain": false' in text
    assert "UNIQUE_TOOL_OBSERVATION" not in text
    assert audit["final_tokens"] > 0 and audit["masked_tool_tokens"] > 0


def test_duplicate_json_keys_rejected():
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        entry.parse_json('{"reviewed":false,"reviewed":true}')


def test_protocol_pilot_preflight_allowed_but_training_blocked_before_gpu(package, monkeypatch):
    package["manifest"].update(training_scope="protocol_pilot", main_training_eligible=False)
    save_package(package)
    monkeypatch.setattr(entry, "load_tokenizer", lambda _: Tokenizer())
    result = entry.preflight(package["directory"] / "manifest.json", package["directory"] / "training_config.json")
    assert result["summary"]["mask_verified"] is True
    with pytest.raises(ValueError, match="preflight-only"):
        entry.train(result, None, None, package["directory"] / "must-not-exist")
    assert not (package["directory"] / "must-not-exist").exists()


def test_missing_quota_cannot_claim_main_training_eligibility(package):
    package["manifest"]["quota_deficits"]["train"] = {"web": 2}
    save_package(package)
    with pytest.raises(ValueError, match="deficient exports"):
        entry.load_export(package["directory"] / "manifest.json")
    package["manifest"]["main_training_eligible"] = False
    save_package(package)
    entry.load_export(package["directory"] / "manifest.json")
    with pytest.raises(ValueError, match="preflight-only"):
        entry.require_main_training(package["manifest"])
