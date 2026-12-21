#!/usr/bin/env python3
"""Offline, reviewed four-tool SFT. Preflight never loads weights or uses HTTP.

The export directory must contain manifest.json, train.sft.jsonl,
dev.sft.jsonl, runtime_config.json and source_plan.json. No sealed test file
is opened. This entry point intentionally does not alter historical training.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

TOOL_NAMES = ("search_docs", "read_document", "search_web", "read_web")


def now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key: " + key)
        result[key] = value
    return result


def parse_json(text):
    def reject(value):
        raise ValueError("Nonfinite JSON value: " + value)
    return json.loads(text, object_pairs_hook=_object, parse_constant=reject)


def read_json(path):
    return parse_json(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def string_set(value, name, *, allow_empty=False):
    if (not isinstance(value, list) or (not value and not allow_empty)
            or any(not isinstance(item, str) or not item.strip() for item in value)
            or len(value) != len(set(value))):
        raise ValueError(name + " must be a unique list of nonempty strings")
    return set(value)


def _check_hash(path, expected):
    if (not isinstance(expected, str) or len(expected) != 64
            or any(c not in "0123456789abcdef" for c in expected)
            or sha256(path) != expected):
        raise ValueError("Frozen input hash mismatch: " + str(path))


def load_export(manifest_path):
    """Validate approval, hashes, source split and rows before tokenizer work."""
    from techrag.adaptive_protocol import validate_protocol_version
    from techrag.retrieval_v2 import validate_local_tool_catalog
    manifest_path = Path(manifest_path).resolve()
    directory = manifest_path.parent
    manifest = read_json(manifest_path)
    if manifest.get("schema") == "adaptive-expert-reviewed-export-v1":
        from techrag.adaptive_expert_export import load_reviewed_expert
        return load_reviewed_expert(manifest_path)
    if manifest.get("status") != "reviewed_ready":
        raise ValueError("Export is not reviewed_ready")
    if manifest.get("training_scope") not in {"protocol_pilot", "main_sft"}:
        raise ValueError("Explicit protocol_pilot or main_sft training_scope required")
    if type(manifest.get("main_training_eligible")) is not bool:
        raise ValueError("Explicit main_training_eligible boolean required")
    deficits = manifest.get("quota_deficits")
    if (not isinstance(deficits, dict) or set(deficits) != {"train", "dev"}
            or any(not isinstance(value, dict) for value in deficits.values())):
        raise ValueError("Explicit train/dev quota_deficits required")
    for value in deficits.values():
        if any(type(count) is not int or count <= 0 for count in value.values()):
            raise ValueError("Invalid quota_deficits")
    if manifest["main_training_eligible"] and (manifest["training_scope"] != "main_sft" or any(deficits.values())):
        raise ValueError("Pilot or deficient exports cannot be eligible for main training")
    files = manifest.get("files", {})
    if not isinstance(files, dict) or set(files) != {"train.sft.jsonl", "dev.sft.jsonl"}:
        raise ValueError("Export files must name only train.sft.jsonl and dev.sft.jsonl")
    for name, expected in files.items():
        _check_hash(directory / name, expected)
    _check_hash(directory / "runtime_config.json", manifest.get("runtime_sha256"))
    _check_hash(directory / "source_plan.json", manifest.get("source_plan_sha256"))
    runtime = read_json(directory / "runtime_config.json")
    validate_protocol_version(runtime.get("protocol_version", "v1"))
    validate_local_tool_catalog(runtime.get("local_tool_catalog", "none"))
    plan = read_json(directory / "source_plan.json")
    indices = manifest.get("index_sha256")
    if not isinstance(indices, dict) or set(indices) != {"train", "dev"}:
        raise ValueError("Both frozen index_sha256 entries are required")
    for split in ("train", "dev"):
        path = resolve(runtime.get("dev_index_dir", runtime["index_dir"]) if split == "dev" else runtime["index_dir"])
        if not isinstance(indices[split], dict) or set(indices[split]) != {"chunks.jsonl", "manifest.json"}:
            raise ValueError("Index hashes must bind chunks.jsonl and manifest.json")
        for name, expected in indices[split].items():
            _check_hash(path / name, expected)
    review = manifest.get("review_summary")
    if (not isinstance(review, dict) or review.get("approved") is not True
            or type(review.get("fixture_count")) is not int or review["fixture_count"] != 0
            or type(review.get("rejected_count")) is not int or review["rejected_count"] < 0
            or not isinstance(review.get("review_method"), str) or not review["review_method"].strip()):
        raise ValueError("Missing approved non-fixture review_summary")
    string_set(review.get("reviewer_ids"), "reviewer_ids")
    if plan.get("frozen") is not True:
        raise ValueError("Source plan must be frozen")
    excluded_groups = string_set(plan.get("excluded_groups"), "excluded_groups", allow_empty=True)
    excluded_facts = string_set(plan.get("excluded_fact_families"), "excluded_fact_families", allow_empty=True)
    declarations = {}
    rows = {}
    seen_ids, seen_questions = set(), set()
    for split in ("train", "dev"):
        scope = plan.get(split, {})
        declarations[split] = {
            "groups": string_set(scope.get("source_groups"), split + " source_groups"),
            "facts": string_set(scope.get("fact_families"), split + " fact_families"),
        }
        if declarations[split]["groups"] & excluded_groups or declarations[split]["facts"] & excluded_facts:
            raise ValueError("Source plan includes excluded holdout or diagnostic families")
        rows[split] = [parse_json(line) for line in (directory / (split + ".sft.jsonl")).read_text().splitlines()
                       if line.strip()]
        if not rows[split] or type(review.get(split + "_count")) is not int or review[split + "_count"] != len(rows[split]):
            raise ValueError("Review count mismatch or empty split: " + split)
        for row in rows[split]:
            if not isinstance(row, dict):
                raise ValueError("Training rows must be objects")
            if row.get("split") != split:
                raise ValueError("Wrong split or test row in " + split)
            if row.get("reviewed") is not True or row.get("training_eligible") is not True:
                raise ValueError("Unreviewed or ineligible row")
            if any(row.get(field) for field in ("synthetic", "fixture", "is_fixture", "synthetic_fixture")):
                raise ValueError("Fixtures cannot enter adaptive SFT")
            if row.get("source_type") == "synthetic_fixture" or "fixture" in str(row.get("trajectory_source", "")).lower():
                raise ValueError("Fixtures cannot enter adaptive SFT")
            provenance = row.get("review_provenance")
            if not isinstance(provenance, dict) or provenance.get("status") != "approved" or len(provenance) < 2:
                raise ValueError("Missing approved review_provenance")
            for field in ("id", "question", "fact_family"):
                if not isinstance(row.get(field), str) or not row[field].strip():
                    raise ValueError("Missing row " + field)
            question_signature = " ".join(row["question"].split()).casefold()
            if row["id"] in seen_ids or question_signature in seen_questions:
                raise ValueError("Duplicate row id or question across export")
            seen_ids.add(row["id"])
            seen_questions.add(question_signature)
            groups = string_set(row.get("source_groups"), "row source_groups")
            if not groups <= declarations[split]["groups"] or row["fact_family"] not in declarations[split]["facts"]:
                raise ValueError("Row source or fact absent from frozen split")
    if (declarations["train"]["groups"] & declarations["dev"]["groups"]
            or declarations["train"]["facts"] & declarations["dev"]["facts"]):
        raise ValueError("Training and development source/fact families overlap")
    return manifest, runtime, plan, rows


def load_tokenizer(model_path):
    """Use the exact runtime Qwen template with local-only tokenizer files."""
    from transformers import AutoTokenizer
    from techrag.chat_template_constants import qwen3_constants
    qwen3_schema, qwen3_training_chat_template = qwen3_constants()
    path = resolve(model_path)
    if not path.is_dir():
        raise ValueError("A local Qwen3 model directory is required")
    tokenizer = AutoTokenizer.from_pretrained(str(path), padding_side="left", local_files_only=True)
    for marker in ("<|im_start|>", "<|im_end|>"):
        if tokenizer.convert_tokens_to_ids(marker) in (None, tokenizer.unk_token_id):
            raise ValueError("Qwen3 tokenizer required")
    tokenizer.chat_template = qwen3_training_chat_template
    tokenizer.response_schema = qwen3_schema
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def make_schema_factory(runtime, tokenizer, split="train"):
    from transformers.utils import get_json_schema
    from techrag.retrieval_v2 import RetrieverV2, make_tools, validate_local_tool_catalog
    from techrag.web_tools import WebTools, extract_question_urls
    catalog = validate_local_tool_catalog(runtime.get("local_tool_catalog", "none"))
    # Sparse-only construction cannot download embedding/reranking weights.
    settings = runtime["retrieval"]
    if settings.get("mode") != "sparse" or settings.get("reranker_model"):
        raise ValueError("Offline adaptive SFT currently requires sparse retrieval without a reranker")
    count_tokens = lambda text: len(tokenizer.encode(text, add_special_tokens=False))
    if split not in {"train", "dev"}:
        raise ValueError("Only train/dev index construction is allowed")
    index_dir = runtime.get("dev_index_dir", runtime["index_dir"]) if split == "dev" else runtime["index_dir"]
    retriever = RetrieverV2(resolve(index_dir), settings, count_tokens=count_tokens)

    def schemas(question):
        urls = extract_question_urls(question) if runtime["web"].get("allow_question_urls") is True else ()
        web = WebTools(runtime["web"], count_tokens=count_tokens, question_urls=urls)
        tools = make_tools(retriever, catalog=catalog) + web.make_tools()
        result = [get_json_schema(tool) for tool in tools]
        if tuple(item["function"]["name"] for item in result) != TOOL_NAMES:
            raise ValueError("Runtime must expose exactly the four adaptive tools")
        return result
    return schemas, retriever.manifest


def validate_messages(row, schemas, *, protocol_version="v1"):
    from techrag.adaptive_protocol import initial_messages, validate_final, validate_protocol_version
    # The trusted runtime selects the protocol; row metadata cannot select it.
    version = validate_protocol_version(protocol_version)
    if "protocol_version" in row and row["protocol_version"] != version:
        raise ValueError("Row protocol_version differs from runtime protocol_version")
    messages = row.get("messages")
    if (not isinstance(messages, list) or len(messages) < 3
            or messages[:2] != initial_messages(row["question"], protocol_version=version)):
        raise ValueError("Exact adaptive SYSTEM and original question required")
    if row.get("tools") != schemas:
        raise ValueError("Stored tool schema differs from runtime four-tool schema")
    if "sft_loss_start_message" in row:
        # This export supervises complete demonstrations, not repair prefixes.
        raise ValueError("Adaptive complete trajectories cannot override the loss boundary")
    mapping = {item["function"]["name"]: item["function"]["parameters"] for item in schemas}
    pending = []
    observed_ids = set()
    for position, message in enumerate(messages[2:], start=2):
        if not isinstance(message, dict):
            raise ValueError("Malformed message")
        role = message.get("role")
        if pending:
            if role != "tool" or message.get("name") != pending.pop(0):
                raise ValueError("Tool observations must match pending calls in order")
            if not isinstance(message.get("content"), str):
                raise ValueError("Tool content must be JSON text")
            payload = parse_json(message["content"])
            if not isinstance(payload, dict):
                raise ValueError("Tool payload must be a JSON object")
            for doc in payload.get("documents", []):
                if not isinstance(doc, dict) or not isinstance(doc.get("chunk_id"), str) or not isinstance(doc.get("text"), str):
                    raise ValueError("Invalid observed document")
                observed_ids.add(doc["chunk_id"])
            continue
        if role != "assistant":
            raise ValueError("Unexpected non-assistant message or orphan tool output")
        if not isinstance(message.get("content"), str):
            raise ValueError("Assistant content must be a string")
        calls = message.get("tool_calls") or []
        if not calls:
            if position != len(messages) - 1:
                raise ValueError("An answer cannot precede further observations")
            continue
        if not isinstance(calls, list):
            raise ValueError("tool_calls must be a list")
        for call in calls:
            if not isinstance(call, dict) or call.get("type") != "function":
                raise ValueError("Invalid function call")
            function = call.get("function", {})
            name, arguments = function.get("name"), function.get("arguments")
            if name not in mapping or not isinstance(arguments, dict):
                raise ValueError("Unknown tool or malformed arguments")
            schema = mapping[name]
            if (not set(schema.get("required", [])) <= set(arguments)
                    or not set(arguments) <= set(schema["properties"])
                    or any(not isinstance(value, str) for value in arguments.values())):
                raise ValueError("Invalid tool arguments")
            if name == "read_document" and arguments.get("chunk_id") not in observed_ids:
                raise ValueError("read_document references unobserved chunk")
            pending.append(name)
    if pending:
        raise ValueError("Unanswered tool call")
    check = validate_final(messages)
    if not check["valid"]:
        raise ValueError("Invalid adaptive final: " + ",".join(check["errors"]))


def encode_checked(row, tokenizer, schemas, max_length, *, protocol_version="v1"):
    from techrag.training import encode_trajectory
    validate_messages(row, schemas, protocol_version=protocol_version)
    encoded = encode_trajectory(row, tokenizer, schemas, max_length)
    if encoded is None:
        raise ValueError("Overlength trajectory; refusing truncation or silent dropping: " + row["id"])
    # Independently verify every message boundary, not merely a decoded substring.
    kwargs = dict(tools=schemas, tokenize=True, enable_thinking=False, return_dict=False)
    ids, labels = encoded["input_ids"], encoded["labels"]
    expected = [-100] * len(ids)
    tool_tokens = final_tokens = assistant_tokens = 0
    for index, message in enumerate(row["messages"]):
        before = tokenizer.apply_chat_template(row["messages"][:index], **kwargs) if index else []
        through = tokenizer.apply_chat_template(row["messages"][:index + 1], **kwargs)
        if message["role"] == "assistant":
            prompt = tokenizer.apply_chat_template(row["messages"][:index], add_generation_prompt=True, **kwargs)
            if ids[:len(prompt)] != prompt or ids[:len(through)] != through:
                raise ValueError("Tokenizer changed assistant prefix")
            expected[len(prompt):len(through)] = ids[len(prompt):len(through)]
            count = len(through) - len(prompt)
            assistant_tokens += count
            if index == len(row["messages"]) - 1:
                final_tokens = count
        elif message["role"] == "tool":
            if any(label != -100 for label in labels[len(before):len(through)]):
                raise ValueError("Tool observation was incorrectly supervised")
            tool_tokens += len(through) - len(before)
    if labels != expected or final_tokens <= 0:
        raise ValueError("Assistant/final supervision mask mismatch")
    return encoded, {"id": row["id"], "input_tokens": len(ids), "assistant_tokens": assistant_tokens,
                     "final_tokens": final_tokens, "masked_tool_tokens": tool_tokens}


def validate_training_config(config):
    if not isinstance(config.get("seed"), int) or isinstance(config["seed"], bool):
        raise ValueError("Explicit integer seed required")
    settings = dict(config.get("sft", {}))
    required = {"num_train_epochs", "learning_rate", "per_device_train_batch_size",
                "gradient_accumulation_steps", "max_length", "warmup_steps", "save_steps", "logging_steps"}
    if not required <= set(settings):
        raise ValueError("Explicit SFT epochs, LR, batch, length, warmup/save/logging steps required")
    if settings.get("warmup_ratio") not in (None, 0):
        raise ValueError("Use explicit warmup_steps, not warmup_ratio")
    if settings.get("max_steps", -1) != -1:
        raise ValueError("Epoch budget cannot be silently overridden by max_steps")
    for key in required - {"learning_rate", "num_train_epochs"}:
        if type(settings[key]) is not int or settings[key] < (0 if key == "warmup_steps" else 1):
            raise ValueError("Invalid SFT setting: " + key)
    for key in ("learning_rate", "num_train_epochs"):
        value = settings[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError("Invalid SFT setting: " + key)
    if not isinstance(config.get("lora"), dict) or not config["lora"]:
        raise ValueError("Explicit LoRA configuration required")
    return settings


def preflight(manifest_path, config_path):
    from techrag.adaptive_protocol import validate_protocol_version
    manifest, runtime, plan, rows = load_export(manifest_path)
    protocol_version = validate_protocol_version(runtime.get("protocol_version", "v1"))
    config = read_json(config_path)
    settings = validate_training_config(config)
    if resolve(config["model"]).resolve() != resolve(runtime["model"]).resolve():
        raise ValueError("Training model must match runtime tokenizer/model")
    tokenizer = load_tokenizer(config["model"])
    encoded, audit, index_manifest = {}, {}, {}
    for split in ("train", "dev"):
        schemas_for, index_manifest[split] = make_schema_factory(runtime, tokenizer, split)
        encoded[split], audit[split] = [], []
        for row in rows[split]:
            item, check = encode_checked(row, tokenizer, schemas_for(row["question"]), settings["max_length"],
                                         protocol_version=protocol_version)
            encoded[split].append(item)
            audit[split].append(check)
    summary = {"status": "passed_offline_preflight", "protocol_version": protocol_version,
               "manifest_sha256": sha256(manifest_path),
               "training_config_sha256": sha256(config_path), "data_sha256": manifest["files"],
               "runtime_sha256": manifest["runtime_sha256"], "source_plan_sha256": manifest["source_plan_sha256"],
               "index_sha256": manifest["index_sha256"],
               "counts": {key: len(value) for key, value in rows.items()},
               "tokens": {key: {"input_tokens": sum(x["input_tokens"] for x in value),
                                 "assistant_tokens": sum(x["assistant_tokens"] for x in value),
                                 "max_input_tokens": max((x["input_tokens"] for x in value), default=0)} for key, value in audit.items()},
               "tools": list(TOOL_NAMES), "mask_verified": True, "dropped_rows": 0,
               "http_requests": 0, "model_generations": 0, "optimizer_updates": 0,
               "sealed_test_opened": False, "semantic_review_scope": manifest["review_summary"]}
    summary.update(training_scope=manifest["training_scope"],
                   main_training_eligible=manifest["main_training_eligible"],
                   quota_deficits=manifest["quota_deficits"])
    return {"summary": summary, "config": config, "runtime": runtime, "rows": rows,
            "encoded": encoded, "audit": audit, "tokenizer": tokenizer, "index_manifest": index_manifest}


def load_verified_adapter(model, adapter):
    import torch
    from peft import PeftModel
    from peft.utils.save_and_load import get_peft_model_state_dict
    from safetensors.torch import load_file
    adapter = resolve(adapter)
    path = adapter / "adapter_model.safetensors"
    expected_sha = sha256(path)
    model = PeftModel.from_pretrained(model, str(adapter), torch_device="cpu", is_trainable=True)
    expected = load_file(str(path), device="cpu")
    actual = get_peft_model_state_dict(model)
    if len(expected) != 504 or set(expected) != set(actual):
        raise ValueError("Expected exactly 504 Qwen3-8B adapter tensors")
    for key, value in expected.items():
        observed = actual[key].detach().cpu()
        if (value.dtype != torch.float32 or observed.dtype != torch.float32
                or not torch.isfinite(observed).all() or not torch.equal(value, observed)):
            raise ValueError("Adapter source tensor mismatch: " + key)
    if sha256(path) != expected_sha:
        raise ValueError("Adapter changed while loading")
    return model, {"path": str(adapter), "sha256": expected_sha, "exact_fp32_tensors": 504}


def require_main_training(summary):
    if (summary.get("training_scope") != "main_sft" or summary.get("main_training_eligible") is not True
            or summary.get("quota_deficits") != {"train": {}, "dev": {}}):
        raise ValueError("Protocol pilot or quota-deficient export is preflight-only; main SFT is not eligible")


def train(bundle, manifest_path, config_path, output, adapter=None):
    require_main_training(bundle["summary"])
    import torch
    from accelerate import PartialState
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, Trainer, TrainingArguments, set_seed
    from techrag.training import SFTCollator
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 CUDA GPU required; CPU training is not supported")
    state = PartialState()
    output = resolve(output)
    if state.is_main_process:
        output.mkdir(parents=True, exist_ok=False)
    state.wait_for_everyone()
    config = bundle["config"]
    settings = validate_training_config(config)
    settings.pop("max_length")
    settings.pop("warmup_ratio", None)
    settings.pop("max_steps", None)
    # Explicit steps avoid the historical Transformers warmup_ratio interaction.
    protected = {"output_dir", "bf16", "report_to", "logging_dir", "eval_strategy", "eval_steps",
                 "per_device_eval_batch_size", "remove_unused_columns", "seed", "warmup_ratio"}
    if protected & settings.keys():
        raise ValueError("Protected Trainer settings cannot be overridden")
    effective_batch = settings["per_device_train_batch_size"] * settings["gradient_accumulation_steps"] * state.num_processes
    steps_per_epoch = math.ceil(math.ceil(len(bundle["rows"]["train"]) / state.num_processes)
                                / settings["per_device_train_batch_size"] / settings["gradient_accumulation_steps"])
    started = {"status": "started", "started_at": now(), "preflight": bundle["summary"],
               "initialization": "continued_adapter" if adapter else "fresh_lora",
               "starting_adapter": str(resolve(adapter)) if adapter else None,
               "model": str(resolve(config["model"])), "config": config,
               "world_size": state.num_processes, "effective_batch_size": effective_batch,
               "expected_optimizer_steps": math.ceil(steps_per_epoch * settings["num_train_epochs"]),
               "source_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in (
                   ROOT / "scripts/train_adaptive_sft.py", ROOT / "src/techrag/training.py",
                   ROOT / "src/techrag/adaptive_protocol.py", ROOT / "src/techrag/retrieval_v2.py",
                   ROOT / "src/techrag/web_tools.py")}, "optimizer_updates": 0}
    if state.is_main_process:
        write_json(output / "started.json", started)
        write_json(output / "preflight.json", bundle["summary"])
        write_json(output / "token_audit.json", bundle["audit"])
    try:
        # Detect modified data/config between preflight and the actual launch.
        if sha256(manifest_path) != bundle["summary"]["manifest_sha256"] or sha256(config_path) != bundle["summary"]["training_config_sha256"]:
            raise ValueError("Training inputs changed after preflight")
        load_export(manifest_path)
        set_seed(config["seed"])
        model = AutoModelForCausalLM.from_pretrained(str(resolve(config["model"])), dtype=torch.bfloat16,
                                                    local_files_only=True)
        model.config.use_cache = False
        if adapter:
            model, identity = load_verified_adapter(model, adapter)
        else:
            model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", **config["lora"]))
            identity = {"path": None, "initialization": "fresh_lora", "source_adapter_loaded": False}
        if state.is_main_process:
            # Hash every base weight/tokenizer file before the first optimizer update.
            identity["base_files_sha256"] = {p.name: sha256(p) for p in sorted(resolve(config["model"]).iterdir()) if p.is_file()}
            write_json(output / "model_identity.json", identity)
        state.wait_for_everyone()
        args = TrainingArguments(output_dir=str(output / "sft"), bf16=True,
            gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
            seed=config["seed"], report_to=["tensorboard"], logging_dir=str(output / "tensorboard"),
            save_total_limit=2, ddp_find_unused_parameters=False, remove_unused_columns=False,
            warmup_ratio=None, max_grad_norm=1.0, eval_strategy="steps", eval_steps=settings["save_steps"],
            per_device_eval_batch_size=1, **settings)
        trainer = Trainer(model=model, args=args,
            train_dataset=Dataset.from_list(bundle["encoded"]["train"]),
            eval_dataset=Dataset.from_list(bundle["encoded"]["dev"]),
            processing_class=bundle["tokenizer"], data_collator=SFTCollator(bundle["tokenizer"].pad_token_id))
        result = trainer.train()
        trainer.save_model(str(output / "sft"))
        if state.is_main_process:
            bundle["tokenizer"].save_pretrained(output / "sft")
            write_json(output / "complete.json", {"status": "training_complete", "finished_at": now(),
                "global_step": trainer.state.global_step, "metrics": result.metrics,
                "adapter_sha256": sha256(output / "sft/adapter_model.safetensors"),
                "initialization": started["initialization"], "http_requests": 0, "sealed_test_opened": False})
    except Exception as exc:
        if state.is_main_process:
            write_json(output / "failed.json", {"status": "failed_no_automatic_retry", "finished_at": now(),
                "error_type": type(exc).__name__, "note": "Inspect local training log; no automatic restart."})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--config", required=True, help="Explicit training budget/LoRA config; runtime is frozen in export")
    parser.add_argument("--output")
    parser.add_argument("--adapter", help="Explicit continuation adapter; omitted means new LoRA on the base model")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if not args.preflight and not args.output:
        parser.error("Training requires a new --output directory")
    bundle = preflight(resolve(args.manifest), resolve(args.config))
    if args.preflight:
        print(json.dumps(bundle["summary"], ensure_ascii=False, indent=2))
        return
    train(bundle, resolve(args.manifest), resolve(args.config), args.output, args.adapter)


if __name__ == "__main__":
    main()
