from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os

from .data import assert_disjoint
from .io import digest, load_config, load_jsonl, resolve, write_json
from .protocol import initial_messages, setup_tokenizer
from .retrieval import Retriever, make_tools
from .rewards import make_reward


def check_reviewed(rows):
    for row in rows:
        if row.get("training_eligible") is False:
            raise ValueError(f"{row.get('id')}: candidate is explicitly ineligible for training")
        if not row.get("synthetic", False) and not row.get("reviewed", False):
            raise ValueError(f"{row.get('id')}: real training labels must be reviewed=true")


def build_grpo_dataset_rows(rows, use_v3):
    """Keep private reward metadata lossless and independent of Arrow inference."""
    if not use_v3:
        return [{**row, "prompt": initial_messages(row["question"])} for row in rows]
    from .reward_data import validate_reward_rows
    validate_reward_rows(rows)
    result = []
    for row in rows:
        encoded = {"id": row["id"], "question": row["question"],
                   "prompt": initial_messages(row["question"])}
        # Reviewed fields can contain heterogeneous nested structures (including
        # string/list missing_information). Arrow columns hold opaque JSON;
        # only the coordinated reward callback decodes them, never the policy.
        for field in ("v3_rubric", "v3_reference_evidence"):
            encoded[field] = json.dumps(row[field], ensure_ascii=False, allow_nan=False)
        for field in ("reference_calls", "reference_tokens"):
            value = row.get(field)
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                      or not math.isfinite(value) or value <= 0):
                raise ValueError("Reference budgets must be finite and positive")
            # Include both columns for every row so first-row inference cannot
            # silently discard a budget present only in a later row.
            encoded[field] = value
        result.append(encoded)
    return result


def encode_trajectory(row, tokenizer, tools, max_length):
    messages = row["messages"]
    # Corrective demonstrations retain the failed policy prefix as context only.
    # The boundary must point to an assistant turn, never to an observation or padding.
    loss_start = row.get("sft_loss_start_message", 0)
    if isinstance(loss_start, bool) or not isinstance(loss_start, int):
        raise ValueError("sft_loss_start_message must be an integer message index")
    if loss_start < 0 or loss_start >= len(messages) or messages[loss_start]["role"] != "assistant":
        if "sft_loss_start_message" in row:
            raise ValueError("sft_loss_start_message must point to an assistant message")
    kwargs = dict(tools=tools, tokenize=True, enable_thinking=False, return_dict=False)
    ids = tokenizer.apply_chat_template(messages, **kwargs)
    if len(ids) > max_length:
        return None  # Never silently truncate a trajectory's final answer.
    labels = [-100] * len(ids)
    for i, message in enumerate(messages):
        if message["role"] != "assistant" or i < loss_start:
            continue
        prefix = tokenizer.apply_chat_template(messages[:i], add_generation_prompt=True, **kwargs)
        through = tokenizer.apply_chat_template(messages[:i + 1], **kwargs)
        if ids[:len(prefix)] != prefix or ids[:len(through)] != through:
            raise ValueError("Non-prefix-preserving chat template; refusing incorrect SFT label masking")
        labels[len(prefix):len(through)] = ids[len(prefix):len(through)]
    if all(value == -100 for value in labels):
        raise ValueError("Trajectory has no assistant training tokens")
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels}


class SFTCollator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, features):
        import torch
        maximum = max(len(f["input_ids"]) for f in features)
        batch = {"input_ids": [], "attention_mask": [], "labels": []}
        for feature in features:
            pad = maximum - len(feature["input_ids"])
            for key, fill in (("input_ids", self.pad_id), ("attention_mask", 0), ("labels", -100)):
                batch[key].append(feature[key] + [fill] * pad)
        return {key: torch.tensor(value, dtype=torch.long) for key, value in batch.items()}


def save_metadata(path, config, train_rows, eval_rows, stage, index_manifest):
    versions = {}
    for package in ("torch", "transformers", "trl", "peft", "accelerate", "datasets"):
        versions[package] = importlib.metadata.version(package)
    write_json(resolve(path) / "run_metadata.json", {"stage": stage, "config": config,
               "versions": versions, "train_sha256": digest(train_rows), "dev_sha256": digest(eval_rows),
               "corpus": index_manifest, "world_size": int(os.environ.get("WORLD_SIZE", "1")),
               "synthetic_only": all(row.get("synthetic", False) for row in train_rows)})


def train(stage, config_path, train_path, dev_path, output, adapter=None, resume=None, reward_variant=None):
    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, Trainer, TrainingArguments, set_seed
    config = load_config(config_path)
    if reward_variant:
        config["reward"]["variant"] = reward_variant
    use_v3 = stage == "grpo" and config["reward"].get("variant") == "grounded_v3"
    if not torch.cuda.is_available():
        raise RuntimeError("Training is intended for AutoDL CUDA GPUs. No CPU training is started.")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The provided training configuration requires bf16-capable GPUs")
    set_seed(config["seed"])
    train_rows, dev_rows = load_jsonl(train_path), load_jsonl(dev_path)
    if not train_rows or not dev_rows:
        raise ValueError("Both nonempty training and development data are required")
    if any(row.get("split") == "test" for row in train_rows + dev_rows):
        raise ValueError("Test rows cannot be used for training or model selection")
    assert_disjoint(train_rows, dev_rows)
    check_reviewed(train_rows + dev_rows)
    if use_v3:
        from .reward_data import validate_reward_rows
        validate_reward_rows(train_rows + dev_rows)
    tokenizer = setup_tokenizer(config["model"])
    retrieval = Retriever(config["index_dir"], config["retrieval"],
                          count_tokens=lambda text: len(tokenizer.encode(text, add_special_tokens=False)))
    tools = make_tools(retrieval)
    if use_v3:
        # The judge sees private reference evidence; the policy sees only its question.
        # Development references may belong to a separate dev index and are not
        # required in the training-only tool corpus.
        for row in train_rows:
            for document in row["v3_reference_evidence"]:
                actual = retrieval.by_id.get(document["chunk_id"])
                if actual is None or actual["text"] != document["text"]:
                    raise ValueError("Training reward evidence is absent from or differs from the tool corpus")
    else:
        from .corpus import validate_qa
        validate_qa(train_rows + dev_rows, retrieval.chunks)
    model = AutoModelForCausalLM.from_pretrained(config["model"], dtype=torch.bfloat16)
    model.config.use_cache = False
    lora = LoraConfig(task_type="CAUSAL_LM", **config["lora"])
    if adapter:
        model = PeftModel.from_pretrained(model, str(resolve(adapter)), is_trainable=True)
    output = str(resolve(output))
    common = dict(output_dir=output, bf16=True, gradient_checkpointing=True,
                  gradient_checkpointing_kwargs={"use_reentrant": False}, seed=config["seed"],
                  report_to=config.get("report_to", "none"), save_total_limit=2, ddp_find_unused_parameters=False,
                  remove_unused_columns=False, warmup_ratio=0.05, max_grad_norm=1.0)
    if config.get("logging_dir"):
        common["logging_dir"] = str(resolve(config["logging_dir"]))
    if stage == "sft":
        if not adapter:
            model = get_peft_model(model, lora)
        settings = dict(config["sft"])
        max_length = settings.pop("max_length")
        encoded = []
        counts = []
        for rows in (train_rows, dev_rows):
            processed = [encode_trajectory(row, tokenizer, tools, max_length) for row in rows]
            kept = [row for row in processed if row is not None]
            if not kept:
                raise ValueError("All SFT trajectories exceeded max_length")
            counts.append({"input": len(rows), "kept": len(kept), "dropped_overlength": len(rows) - len(kept)})
            encoded.append(Dataset.from_list(kept))
        args = TrainingArguments(**common, **settings, eval_strategy="steps", eval_steps=settings["save_steps"],
                                 per_device_eval_batch_size=1)
        trainer = Trainer(model=model, args=args, train_dataset=encoded[0], eval_dataset=encoded[1],
                          processing_class=tokenizer, data_collator=SFTCollator(tokenizer.pad_token_id))
        if trainer.is_world_process_zero():
            write_json(resolve(output) / "sft_preprocessing.json", {"train": counts[0], "dev": counts[1]})
    elif stage == "grpo":
        from trl import GRPOConfig, GRPOTrainer
        if not adapter:
            raise ValueError("GRPO requires --adapter pointing to the SFT adapter, to keep the experiment explicit")
        settings = dict(config["grpo"])
        batch = settings["per_device_train_batch_size"] * settings["steps_per_generation"] * int(os.environ.get("WORLD_SIZE", "1"))
        if settings["num_generations"] < 2 or batch % settings["num_generations"]:
            raise ValueError("Global generation batch must be divisible by num_generations >= 2")
        if use_v3:
            if settings.get("scale_rewards", "none") != "none":
                raise ValueError("grounded_v3 requires scale_rewards=none")
            if settings.get("multi_objective_aggregation", "sum_then_normalize") != "sum_then_normalize":
                raise ValueError("grounded_v3 requires sum_then_normalize aggregation")
            settings["scale_rewards"] = "none"
            settings["multi_objective_aggregation"] = "sum_then_normalize"
        args = GRPOConfig(**common, **settings, use_vllm=False, loss_type="grpo", num_iterations=1,
                          chat_template_kwargs={"enable_thinking": False}, mask_truncated_completions=True)
        dataset = Dataset.from_list(build_grpo_dataset_rows(train_rows, use_v3))
        if use_v3:
            from .reward_v3_bridge import trainer_class
            from .online_reward_review import OnlineReviewProvider

            # Construction is lazy so initialization failures are coordinated by
            # the reward callback; other ranks never create clients or read keys.
            provider_instance = None

            def provider(packets):
                nonlocal provider_instance
                if provider_instance is None:
                    provider_instance = OnlineReviewProvider.from_config(
                        config["reward"]["semantic_review"], resolve(output))
                return provider_instance(packets)

            def grounded_v3_reward(**kwargs):
                raise RuntimeError("grounded_v3 must be evaluated through its full-cohort trainer")

            trainer = trainer_class()(
                model=model, args=args, train_dataset=dataset, processing_class=tokenizer,
                tools=tools, reward_funcs=grounded_v3_reward, review_provider=provider,
                run_id=config["reward"].get("run_id") or digest({
                    "output": output, "config": config, "train": train_rows,
                }),
                efficiency_weight=config["reward"].get("efficiency_weight", 0.0),
                reward_log_dir=output,
            )
        else:
            trainer = GRPOTrainer(model=model, args=args, train_dataset=dataset, processing_class=tokenizer,
                                  tools=tools, reward_funcs=make_reward(config["reward"]))
        # Native TRL tool calling constructs tool_mask; external observation tokens are excluded from policy loss.
        # For a loaded PEFT adapter with beta > 0, pinned TRL creates a frozen reference adapter from the SFT weights.
    else:
        raise ValueError("Unknown training stage")
    if trainer.is_world_process_zero():
        save_metadata(output, config, train_rows, dev_rows, stage, retrieval.manifest)
    trainer.train(resume_from_checkpoint=str(resolve(resume)) if resume else None)
    trainer.save_model(output)
    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(output)
        write_json(resolve(output) / "training_complete.json", {"global_step": trainer.state.global_step})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["sft", "grpo"])
    parser.add_argument("--config", default="configs/base.json")
    parser.add_argument("--train", required=True)
    parser.add_argument("--dev", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--adapter")
    parser.add_argument("--resume")
    parser.add_argument("--reward-variant", choices=["answer_only", "evidence", "evidence_gated", "evidence_unconditional", "grounded_v3"])
    args = parser.parse_args()
    train(args.stage, args.config, args.train, args.dev, args.output, args.adapter, args.resume, args.reward_variant)


if __name__ == "__main__":
    main()
