"""Phase 4A: prepare offline, then torchrun --standalone --nproc_per_node=2 ... train."""

import argparse
import fcntl
import hashlib
import json
import math
import os
import random
import re
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from statistics import mean

from agentic_grpo_reward_v3 import result, score_trajectory_v3
from grpo_v3_api import ROOT, save, usage
from prepare_grpo_v3_pool import BLIND_SHA, encoded, isolation, public
from run_grpo_v3_readiness import (
    ADAPTER,
    INDEX,
    LOCKS,
    MODEL,
    PREP,
    SEED,
    Judge,
    check_files,
    inputs,
    mask_ok,
)
from run_grpo_v3_readiness import OUT as READINESS
from run_hybrid_retrieval_ab_v1 import RecordedTransport, prepare_cache
from sample_grpo_quality_v2 import append, load_rows, restore_reference_cpu, sha, verify_adapter

OUT = ROOT / "outputs/agentic-grpo-v3-train"
CAP = 1400
CONFIG = {
    "max_steps": 160,
    "per_device_train_batch_size": 1,
    "num_generations": 4,
    "steps_per_generation": 4,
    "gradient_accumulation_steps": 4,
    "learning_rate": 5e-6,
    "warmup_steps": 8,
    "lr_scheduler_type": "cosine",
    "beta": 0.02,
    "max_grad_norm": 1.0,
    "loss_type": "grpo",
    "num_iterations": 1,
    "scale_rewards": "none",
    "mask_truncated_completions": True,
    "temperature": 0.8,
    "top_p": 0.95,
    "top_k": 0,
    "max_completion_length": 14000,
    "max_tool_calling_iterations": 8,
    "chat_template_kwargs": {"enable_thinking": False},
    "generation_kwargs": {"max_new_tokens": 4096},
    "save_strategy": "steps",
    "save_steps": 40,
    "save_total_limit": 4,
    "gradient_checkpointing": True,
    "gradient_checkpointing_kwargs": {"use_reentrant": False},
    "bf16": True,
    "disable_dropout": True,
    "seed": SEED,
    "data_seed": SEED,
    "shuffle_dataset": False,
    "logging_steps": 1,
    "logging_nan_inf_filter": False,
    "disable_tqdm": True,
    "report_to": "none",
    "remove_unused_columns": False,
    "dataloader_num_workers": 0,
    "dataloader_pin_memory": False,
    "ddp_find_unused_parameters": False,
    "ddp_broadcast_buffers": False,
    "use_vllm": False,
}

ABSENCE = re.compile(
    r"未出现|(?:没有|不存在|未提供|未给出|未展示|未包含|不包含|未找到|未见|未看到|不含|无(?!法))"
    r"[^，。；]{0,100}?(?:示例|例子|样例)|(?:页面|示例)(?:中)?(?:未展示|没有展示|未包含|不包含)"
    r"|\b(?:not present|no (?:\w+ ){0,3}examples?|does not (?:contain|give|provide|show) "
    r"(?:an? )?(?:\w+ ){0,3}examples?)\b",
    re.IGNORECASE,
)
BOUNDARY = re.compile(
    r"(?:不能|不可|不要|不应|无法|不据此|不)(?:据此)?(?:断言|推断|断定|声称|认为|证明|说明|确认)"
    r"|(?:如果|若|假如)|仅限|只限定|时[，,]仅|\b(?:cannot conclude|do not (?:infer|claim)|if)\b",
    re.IGNORECASE,
)


def conflict(task):
    if task["id"] == "total1500-b035-vllm-2":
        return "G07: 页面否定分片示例，本地 v0.11.0 含 runai_streamer_sharded 命令"
    if task["kind"] != "answerable":
        return None
    for requirement in task["requirements"]:
        text = requirement["text"] if isinstance(requirement, dict) else requirement
        for clause in re.split(r"[。；;]", text):
            match = ABSENCE.search(clause)
            if (
                not match
                or BOUNDARY.search(clause[: match.start()])
                or re.search(r"示例时[，,]|只限定到|若读到其他示例", clause)
            ):
                continue
            if "未出现" not in clause and re.search(
                r"片段|已见正文|所观察的|已观察的", clause[: match.start()]
            ):
                continue
            return f"页面/示例否定断言: {clause.strip()}"
    return None


def schedule(tasks):
    rng = random.Random(SEED)
    ordered = []
    while len(ordered) < CONFIG["max_steps"] * 2:
        epoch = rng.sample(tasks, len(tasks))
        if ordered and len(ordered) % 2 and epoch[0] == ordered[-1]:
            epoch[0], epoch[1] = epoch[1], epoch[0]
        ordered.extend(epoch)
    return ordered[: CONFIG["max_steps"] * 2]


def dataset(prepare=False):
    _, settings = inputs()
    tasks, rejected = [], []
    for task in load_rows(PREP / "tasks.private.jsonl"):
        reason = conflict(task)
        if reason:
            rejected.append({"id": task["id"], "reason": reason})
        else:
            tasks.append(task)
    manifest = {
        "count": len(tasks),
        "quarantined": len(rejected),
        "seed": SEED,
        "sources": {str(path.relative_to(ROOT)): value for path, value in LOCKS.items()},
        "isolation": isolation(public(tasks)),
        "blind_public_reconstructed_sha256": BLIND_SHA,
        "kinds": Counter(task["kind"] for task in tasks),
        "files": {},
        "schedule": [task["id"] for task in schedule(tasks)],
    }
    for name, rows in [("public", public(tasks)), ("private", tasks)]:
        path = OUT / f"train_tasks.{name}.jsonl"
        data = encoded(rows)
        if prepare and not path.exists():
            path.write_bytes(data)
        if path.read_bytes() != data:
            raise ValueError(f"Training pool drift: {path}")
        manifest["files"][path.name] = sha(path)
    for name, value in [("quarantined_tasks", rejected), ("dataset_manifest", manifest)]:
        path = OUT / f"{name}.json"
        if prepare and not path.exists():
            save(path, value)
        if json.loads(path.read_text()) != value:
            raise ValueError(f"Manifest drift: {name}")
    return tasks, settings


class Transport(RecordedTransport):
    """Serialize the inherited temp-file + replace protocol per URL, including failures."""

    def __call__(self, url, **kwargs):
        key = hashlib.sha256(url.encode()).hexdigest()
        with (self.directory / f"{key}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return super().__call__(url, **kwargs)


class TrainingJudge(Judge):
    def __init__(self, root):
        super().__init__(root)
        self.job = "train"
        self.cache = root / "reward-cache"
        self.cache.mkdir(exist_ok=True)

    def reserve(self, key):
        with (self.root / "reservations.jsonl").open("a+") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            stream.seek(0)
            number = sum(1 for _ in stream) + 1
            if number > CAP:
                raise ValueError("Judge budget exhausted")
            record = {"job": self.job, "key": key, "request": number, "rank": int(os.getenv("RANK", "0"))}
            print(json.dumps(record), file=stream, flush=True)
            os.fsync(stream.fileno())
            return number


def rewards(records):
    if len(records) != 4:
        raise ValueError("Expected a complete local group")
    if any(row["verdict"] == "INVALID" or not row["mask_ok"] for row in records):
        return [0.0] * 4, True
    return [row["final_reward"] for row in records], False


def stop_window(counts):
    return len(counts) == 20 and sum(counts) > 8


def review(task, messages, judge):
    try:
        return score_trajectory_v3(task, messages, judge)
    except (KeyError, IndexError, TypeError, AttributeError, ValueError, OSError, RuntimeError) as exc:
        return result("INVALID", 0.0, reason=type(exc).__name__)


def final_check(path):
    import torch
    from safetensors.torch import load_file

    original = load_file(str(ADAPTER / "adapter_model.safetensors"))
    current = load_file(str(path))
    if len(current) != 504 or current.keys() != original.keys():
        raise ValueError("Final adapter keys changed")
    squared = 0.0
    for key, tensor in current.items():
        if (
            tensor.dtype != torch.float32
            or not torch.isfinite(tensor).all()
            or tensor.shape != original[key].shape
        ):
            raise ValueError(f"Invalid final tensor: {key}")
        squared += (tensor - original[key]).double().square().sum().item()
    if not math.isfinite(squared) or squared <= 0:
        raise ValueError("Invalid adapter delta")
    return {"finite_fp32_tensors": len(current), "delta_l2": math.sqrt(squared), "adapter_sha256": sha(path)}


class NonFiniteLoss(Exception):
    pass


def train(tasks, settings):
    from adaptive_sft_environment import load_search_environment

    rank = int(os.environ["LOCAL_RANK"])
    if int(os.environ["WORLD_SIZE"]) != 2 or rank != int(os.environ["RANK"]) or rank not in (0, 1):
        raise ValueError("Expected two local DDP ranks")
    os.environ.update(load_search_environment(ROOT, os.environ))
    for key in list(os.environ):
        if key.lower() in {"http_proxy", "https_proxy", "all_proxy"}:
            del os.environ[key]
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        NO_PROXY="*",
        no_proxy="*",
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="4",
    )
    import faiss
    import torch
    import torch.distributed as dist
    from agentic_grpo_environment import make_environment
    from datasets import Dataset
    from peft import PeftModel
    from related_docs_retriever import BoundedRetriever
    from related_docs_tools_v4 import ipv4_transport
    from transformers import AutoModelForCausalLM, TrainerCallback, set_seed
    from trl import GRPOConfig, GRPOTrainer

    from techrag.adaptive_protocol import initial_messages
    from techrag.protocol import setup_tokenizer

    torch.cuda.set_device(rank)
    torch.set_num_threads(4)
    faiss.omp_set_num_threads(4)
    set_seed(SEED)
    device = f"cuda:{rank}"
    args = GRPOConfig(output_dir=str(OUT / "checkpoints"), **CONFIG)
    if (args.world_size, str(args.device), args.generation_batch_size, args.get_warmup_steps(160)) != (
        2,
        device,
        8,
        8,
    ):
        raise RuntimeError("Unexpected DDP placement, batch or warmup")
    if rank == 0:
        seed = prepare_cache(READINESS / "transport-cache", OUT / "transport-cache")
        save(OUT / "cache_seed.json", seed)
    dist.barrier()
    tokenizer = setup_tokenizer(str(MODEL))
    runtime = json.loads((ROOT / "configs/related-docs-recollect-v1.json").read_text())["runtime"]
    retriever = BoundedRetriever(
        INDEX,
        {**settings, "reranker_device": device},
        count_tokens=lambda text: len(tokenizer.encode(text, add_special_tokens=False)),
    )
    retriever.reranker.float()
    if (
        str(retriever.encoder.device),
        str(retriever.reranker.device),
        next(retriever.reranker.parameters()).dtype,
        retriever.dense.ntotal,
    ) != ("cpu", device, torch.float32, 867):
        raise RuntimeError("Arm C placement/index failure")
    transport = Transport(OUT / "transport-cache", ipv4_transport)
    environment = make_environment(retriever, runtime, tokenizer, OUT, transport)
    ordered = schedule(public(tasks))
    rows = [dict(task, prompt=initial_messages(task["question"], protocol_version="v2")) for task in ordered]
    contracts = {task["id"]: task for task in tasks}
    model = AutoModelForCausalLM.from_pretrained(str(MODEL), dtype=torch.bfloat16)
    model.config.use_cache = False
    model = PeftModel.from_pretrained(
        model, str(ADAPTER), torch_device="cpu", is_trainable=True, autocast_adapter_dtype=True
    )
    judge = TrainingJudge(OUT)

    def reward(prompts, completions, completion_ids, **kwargs):
        step = trainer.state.global_step + 1
        task_id = ordered[2 * (step - 1) + rank]["id"]
        if kwargs["id"] != [task_id] * 4:
            raise RuntimeError("DDP prompt group drift")
        task = contracts[task_id]

        def evaluate(index):
            completion = completions[index]
            messages = prompts[index] + completion
            ids = completion_ids[index]
            mask = trainer.raw_masks[index]
            score = review(task, messages, judge)
            return dict(
                **score,
                sample=index,
                messages=messages,
                completion_ids=ids,
                tool_mask=mask,
                mask_ok=mask_ok(tokenizer, ids, mask, completion),
                tool_calls=sum(len(message.get("tool_calls") or []) for message in completion),
                truncated=ids[-1] not in (trainer.eos_token_id, trainer.pad_token_id),
                environment=trainer.environments[index].directory.name,
            )

        with ThreadPoolExecutor(4) as pool:
            records = list(pool.map(evaluate, range(4)))
        scores, quarantined = rewards(records)
        trainer.group = {
            "step": step,
            "rank": rank,
            "task_id": task_id,
            "route": task["route"],
            "rollouts": records,
            "rewards": scores,
            "quarantined_group": quarantined,
        }
        return scores

    class TrainingGRPO(GRPOTrainer):
        def _generate_single_turn(self, prompts):
            for env in self.environments:
                env._begin_turn()
            generated = super()._generate_single_turn(prompts)
            torch.cuda.empty_cache()
            return generated

        def _generate(self, prompts):
            generated = super()._generate(prompts)
            self.raw_masks = generated[2]
            if self.raw_masks is None or max(map(len, generated[1])) > self.max_completion_length:
                raise RuntimeError("Missing tool mask or completion budget violation")
            return generated

        def _generate_and_score_completions(self, inputs):
            transport.events.clear()
            output = super()._generate_and_score_completions(inputs)
            group = self.group
            effective = (output["tool_mask"] * output["completion_mask"]).tolist()
            for record, actual in zip(group["rollouts"], effective, strict=True):
                mask = record["tool_mask"]
                expected = [0] * len(mask) if record["truncated"] else mask
                if actual != expected + [0] * (len(actual) - len(mask)):
                    raise RuntimeError("TRL effective mask mismatch")
                record["loss_tokens"] = 0 if group["quarantined_group"] else sum(actual)
            if group["quarantined_group"]:
                output["tool_mask"].zero_()
            group.update(advantages=output["advantages"].tolist(), transport=transport.events)
            center = mean(group["rewards"])
            for value, advantage in zip(group["rewards"], group["advantages"], strict=True):
                if not math.isclose(value - center, advantage, abs_tol=1e-6):
                    raise RuntimeError("Advantage scaling or isolation failure")
            with (OUT / "groups.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                append(OUT / "groups.jsonl", group)
            torch.cuda.empty_cache()
            return output

        def compute_loss(self, model, inputs, **kwargs):
            loss = super().compute_loss(model, inputs, **kwargs)
            invalid = (~torch.isfinite(loss.detach())).int()
            dist.all_reduce(invalid, op=dist.ReduceOp.MAX)
            if invalid.item():
                raise NonFiniteLoss
            return loss

    class Monitor(TrainerCallback):
        def __init__(self):
            self.window = deque(maxlen=20)
            self.requests = 0
            self.stopped = None

        def on_step_begin(self, args, state, control, **kwargs):
            self.started = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            print(f"rank={rank} step={state.global_step + 1} starting", flush=True)

        def on_step_end(self, args, state, control, **kwargs):
            group = trainer.group
            records = group["rollouts"]
            summary = {
                "quarantined": group["quarantined_group"],
                "mixed": len(set(group["rewards"])) > 1,
                "verdicts": [row["verdict"] for row in records],
                "calls": [row["tool_calls"] for row in records],
                "base": [row["base_reward"] for row in records],
                "final": group["rewards"],
                "mask_ok": all(row["mask_ok"] for row in records),
                "truncated": sum(row["truncated"] for row in records),
                "peak": round(torch.cuda.max_memory_reserved() / 2**20, 1),
            }
            self.groups = [None, None]
            dist.all_gather_object(self.groups, summary)
            self.window.append(sum(item["quarantined"] for item in self.groups))
            if stop_window(self.window):
                self.stopped = "quarantine_rate_above_20_percent"
                control.should_training_stop = control.should_save = True
            return control

        def on_log(self, args, state, control, logs=None, **kwargs):
            if rank or "loss" not in logs:
                return

            def flatten(key):
                return [value for group in self.groups for value in group[key]]

            calls = usage("train", OUT)[self.requests :]
            self.requests += len(calls)
            metrics = {
                "step": state.global_step,
                "loss": logs["loss"],
                "kl": logs["kl"],
                "grad_norm": logs["grad_norm"],
                "mean_base_reward": mean(flatten("base")),
                "mean_final_reward": mean(flatten("final")),
                "reward_counts": Counter(flatten("final")),
                "mixed_groups": sum(item["mixed"] for item in self.groups),
                "verdict_counts": Counter(flatten("verdicts")),
                "mean_tool_calls": mean(flatten("calls")),
                "elapsed_seconds": round(time.monotonic() - self.started, 3),
                "gpu_mem_mb": [item["peak"] for item in self.groups],
                "tool_mask_ok": all(item["mask_ok"] for item in self.groups),
                "quarantined_groups": self.window[-1],
                "truncated": sum(item["truncated"] for item in self.groups),
                "judge_calls": len(calls),
                "api_errors": sum("error" in call for call in calls),
                "invalid_reviews": flatten("verdicts").count("INVALID"),
                "timestamp": time.time(),
            }
            append(OUT / "metrics.jsonl", metrics)
            print(json.dumps(metrics), flush=True)

    monitor = Monitor()
    trainer = TrainingGRPO(
        model=model,
        args=args,
        train_dataset=Dataset.from_list(rows),
        reward_funcs=reward,
        processing_class=tokenizer,
        environment_factory=environment,
        callbacks=[monitor],
    )
    reference = restore_reference_cpu(model, ADAPTER)
    policy = verify_adapter(model, ADAPTER, "default", require_trainable=True)
    if (str(model.device), model.dtype, model.active_adapters, trainer.generation_config.max_new_tokens) != (
        device,
        torch.bfloat16,
        ["default"],
        4096,
    ):
        raise RuntimeError("Policy/configuration mismatch")
    save(
        OUT / f"rank-{rank}.json",
        {
            "pid": os.getpid(),
            "device": device,
            "reference": reference,
            "policy": policy,
            "config": CONFIG,
            "reranker_device": str(retriever.reranker.device),
            "judge": judge.model,
            "script_sha256": sha(__file__),
        },
    )
    dist.barrier()
    try:
        trainer.train()
    except NonFiniteLoss:
        monitor.stopped = "nonfinite_loss_before_backward"
        trainer.model.zero_grad(set_to_none=True)
        trainer.args.output_dir = str(OUT / "emergency")
        trainer._save_checkpoint(trainer.model, trial=None)
    finally:
        judge.client.close()
    dist.barrier()
    if rank == 0:
        step = trainer.state.global_step
        if monitor.stopped:
            save(OUT / "stopped.json", {"step": step, "reason": monitor.stopped})
        else:
            check_files(LOCKS)
            check_files({OUT / "transport-cache" / key: value for key, value in seed.items()})
            verify_adapter(model, ADAPTER, "ref", require_trainable=False)
            milestones = [40, 80, 120, 160]
            if step != 160 or any(
                not (OUT / f"checkpoints/checkpoint-{number}/adapter_model.safetensors").is_file()
                for number in milestones
            ):
                raise RuntimeError("Incomplete training or checkpoints")
            model.save_pretrained(
                str(OUT / "adapter"), selected_adapters=["default"], safe_serialization=True
            )
            tokenizer.save_pretrained(str(OUT / "adapter"))
            checks = final_check(OUT / "adapter/adapter_model.safetensors")
            save(
                OUT / "training_complete.json",
                dict(
                    step=step,
                    groups=step * 2,
                    rollouts=step * 8,
                    checkpoints=milestones,
                    judge_calls=monitor.requests,
                    **checks,
                ),
            )
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "train"))
    mode = parser.parse_args().mode
    os.chdir(ROOT)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "run.lock").open("a") as lock:
        if int(os.getenv("RANK", "0")) == 0:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if any((OUT / name).exists() for name in ("groups.jsonl", "reservations.jsonl", "metrics.jsonl")):
                raise FileExistsError("Refusing to overwrite an existing training run")
        pool, retrieval = dataset(prepare=mode == "prepare")
        if mode == "train":
            train(pool, retrieval)
        else:
            print(f"Verified {len(pool)} tasks, {128 - len(pool)} quarantined, no API calls")
