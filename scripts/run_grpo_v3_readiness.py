"""Phase 3B. One finite, no-backward pass through native TRL generation and rewards."""

import copy
import fcntl
import json
import os
import random
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from itertools import groupby

import httpx
from agentic_grpo_reward_v3 import score_trajectory_v3
from grpo_v3_api import ROOT, DeepSeek, save
from sample_grpo_quality_v2 import (
    LIMITS,
    append,
    load_rows,
    make_args,
    restore_reference_cpu,
    sha,
    verify_adapter,
    write,
)

PREP = ROOT / "outputs/agentic-grpo-v3-prep"
OUT = ROOT / "outputs/agentic-grpo-v3-readiness"
INDEX = PREP / "index-train-hybrid"
ADAPTER = ROOT / "outputs/related-docs-sft-current-20261206-v1/checkpoints/checkpoint-306"
MODEL = ROOT / "models/Qwen3-8B"
SEED = 20261221
QUOTAS = {"local": 5, "mixed": 5, "clarification": 4, "direct": 2}
LOCKS = {
    PREP / "readiness.json": "501f9de48ed798b688e71a3ae01bc4c4dd47718a752023b365445596bba6be8a",
    PREP / "manifest.json": "6bd3761065b7d009a0784e3c3dca57f5e2fb0f74d0c17cb47b4a9970c6133c7d",
    PREP / "tasks.public.jsonl": "99b607e9a00e224425ab08b55cdbfac6c18ef7df60a63f81e793fddd4074f5ba",
    # The supplied 68-character string is not a SHA256. Pin the Phase 3A manifest entry.
    PREP / "tasks.private.jsonl": "18f75fc290299dfd30dd1c47b5bb7051b0f3b468693721826ffb61d92a263860",
    ROOT
    / "scripts/agentic_grpo_reward_v3.py": "61bfc7ce59fd8c26fad1793db01702a71e0d5765b0aaf67099d380fbcf46d481",
    ADAPTER / "adapter_model.safetensors": "68a56cf76de06208e728ffb24f789d5a481aa1524ac9a4f3316ba914aece2585",
    ADAPTER / "adapter_config.json": "b1f7a6ab36b943fda5977e1d7ae673fb33a3a621275769e683ad2d660454a5c1",
}


def read(path):
    return json.loads(path.read_text())


def check_files(locks):
    for path, expected in locks.items():
        if sha(path) != expected:
            raise ValueError(f"Frozen SHA256 mismatch: {path}")


def inputs():
    check_files(LOCKS)
    ready = read(PREP / "readiness.json")
    if not ready["phase_3a_passed"] or read(ADAPTER / "trainer_state.json")["global_step"] != 306:
        raise ValueError("Phase 3A or step 306 verification failed")
    check_files({PREP / name: digest for name, digest in read(PREP / "manifest.json")["files"].items()})
    index = read(INDEX / "manifest.json")
    check_files(
        {INDEX / "chunks.jsonl": index["source_sha256"], INDEX / "vectors.faiss": index["vectors_sha256"]}
    )
    private = load_rows(PREP / "tasks.private.jsonl")
    if public(private) != load_rows(PREP / "tasks.public.jsonl") or index["count"] != 867:
        raise ValueError("Pool or index mismatch")
    return select(private), ready["retrieval"]


def public(tasks):
    return [{key: t[key] for key in ("id", "question", "project")} for t in tasks]


def select(tasks):
    if (
        len(tasks) != 128
        or len({t["id"] for t in tasks}) != 128
        or len({t["project"] for t in tasks}) != 6
        or any(t["split"] != "train" for t in tasks)
    ):
        raise ValueError("Expected 128 distinct training tasks across six projects")
    rng = random.Random(SEED)
    for _ in range(1000):
        cohort = [
            t for route, n in QUOTAS.items() for t in rng.sample([r for r in tasks if r["route"] == route], n)
        ]
        if len({t["project"] for t in cohort}) == 6:
            if any((t["kind"] == "missing_private") != (t["route"] == "clarification") for t in cohort):
                raise ValueError("Unexpected clarification contract")
            return cohort
    raise ValueError("No six-project cohort found")


def freeze(tasks, settings):
    for name, rows in [("public", public(tasks)), ("private", tasks)]:
        path = OUT / f"tasks.{name}.jsonl"
        if not path.exists():
            with path.open("x") as f:
                for row in rows:
                    print(json.dumps(row, ensure_ascii=False), file=f)
        if load_rows(path) != rows:
            raise ValueError("Cohort drift")
    manifest = {
        "seed": SEED,
        "routes": QUOTAS,
        "projects": Counter(t["project"] for t in tasks),
        "ids": [t["id"] for t in tasks],
        "retrieval": settings,
        "model": str(MODEL.relative_to(ROOT)),
        "sources": {str(p.relative_to(ROOT)): d for p, d in LOCKS.items()},
        "files": {p.name: sha(p) for p in OUT.glob("tasks.*.jsonl")},
        "generation": {
            k: LIMITS[k]
            for k in (
                "num_generations",
                "temperature",
                "top_p",
                "top_k",
                "max_completion_length",
                "max_tool_calling_iterations",
            )
        },
        "max_new_tokens": 4096,
        "context": 16384,
        "optimizer_steps": 0,
        "judge_cap": 80,
        "retries": 0,
        "versions": {k: version(k) for k in ("torch", "trl", "peft", "transformers")},
    }
    path = OUT / "manifest.json"
    if not path.exists():
        write(path, manifest)
    if read(path) != manifest:
        raise ValueError("Manifest drift")


class Judge(DeepSeek):
    """Reuse the calibrated wire format, with an isolated cache and durable cap."""

    def __init__(self, root):
        super().__init__("calibration", root)
        self.job = "readiness"
        self.client.timeout = httpx.Timeout(20.0)

    def reserve(self, key):
        with (self.root / "reservations.jsonl").open("a+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            f.seek(0)
            number = sum(1 for _ in f) + 1
            if number > 80:
                raise RuntimeError("Judge budget exhausted")
            print(json.dumps({"job": self.job, "key": key, "request": number}), file=f, flush=True)
            os.fsync(f.fileno())
            return number

    def __call__(self, system, payload):
        try:
            return super().__call__(system, payload)
        except (httpx.HTTPError, KeyError, IndexError, TypeError, AttributeError) as exc:
            raise ValueError(type(exc).__name__) from exc


def mask_ok(tokenizer, ids, mask, completion):
    """Independently locate Qwen3 assistant EOS and encode each consecutive tool block."""
    if not ids or len(ids) != len(mask) or not completion or completion[0]["role"] != "assistant":
        return False
    offset = 0
    for role, messages in groupby(completion, key=lambda m: m["role"]):
        batch = list(messages)
        if role == "assistant":
            if len(batch) != 1 or offset >= len(ids):
                return False
            try:
                end = ids.index(tokenizer.eos_token_id, offset) + 1
            except ValueError:
                end = len(ids)
            if mask[offset:end] != [1] * (end - offset):
                return False
            offset = end
        elif role == "tool":
            text = "\n<|im_start|>user" + "".join(
                "\n<tool_response>\n" + m["content"] + "\n</tool_response>" for m in batch
            )
            text += "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            block = tokenizer.encode(text, add_special_tokens=False)
            end = min(len(ids), offset + len(block))
            if (
                end <= offset
                or ids[offset:end] != block[: end - offset]
                or mask[offset:end] != [0] * (end - offset)
            ):
                return False
            offset = end
        else:
            return False
    return offset == len(ids)


def trainer_class():
    from trl import GRPOTrainer

    class Probe(GRPOTrainer):
        def _generate_single_turn(self, prompts):
            for env in self.environments:
                env._begin_turn()
            lengths = self.processing_class.apply_chat_template(
                prompts,
                tools=self.tools,
                chat_template=self.chat_template,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=False,
                **self.chat_template_kwargs,
            )
            if max(map(len, lengths)) + self.generation_config.max_new_tokens > 16384:
                raise RuntimeError("Context budget exceeded")
            return super()._generate_single_turn(prompts)

        def _generate(self, prompts):
            start = time.monotonic()
            result = super()._generate(prompts)
            self.generation_seconds = time.monotonic() - start
            self.raw_masks = copy.deepcopy(result[2])
            self.prompt_lengths = list(map(len, result[0]))
            if self.raw_masks is None or max(self.prompt_lengths) + 14000 > 16384:
                raise RuntimeError("Missing TRL mask or excessive prompt")
            return result

    return Probe


def sample(trainer, row, transport, scored):
    start = time.monotonic()
    count = len(transport.events)
    scored.clear()
    output = trainer._generate_and_score_completions([copy.deepcopy(row) for _ in range(4)])
    elapsed = time.monotonic() - start
    if len(scored) != 4 or trainer.state.global_step or trainer.optimizer is not None:
        raise RuntimeError("Unexpected cohort or optimization")
    effective = (output["tool_mask"] * output["completion_mask"]).cpu().tolist()
    for i, (record, mask) in enumerate(zip(scored, trainer.raw_masks, strict=True)):
        ids = record["completion_ids"]
        completion = record.pop("completion")
        if not ids or len(ids) > 14000:
            raise RuntimeError("Unexpected completion length")
        clipped = ids[-1] not in (trainer.eos_token_id, trainer.pad_token_id)
        truncated = (
            clipped or bool(completion[-1].get("tool_calls")) or completion[-1].get("role") != "assistant"
        )
        expected = ([0] * len(ids) if clipped else mask) + [0] * (len(effective[i]) - len(ids))
        ok = mask_ok(trainer.processing_class, ids, mask, completion) and effective[i] == expected
        record.update(
            sample=i,
            tool_mask=mask,
            mask_ok=ok,
            truncated=truncated,
            prompt_tokens=trainer.prompt_lengths[i],
            model_tokens=sum(mask),
            observation_tokens=len(mask) - sum(mask),
            loss_tokens=sum(effective[i]),
            environment=trainer.environments[i].directory.name,
        )
    return {
        "task_id": row["id"],
        "seconds": elapsed,
        "generation_seconds": trainer.generation_seconds,
        "transport": transport.events[count:],
        "advantages": output["advantages"].cpu().tolist(),
        "rollouts": scored.copy(),
    }


def run(tasks, settings):
    from adaptive_sft_environment import load_search_environment

    os.environ.update(load_search_environment(ROOT, os.environ))
    for k in list(os.environ):
        if k.lower() in {"http_proxy", "https_proxy", "all_proxy"}:
            del os.environ[k]
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        NO_PROXY="*",
        no_proxy="*",
        OMP_NUM_THREADS="8",
        MKL_NUM_THREADS="8",
        OPENBLAS_NUM_THREADS="8",
    )
    import faiss
    import torch
    from agentic_grpo_environment import make_environment
    from datasets import Dataset
    from peft import PeftModel
    from related_docs_retriever import BoundedRetriever
    from related_docs_tools_v4 import ipv4_transport
    from run_hybrid_retrieval_ab_v1 import RecordedTransport, prepare_cache
    from transformers import AutoModelForCausalLM, set_seed

    from techrag.adaptive_protocol import initial_messages
    from techrag.protocol import setup_tokenizer

    if torch.cuda.device_count() != 2 or int(os.getenv("WORLD_SIZE", "1")) != 1:
        raise RuntimeError("Use one process with two visible devices")
    torch.cuda.set_device(0)
    torch.set_num_threads(8)
    faiss.omp_set_num_threads(8)
    set_seed(SEED)
    arguments = make_args({"seed": SEED}, OUT)
    tokenizer = setup_tokenizer(str(MODEL))
    runtime = read(ROOT / "configs/related-docs-recollect-v1.json")["runtime"]
    retriever = BoundedRetriever(
        INDEX, settings, count_tokens=lambda text: len(tokenizer.encode(text, add_special_tokens=False))
    )
    retriever.reranker.float()
    if (
        str(retriever.encoder.device) != "cpu"
        or str(retriever.reranker.device) != "cuda:1"
        or next(retriever.reranker.parameters()).dtype != torch.float32
        or retriever.dense.ntotal != 867
    ):
        raise RuntimeError("Arm C placement/index failure")
    cache = OUT / "transport-cache"
    seed = prepare_cache(ROOT / "outputs/hybrid-retrieval-ab-v1/transport-cache", cache)
    save(OUT / "cache_seed.json", seed)
    transport = RecordedTransport(cache, ipv4_transport)
    environment = make_environment(retriever, runtime, tokenizer, OUT, transport)
    rows = [dict(t, prompt=initial_messages(t["question"], protocol_version="v2")) for t in public(tasks)]
    contracts = {t["id"]: t for t in tasks}
    model = AutoModelForCausalLM.from_pretrained(str(MODEL), dtype=torch.bfloat16)
    model.config.use_cache = False
    model = PeftModel.from_pretrained(
        model, str(ADAPTER), torch_device="cpu", is_trainable=True, autocast_adapter_dtype=True
    )
    scored = []
    judge = Judge(OUT)

    def reward(prompts, completions, completion_ids, **kwargs):
        tick = time.monotonic()

        def review(item):
            task_id, p, c, ids = item
            messages = p + c
            result = score_trajectory_v3(contracts[task_id], messages, judge)
            return dict(messages=messages, completion=c, completion_ids=ids, **result)

        with ThreadPoolExecutor(4) as pool:
            scored.extend(
                pool.map(review, zip(kwargs["id"], prompts, completions, completion_ids, strict=True))
            )
        reward.seconds = time.monotonic() - tick
        return [r["final_reward"] for r in scored]

    trainer = trainer_class()(
        model=model,
        args=arguments,
        train_dataset=Dataset.from_list(rows),
        reward_funcs=reward,
        processing_class=tokenizer,
        environment_factory=environment,
    )
    model = trainer.model
    reference = restore_reference_cpu(model, ADAPTER)
    policy = verify_adapter(model, ADAPTER, "default", require_trainable=True)
    if (
        str(model.device) != "cuda:0"
        or model.dtype != torch.bfloat16
        or model.active_adapters != ["default"]
        or trainer.generation_config.max_new_tokens != 4096
        or trainer.num_generations_eval != 4
    ):
        raise RuntimeError("Policy/configuration mismatch")
    model.eval()
    write(
        OUT / "started.json",
        {
            "policy": policy,
            "reference": reference,
            "script_sha256": sha(__file__),
            "config": trainer.generation_config.to_dict(),
            "judge": judge.model,
        },
    )
    start = time.monotonic()
    with torch.no_grad():
        for number, (row, task) in enumerate(zip(rows, tasks, strict=True), 1):
            print("Starting", number, row["id"], flush=True)
            group = sample(trainer, row, transport, scored)
            group.update(group=number, route=task["route"], judge_seconds=reward.seconds)
            append(OUT / "groups.jsonl", group)
            print(
                number,
                round(group["seconds"], 2),
                [(r["verdict"], r["final_reward"], r["mask_ok"]) for r in scored],
                flush=True,
            )
    elapsed = time.monotonic() - start
    judge.client.close()
    if any(p.grad is not None for p in model.parameters()) or trainer.state.global_step:
        raise RuntimeError("Unexpected gradient or step")
    verify_adapter(model, ADAPTER, "default", require_trainable=True)
    verify_adapter(model, ADAPTER, "ref", require_trainable=False)
    check_files({cache / k: v for k, v in seed.items()})
    frozen, config = inputs()
    freeze(frozen, config)
    write(
        OUT / "complete.json",
        {
            "optimizer_steps": 0,
            "elapsed_seconds": elapsed,
            "adapter_unchanged": True,
            "groups_sha256": sha(OUT / "groups.jsonl"),
            "groups": 16,
            "rollouts": 64,
        },
    )


if __name__ == "__main__":
    os.chdir(ROOT)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if any((OUT / k).exists() for k in ("started.json", "groups.jsonl", "reservations.jsonl")):
            raise FileExistsError("Existing run, refusing resampling")
        cohort, config = inputs()
        freeze(cohort, config)
        run(cohort, config)
