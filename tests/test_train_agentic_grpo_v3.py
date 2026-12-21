"""Offline Phase 4A checks; no credentials, model inference or benchmark directory reads."""

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import grpo_v3_api as api
import prepare_grpo_v3_pool as prep
import train_agentic_grpo_v3 as train


@pytest.mark.parametrize(
    "text",
    [
        "页面未出现参数 X",
        "没有给出示例",
        "没有提供示例",
        "不存在示例",
        "页面未展示两个参数组合的示例",
        "Not present on this page",
        "NO EXAMPLE",
        "does not contain an example",
    ],
)
def test_conflict(text):
    task = {"id": "sample", "kind": "answerable", "requirements": [{"text": text}]}
    assert train.conflict(task)
    assert not train.conflict({**task, "kind": "missing_private"})
    assert not train.conflict({**task, "kind": "direct"})


@pytest.mark.parametrize(
    "text",
    [
        "仅限已读片段，不据此断言整个站点没有示例",
        "没有看到对应示例时，仅说明片段证据不足",
        "未见组合示例只限定到实际片段，不断言全站不存在",
        "文档未给出未来版本的兼容性保证",
        "不能断言页面未出现示例",
        "文档仅给出示例，无法保证任意输入都能正确处理",
    ],
)
def test_boundary(text):
    task = {"id": "sample", "kind": "answerable", "requirements": [text]}
    assert not train.conflict(task)
    assert train.conflict({**task, "id": "total1500-b035-vllm-2"})


def test_locked_parameters_and_schedule(tmp_path):
    from trl import GRPOConfig

    assert "warmup_ratio" not in train.CONFIG
    args = GRPOConfig(output_dir=str(tmp_path), use_cpu=True, **train.CONFIG)
    assert (args.max_steps, args.save_steps, args.save_total_limit, args.scale_rewards) == (
        160,
        40,
        4,
        "none",
    )
    assert (args.get_warmup_steps(160), args.lr_scheduler_type, args.learning_rate) == (8, "cosine", 5e-6)
    assert args.steps_per_generation == args.gradient_accumulation_steps == args.num_generations == 4
    assert args.gradient_checkpointing_kwargs == {"use_reentrant": False}
    assert args.mask_truncated_completions and args.chat_template_kwargs == {"enable_thinking": False}
    tasks = list(range(111))
    ordered = train.schedule(tasks)
    assert len(ordered) == 320 and train.schedule(tasks) == ordered
    assert sorted(ordered[:111]) == sorted(ordered[111:222]) == tasks
    assert all(left != right for left, right in zip(ordered[::2], ordered[1::2], strict=True))


def test_blind_exclusion_without_blind_io(monkeypatch):
    def fake_read(path):
        assert "blind-test-v1" not in str(path)
        size = {"test.jsonl": 55, "dev.jsonl": 161}.get(path.name, 40 if path == prep.EVAL else 10)
        prefix = "test" if path.parent == prep.REG else path.stem
        return [
            {"id": f"{prefix}{index}", "question": f"{prefix}{index}", "project": "p"}
            for index in range(size)
        ]

    monkeypatch.setattr(prep, "read", fake_read)
    blind = fake_read(prep.BASE / "test.jsonl")[10:] + prep.public(prep.supplemental())
    monkeypatch.setattr(prep, "BLIND_SHA", prep.hashlib.sha256(prep.encoded(blind)).hexdigest())
    assert train.isolation([])["blind-test-v1"]["count"] == 59
    with pytest.raises(ValueError, match="blind-test-v1"):
        train.isolation([{"id": "other", "question": blind[-1]["question"] + " !!"}])
    with pytest.raises(ValueError, match="blind-test-v1"):
        train.isolation([{"id": blind[-1]["id"], "question": "other"}])


def test_atomic_caches_and_shared_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(
        api,
        "load_teacher_environment",
        lambda *_: {
            "TEACHER_MODEL": "offline",
            "TEACHER_API_KEY": "offline",
            "TEACHER_BASE_URL": "https://api.deepseek.com/v1",
        },
    )
    replacements = []
    replace = os.replace

    def observe(source, target):
        assert source.suffix == ".tmp"
        replacements.append(target)
        return replace(source, target)

    def post(url, **kwargs):
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={
                "choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}],
            },
        )

    def fetch(url, **kwargs):
        return {"body": b"cached", "status": 200, "headers": {}}

    monkeypatch.setattr(os, "replace", observe)
    judges = [train.TrainingJudge(tmp_path) for _ in range(2)]
    transports = [train.Transport(tmp_path, fetch) for _ in judges]
    for judge in judges:
        monkeypatch.setattr(judge.client, "post", post)

    def request(index):
        assert judges[index % 2]("review", {"same": 1}) == {}
        assert transports[index % 2]("https://example.test")["body"] == b"cached"

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(request, range(16)))
    assert len(replacements) == 2 and all(json.loads(path.read_text()) for path in replacements)
    assert len(api.usage("train", tmp_path)) == 1
    assert train.CAP == 1400
    monkeypatch.setattr(train, "CAP", 1)
    with pytest.raises(ValueError, match="budget"):
        judges[1]("other", {})
    for judge in judges:
        judge.client.close()


def test_quarantine_and_strict_window(monkeypatch):
    records = [{"mask_ok": True, "verdict": "F", "final_reward": value} for value in (1, 0, 0.2, 0)]
    assert train.rewards(records) == ([1, 0, 0.2, 0], False)

    def fail(*args):
        raise ValueError("unavailable")

    monkeypatch.setattr(train, "score_trajectory_v3", fail)
    records[1].update(train.review({}, [], None))
    assert train.rewards(records) == ([0.0] * 4, True)
    assert not train.stop_window([2] * 19)
    assert not train.stop_window([2] * 4 + [0] * 16)
    assert train.stop_window([2] * 4 + [1] + [0] * 15)
