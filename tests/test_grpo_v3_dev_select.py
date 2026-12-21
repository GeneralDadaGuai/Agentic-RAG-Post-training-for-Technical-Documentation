"""Offline Phase 4B-1 guards, concurrent cache and an end-to-end synthetic scoring pass."""

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import agentic_grpo_reward_v3 as reward
import run_grpo_v3_dev_select as dev


def test_reject_before_read(tmp_path, monkeypatch):
    monkeypatch.setattr(dev.ab, "verify", lambda *_: pytest.fail("read before guard"))
    with pytest.raises(ValueError, match="Only"):
        dev.checked_dev(tmp_path / "blind-test-v1")


def test_frozen_dev_and_reward(dev_bundle, monkeypatch, tmp_path):
    manifest, tasks = dev.checked_dev(dev.DEV)
    assert manifest["projects"] == {"mcp": 18, "sentence-transformers": 22}
    assert len(tasks) == 40 and all(set(t) == {"question", "id", "project"} for t in tasks)
    dev.verify_frozen()
    assert dev.sha(dev.REWARD) == "61bfc7ce59fd8c26fad1793db01702a71e0d5765b0aaf67099d380fbcf46d481"
    fake = tmp_path / "reward.py"
    fake.write_text("changed")
    monkeypatch.setattr(dev, "REWARD", fake)
    with pytest.raises(ValueError, match="SHA256"):
        dev.verify_frozen()


def test_rubric_tamper_and_post_inference_refreeze(dev_bundle, tmp_path, monkeypatch):
    monkeypatch.setattr(dev, "OUT", tmp_path)
    (tmp_path / "rubric_lock.json").unlink()
    (tmp_path / "dev_rubrics.jsonl").unlink()
    (tmp_path / "plan.json").write_text("{}")
    with pytest.raises(ValueError, match="post-inference"):
        dev.freeze()
    (tmp_path / "dev_rubrics.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="SHA256"):
        dev.verify_frozen()


@pytest.mark.parametrize("arm", list(dev.WEIGHTS))
def test_adapter_and_arm_c(arm, checkpoints):
    c = dev.config(arm)
    step = arm.split("_")[1]
    base = "related-docs-sft-current-20261206-v1" if step == "306" else "agentic-grpo-v3-train"
    assert Path(c["adapter"]) == dev.ROOT / "outputs" / base / "checkpoints" / f"checkpoint-{step}"
    dev.verify_adapter(arm, c)
    with pytest.raises(ValueError):
        dev.verify_adapter(arm, {**c, "adapter_sha256": "0" * 64})
    with pytest.raises(ValueError):
        dev.verify_adapter(arm, {**c, "adapter": str(dev.ROOT)})
    assert dev.ASSIGNMENTS == (("sft_306", "grpo_40", "grpo_120"), ("grpo_80", "grpo_160"))
    r = c["retrieval"]
    assert r["device"] == "cpu" and r["mode"] == "hybrid" and r["reranker_dtype"] == "torch.float32"
    assert c["device"] == r["reranker_device"] == ("cuda:1" if step in {"80", "160"} else "cuda:0")
    assert (
        c["threads"],
        c["decoding"],
        c["max_new_tokens"],
        c["max_context_tokens"],
        c["max_tool_calls"],
        c["protocol_version"],
        c["local_tool_catalog"],
        c["automatic_retries"],
    ) == (4, "greedy", 4096, 16384, 8, "v2", "indexed_products_v1", 0)


def test_cache_atomic_shared(tmp_path, monkeypatch):
    calls = []
    replaced = []
    original = os.replace

    def replace(src, dst):
        assert str(src).endswith(".tmp") and not Path(dst).exists()
        replaced.append(dst)
        original(src, dst)

    monkeypatch.setattr(os, "replace", replace)

    def fetch(url, **kw):
        calls.append(url)
        time.sleep(0.02)
        return {"status": 200, "headers": {}, "body": b"shared"}

    def request(_):
        return dev.SharedTransport(tmp_path, fetch)("https://example.invalid", method="POST", body="x")

    with ThreadPoolExecutor(4) as pool:
        assert all(r["body"] == b"shared" for r in pool.map(request, range(8)))
    assert len(calls) == len(replaced) == 1
    assert not list(tmp_path.glob("*.tmp"))
    assert (
        dev.ab.RecordedTransport(tmp_path, None)("https://example.invalid", method="POST", body=b"x")["body"]
        == b"shared"
    )


@pytest.mark.parametrize(("job", "limit"), [("extraction", 50), ("calibration", 240)])
def test_durable_budget(tmp_path, job, limit):
    api = object.__new__(dev.Metered)
    api.root, api.job = tmp_path, job
    (tmp_path / "reservations.jsonl").write_text("{}\n" * (limit - 1))
    assert api.reserve("key") == limit
    with pytest.raises(RuntimeError, match="budget"):
        api.reserve("key")
    assert api.count() == limit


def test_metrics_and_tiebreak():
    fn = {"function": {"name": "search_docs", "arguments": {"query": "foo"}}}
    labels = {"F": 1, "C": 1, "D": 1, "P": 0.2, "P_early_stop": 0.05, "X": 0, "X_mechanical": 0}
    records = [
        {
            "score": reward.result(v, b, decision={"ungrounded_claims": [1] if v == "X" else []}),
            "executed_tool_calls": {"search_docs": 2},
            "messages": [{"tool_calls": [fn, fn]}],
            "usage": {"input_tokens": 9},
            "latency_seconds": 3,
        }
        for v, b in labels.items()
    ]
    m = dev.summarize(records)
    assert m["complete_rate"] == 3 / 7 and m["partial_rate"] == 1 / 7 and m["mechanical_pass_rate"] == 6 / 7
    assert m["ungrounded_claims_rate"] == 1 / 7 and m["X_mech"] == m["X_sem"] == 1
    assert m["mean_base_reward"] == m["mean_final_reward"] == pytest.approx(3.25 / 7)
    assert (m["tool_calls"], m["repeated_calls"], m["mean_input_tokens"], m["mean_seconds"]) == (14, 7, 9, 3)
    arms = {a: {k: m.copy() for k in ("overall", *dev.ab.PROJECTS)} for a in dev.WEIGHTS}
    arms["grpo_40"]["mcp"]["complete_rate"] = 0
    arms["grpo_80"]["overall"]["tool_calls"] = 15
    assert dev.select(arms) == ["grpo_120", "grpo_160", "grpo_80", "grpo_40"]
    arms["grpo_80"]["overall"]["mean_base_reward"] = 0.6
    assert dev.select(arms)[0] == "grpo_80"
    arms["grpo_40"]["overall"]["complete_rate"] = 0.5
    assert dev.select(arms)[0] == "grpo_40"
    records[0]["score"]["verdict"] = "INVALID"
    with pytest.raises(ValueError):
        dev.summarize(records)


def test_synthetic_blind_score_and_reports(tmp_path, monkeypatch):
    monkeypatch.setattr(dev, "OUT", tmp_path)
    calls = []

    class Fake:
        model = "offline"

        def __init__(self, job):
            assert job == "calibration"

        def count(self):
            return len(calls)

        def attempt(self, i):
            assert i == 0
            return self

        def __call__(self, system, payload):
            assert set(payload) == {
                "question",
                "kind",
                "requirements",
                "observed_documents",
                "tools_used",
                "final",
            }
            calls.append(payload)
            return {
                "material_error": False,
                "scope_or_version_error": False,
                "ungrounded_claims": [],
                "checks": [
                    {
                        "id": "r1",
                        "answered": True,
                        "supported": True,
                        "available_in_observed": False,
                        "evidence_ids": [],
                    }
                ],
            }

    monkeypatch.setattr(dev, "Metered", Fake)
    tasks = [
        {"id": str(i), "question": "example", "project": "mcp" if i <= 18 else "sentence-transformers"}
        for i in range(1, 41)
    ]
    path = tmp_path / "dev_rubrics.jsonl"
    path.write_text(
        "".join(
            json.dumps({**t, "kind": "direct", "requirements": [{"id": "r1", "text": "example"}]}) + "\n"
            for t in tasks
        )
    )
    monkeypatch.setattr(dev, "RUBRIC_SHA", dev.sha(path))
    dev.write(tmp_path / "rubric_lock.json", {"sha256": dev.RUBRIC_SHA})
    dev.write(tmp_path / "plan.json", {})
    for arm, h in dev.WEIGHTS.items():
        for i, t in enumerate(tasks, 1):
            valid = i != 2
            dev.write(
                dev.task_dir(arm, i) / "result.json",
                {
                    **t,
                    "arm": arm,
                    "number": i,
                    "adapter_sha256": h,
                    "http_requests": 0,
                    "transport": [],
                    "stop_reason": "final",
                    "mechanical_validation": {"valid": valid, "errors": []},
                    "messages": [
                        {
                            "role": "assistant",
                            "content": json.dumps({"answer": "ok", "abstain": False, "citations": []}),
                        }
                    ],
                    "executed_tool_calls": {},
                    "usage": {"input_tokens": 10},
                    "latency_seconds": 1,
                },
            )
    dev.score_all(tasks)
    assert len(calls) == 195
    summary = dev.read(tmp_path / "selection_summary.json")
    assert summary["trajectories"] == 200 and summary["recommended_checkpoint"] == "grpo_40"
    for groups in summary["arms"].values():
        assert groups["mcp"]["n"] == 18 and groups["sentence-transformers"]["n"] == 22
        assert groups["overall"]["D"] == 39 and groups["overall"]["X_mech"] == 1
    assert (tmp_path / "DEV_SELECTION_REPORT.md").read_text().count("## ") == 3
    for name, h in dev.read(tmp_path / "complete.json")["files"].items():
        assert dev.sha(tmp_path / name) == h


@pytest.mark.parametrize("code", [0, 1])
def test_join_requires_both_success(tmp_path, monkeypatch, code):
    monkeypatch.setattr(dev, "OUT", tmp_path)
    launched = []

    class Worker:
        def __init__(self, cmd, env, **kwargs):
            rank = len(launched)
            self.pid = 100 + rank
            self.code = code if rank else 0
            assert cmd[-1] == env["CUDA_VISIBLE_DEVICES"] == str(rank)
            assert env["OMP_NUM_THREADS"] == "4"
            launched.append(rank)

        def poll(self):
            assert launched == [0, 1]
            return self.code

        def wait(self):
            return self.code

    monkeypatch.setattr(dev.subprocess, "Popen", Worker)
    if code:
        with pytest.raises(RuntimeError, match="Worker failure"):
            dev.launch()
        assert not (tmp_path / "joined.json").exists()
    else:
        dev.launch()
        assert dev.read(tmp_path / "joined.json")["exit_codes"] == [0, 0]
