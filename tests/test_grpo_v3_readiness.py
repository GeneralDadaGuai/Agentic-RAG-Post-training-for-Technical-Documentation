"""Readiness may pass only on complete, unchanged, passing evidence."""
import json
from pathlib import Path

import pytest

from verify_grpo_v3_readiness import file_hash, verify


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def fixture(tmp_path):
    root = tmp_path
    pilot = root / "outputs/data-expansion-v5/grpo-v3-pilot-v1"
    files = [
        "src/techrag/training.py", "src/techrag/reward_v3_bridge.py",
        "src/techrag/rewards_v3.py", "src/techrag/semantic_review_adapter.py",
        "src/techrag/online_reward_review.py", "src/techrag/quote_support_review.py",
        "src/techrag/reward_data.py", "scripts/verify_grpo_v3_readiness.py",
        "tests/test_rewards_v3.py", "tests/test_reward_v3_bridge.py",
        "tests/test_reward_v3_callback.py", "tests/test_reward_v3_regressions.py",
        "tests/test_online_reward_review.py", "tests/test_semantic_review_adapter.py",
        "tests/test_reward_data.py", "tests/test_trace_groups.py",
        "tests/test_grpo_v3_readiness.py",
        "outputs/data-expansion-v5/sft-v1/sft/adapter_model.safetensors",
        "outputs/data-expansion-v5/sft-v1/sft/adapter_config.json",
    ]
    for name in files:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("frozen fixture", encoding="utf-8")
    save(pilot / "grpo_config.json", {"reward": {"variant": "grounded_v3"}})
    for name in ("train.jsonl", "dev.jsonl"):
        save(pilot / "data" / name, {"id": name})
    save(pilot / "data/manifest.json", {
        "checks_passed": True,
        "source_locks": {"src/techrag/reward_data.py": file_hash(root / "src/techrag/reward_data.py")},
        "output_sha256": {name: file_hash(pilot / "data" / name) for name in ("train.jsonl", "dev.jsonl")},
    })
    xml = pilot / "tests/reward-tests.xml"
    xml.parent.mkdir(parents=True, exist_ok=True)
    xml.write_text('<testsuites><testsuite tests="1" failures="0" errors="0" skipped="0"><testcase name="passing"/></testsuite></testsuites>')
    save(pilot / "tests/callback_distributed_smoke.json", {
        "status": "passed", "world_size": 2, "backend": "gloo/cpu",
        "provider_calls_by_rank": [1, 0], "provider_exception_synchronized": True,
        "local_schema_exception_synchronized": True, "model_loaded": False,
        "optimizer_updates": 0, "external_requests": 0,
    })
    save(pilot / "calibration-v2/manifest.json", {
        "cases": 2, "expected_successes": 1, "request_cap": 1,
        "source_sha256": {"src/techrag/online_reward_review.py": file_hash(root / "src/techrag/online_reward_review.py")},
    })
    save(pilot / "calibration-v2/summary.json", {
        "status": "passed", "cases": 2, "passed_cases": 2, "positive_cases": 1,
        "false_successes": 0, "missed_successes": 0, "unexpected_unknowns": 0,
        "optimizer_updates": 0, "provider": {"requests_total": 1},
    })
    files += [str((pilot / name).relative_to(root)) for name in (
        "grpo_config.json", "data/train.jsonl", "data/dev.jsonl",
        "tests/reward-tests.xml", "tests/callback_distributed_smoke.json",
    )]
    save(pilot / "readiness-manifest.json", {"source_sha256": {name: file_hash(root / name) for name in files}})
    return root, pilot


def test_complete_frozen_evidence_passes(tmp_path):
    root, pilot = fixture(tmp_path)
    result = verify(pilot, root=root)
    assert result["status"] == "passed" and result["ready_for_training"]
    assert result["external_requests"] == result["optimizer_updates"] == 0


@pytest.mark.parametrize("field", ["false_successes", "missed_successes", "unexpected_unknowns"])
def test_calibration_error_cannot_hide_behind_passed_status(tmp_path, field):
    root, pilot = fixture(tmp_path)
    path = pilot / "calibration-v2/summary.json"
    summary = json.loads(path.read_text())
    summary[field] = 1
    save(path, summary)
    result = verify(pilot, root=root)
    assert not result["ready_for_training"]
    assert "calibration_" + field in {b["code"] for b in result["blockers"]}


@pytest.mark.parametrize("damage", ["zero_tests", "missing_smoke", "smoke_failed", "source_drift",
                                   "missing_manifest", "missing_required_lock", "missing_live_result"])
def test_incomplete_or_changed_evidence_blocks(tmp_path, damage):
    root, pilot = fixture(tmp_path)
    if damage == "zero_tests":
        (pilot / "tests/reward-tests.xml").write_text(
            '<testsuites><testsuite tests="0" failures="0" errors="0" skipped="0"/></testsuites>')
    elif damage == "missing_smoke":
        (pilot / "tests/callback_distributed_smoke.json").unlink()
    elif damage == "smoke_failed":
        path = pilot / "tests/callback_distributed_smoke.json"
        smoke = json.loads(path.read_text())
        smoke["provider_calls_by_rank"] = [1, 1]
        save(path, smoke)
    elif damage == "source_drift":
        (root / "src/techrag/online_reward_review.py").write_text("changed source")
    elif damage == "missing_manifest":
        (pilot / "readiness-manifest.json").unlink()
    elif damage == "missing_required_lock":
        path = pilot / "readiness-manifest.json"
        manifest = json.loads(path.read_text())
        del manifest["source_sha256"]["src/techrag/training.py"]
        save(path, manifest)
    elif damage == "missing_live_result":
        (pilot / "calibration-v2/summary.json").unlink()
    result = verify(pilot, root=root)
    assert result["status"] == "blocked" and result["blockers"]


def test_new_calibration_directory_requires_its_own_completed_evidence(tmp_path):
    root, pilot = fixture(tmp_path)
    result = verify(pilot, root=root, calibration_dir="calibration-v3")
    assert not result["ready_for_training"]
    assert any(b["code"] == "missing_file" and "calibration-v3" in b["detail"]
               for b in result["blockers"])


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_grpo_v3_readiness

    return run_grpo_v3_readiness


def test_probe_cohort_is_public_stratified_and_train_only(probe):
    from collections import Counter

    pool = [
        {
            "id": str(i),
            "split": "train",
            "question": "q",
            "project": str(i % 6),
            "route": route,
            "kind": "missing_private"
            if route == "clarification"
            else "direct"
            if route == "direct"
            else "answerable",
            "requirements": ["private"],
        }
        for i, route in enumerate(["local"] * 50 + ["mixed"] * 50 + ["clarification"] * 20 + ["direct"] * 8)
    ]
    sample = probe.select(pool)
    assert sample == probe.select(pool)
    assert Counter(t["route"] for t in sample) == probe.QUOTAS
    assert len({t["project"] for t in sample}) == 6
    assert all(set(t) == {"id", "question", "project"} for t in probe.public(sample))
    pool[0]["split"] = "dev"
    with pytest.raises(ValueError):
        probe.select(pool)


def test_probe_rejects_digest_drift(probe, tmp_path):
    path = tmp_path / "pool"
    path.write_text("a")
    locks = {path: probe.sha(path)}
    probe.check_files(locks)
    path.write_text("b")
    with pytest.raises(ValueError, match="SHA256"):
        probe.check_files(locks)


def test_native_mask_rejects_one_token_leak_and_dropped_action(probe):
    class Tokenizer:
        eos_token_id = 9

        def encode(self, text, **kwargs):
            assert text.count("<tool_response>") == 2
            return [6, 7, 8]

    tokenizer = Tokenizer()
    action = {"role": "assistant", "tool_calls": [{"function": {}}]}
    tool = {"role": "tool", "content": "body"}
    final = {"role": "assistant", "content": "answer"}
    messages = [action, tool, tool, final]
    ids = [1, 9, 6, 7, 8, 2, 9]
    mask = [1, 1, 0, 0, 0, 1, 1]
    assert probe.mask_ok(tokenizer, ids, mask, messages)
    assert probe.mask_ok(tokenizer, [2, 9], [1, 1], [final])
    for i in range(len(mask)):
        changed = mask.copy()
        changed[i] ^= 1
        assert not probe.mask_ok(tokenizer, ids, changed, messages)
    assert not probe.mask_ok(tokenizer, ids, mask[:-1], messages)
    assert not probe.mask_ok(tokenizer, ids, [1] * len(ids), messages)


def test_probe_concurrent_ledger_cap_survives_restart(probe, tmp_path):
    judge = object.__new__(probe.Judge)
    judge.root, judge.job = tmp_path, "readiness"
    with probe.ThreadPoolExecutor(8) as pool:
        numbers = list(pool.map(judge.reserve, map(str, range(80))))
    assert sorted(numbers) == list(range(1, 81))
    second = object.__new__(probe.Judge)
    second.root, second.job = tmp_path, "readiness"
    with pytest.raises(RuntimeError, match="exhausted"):
        second.reserve("81")
    assert len(probe.load_rows(tmp_path / "reservations.jsonl")) == 80


def test_probe_judge_cache_and_no_timeout_retry(probe, monkeypatch, tmp_path):
    import grpo_v3_api
    import httpx

    monkeypatch.setattr(
        grpo_v3_api,
        "load_teacher_environment",
        lambda *_: {
            "TEACHER_API_KEY": "test",
            "TEACHER_MODEL": "mock",
            "TEACHER_BASE_URL": "https://api.deepseek.com/v1",
        },
    )
    judge = probe.Judge(tmp_path)

    def fake(url, json):
        if "timeout" in json["messages"][0]["content"]:
            raise httpx.ReadTimeout("mock")
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={"choices": [{"finish_reason": "stop", "message": {"content": "{}"}}]},
        )

    monkeypatch.setattr(judge.client, "post", fake)
    with probe.ThreadPoolExecutor(4) as pool:
        assert list(pool.map(lambda _: judge("ok", {}), range(4))) == [{}] * 4
    with pytest.raises(ValueError, match="ReadTimeout"):
        judge("timeout", {})
    assert len(probe.load_rows(tmp_path / "api_usage.jsonl")) == 2
    judge.client.close()


def test_probe_gates_and_quarantine(probe):
    from report_grpo_v3_readiness import gates, group_stats

    assert all(gates(6, 3, 2, 40, 64).values())
    assert not any(gates(5, 4, 2, 39, 63).values())
    assert not gates(6, 0, 0, 0, 64)["invalid_judge"]
    group = {
        "task_id": "a",
        "route": "mixed",
        "seconds": 1,
        "rollouts": [
            {
                "sample": i,
                "base_reward": 1,
                "final_reward": 1 if i else 0.97,
                "mask_ok": True,
                "truncated": False,
                "verdict": "F",
            }
            for i in range(4)
        ],
    }
    _, stats = group_stats([group])
    assert stats["mixed"]["shaping_only"] == stats["total"]["eligible_final_diff"] == 1
    assert stats["total"]["base_diff"] == 0
    group["rollouts"][0].update(verdict="INVALID", base_reward=0, final_reward=0)
    _, stats = group_stats([group])
    assert stats["total"]["base_diff"] == 1
    assert stats["total"]["eligible_final_diff"] == 0
    group["rollouts"].pop()
    with pytest.raises(ValueError):
        group_stats([group])


def test_probe_reports_overlapping_penalty_triggers(probe):
    from agentic_grpo_reward_v3 import efficiency_penalty
    from report_grpo_v3_readiness import penalty_causes

    messages = []
    for i in [1, 2, 3, 3]:
        call = {"name": "search_docs", "arguments": {"query": str(i)}}
        messages.extend(
            [{"role": "assistant", "tool_calls": [call]}, {"role": "tool", "content": '{"status":"empty"}'}]
        )
    assert penalty_causes(messages) == {
        "repeated_calls": 1,
        "calls_over_three": 1,
        "bad_results_after_first": 3,
    }
    assert efficiency_penalty(messages) == 0.07


def test_probe_offline_replay_has_no_network_fallback(probe, tmp_path):
    from report_grpo_v3_readiness import OfflineJudge

    save(tmp_path / "started.json", {"judge": "test"})
    (tmp_path / "cache/calibration").mkdir(parents=True)
    judge = OfflineJudge(tmp_path)
    with pytest.raises(RuntimeError, match="Missing cached judgment"):
        judge("system", {"question": "unknown"})
    assert not (tmp_path / "reservations.jsonl").exists()


def test_probe_tiers_and_zero_diff_shaping(probe, monkeypatch):
    import report_grpo_v3_readiness as report

    monkeypatch.setattr(report, "estimate", lambda _: {})
    groups = []
    for route, count in probe.QUOTAS.items():
        for _ in range(count):
            samples = [
                {
                    "sample": i,
                    "mask_ok": True,
                    "truncated": False,
                    "verdict": "F",
                    "base_reward": 1.0,
                    "final_reward": 1.0,
                    "efficiency_penalty": 0.0,
                    "model_tokens": 10,
                    "observation_tokens": 0,
                    "messages": [],
                }
                for i in range(4)
            ]
            samples[0].update(
                verdict="X",
                base_reward=0.0,
                final_reward=0.0,
                decision={"ungrounded_claims": [{"category": "a"}, {"category": "b"}]},
            )
            samples[1].update(verdict="X_mechanical", base_reward=0.0, final_reward=0.0)
            groups.append(
                {
                    "task_id": str(len(groups)),
                    "route": route,
                    "rollouts": samples,
                    "seconds": 10,
                    "generation_seconds": 8,
                    "judge_seconds": 1,
                    "transport": [],
                }
            )
    result = report.summarize(groups, [{"seconds": 1}] * 48, 160.0)
    assert result["passed"] and result["mechanical_pass"] == 48
    assert result["verdicts"]["X_semantic"] == result["ungrounded_blocked"] == 16
    assert result["full_credit"]["unpenalized"] == 32
    assert result["differences"]["total"]["shaping_only"] == 0
    assert result["judge"]["cache_hits"] == 0
