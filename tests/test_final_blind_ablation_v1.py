"""Offline checks only. Fake generations and API replies stay in pytest temporary directories."""

import json
import sys
import threading
from collections import Counter
from pathlib import Path

import httpx
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import agentic_grpo_reward_v3 as reward
import run_final_blind_ablation_v1 as f

from techrag.adaptive_protocol import SYSTEM_V2


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(f, "OUT", tmp_path)
    monkeypatch.setattr(httpx.Client, "send", lambda *_a, **_k: pytest.fail("network access"))
    return tmp_path


def test_cohort_and_reference_integrity(blind_bundle):
    tasks, refs, routes, keep = f.cohort()
    assert len(tasks) == 59 and Counter(routes.values()) == {
        "local": 33,
        "mixed": 12,
        "clarification": 9,
        "direct": 5,
    }
    assert len(keep) == 56
    for a, b in f.read(f.BLIND / "manifest.json")["internal_duplicate_question_groups"]:
        assert a in keep and b not in keep
    for ref in refs[45:]:
        r = f.supplemental(ref)
        assert r["requirements"] == [{"id": "r1", "text": ref["reference_answer"]}]
        assert r["kind"] == ("missing_private" if ref["category"] == "clarification" else "direct")
        with pytest.raises(ValueError):
            f.supplemental({**ref, "reference_answer": " "})


def test_assignment_and_controls():
    assert f.ASSIGNMENTS == (
        ("base_single_rag", "sft_306_sparse", "grpo_160_armc"),
        ("base_agent_sparse", "sft_306_armc"),
    )
    assert Counter(a for group in f.ASSIGNMENTS for a in group) == Counter(f.ARMS)
    assert len(set(f.ARMS)) == 5
    configs = {a: f.config(a) for a in f.ARMS}
    for a, c in configs.items():
        assert c["device"] == ("cuda:0" if a in f.ASSIGNMENTS[0] else "cuda:1")
        assert (
            c["model"],
            c["base_dtype"],
            c["seed"],
            c["decoding"],
            c["max_new_tokens"],
            c["max_context_tokens"],
            c["protocol_version"],
            c["automatic_retries"],
            c["threads"],
        ) == (str(f.ROOT / "models/Qwen3-8B"), "torch.bfloat16", 20261221, "greedy", 4096, 16384, "v2", 0, 4)
        assert c["index"] == str(f.INDEX) and c["retrieval"]["top_k"] == 2
        assert c["single"] == (a == f.SINGLE)
        if c["single"]:
            assert c["web"] is None and c["max_tool_calls"] == 1
        else:
            assert c["max_tool_calls"] == 8 and c["web"] == configs[f.BASE]["web"]
        if a in (f.SINGLE, f.BASE):
            assert c["adapter"] is c["adapter_sha256"] is None
        else:
            assert c["adapter"].endswith("checkpoint-160" if a == f.GRPO else "checkpoint-306")
        r = c["retrieval"]
        if a in (f.HYBRID, f.GRPO):
            assert (r["device"], r["mode"], r["reranker_device"], r["reranker_dtype"]) == (
                "cpu",
                "hybrid",
                c["device"],
                "torch.float32",
            )
            assert r["embedding_model"].endswith("/bge-m3") and r["reranker_model"].endswith(
                "/bge-reranker-v2-m3"
            )
        else:
            assert r["mode"] == "sparse" and not r["embedding_model"] and not r["reranker_model"]
    assert configs[f.BASE]["retrieval"] == configs[f.SFT]["retrieval"]
    assert configs[f.SFT]["adapter"] == configs[f.HYBRID]["adapter"]
    with pytest.raises(ValueError):
        f.config("grpo_120")


@pytest.mark.parametrize("arm", f.ARMS)
def test_weight_verification(arm, checkpoints):
    c = f.config(arm)
    f.verify_adapter(arm, c)
    with pytest.raises(ValueError):
        f.verify_adapter(arm, {**c, "adapter_sha256": "0" * 64})
    with pytest.raises(ValueError):
        f.verify_adapter(arm, {**c, "adapter": "/tmp/other"})


def test_tampering_and_one_shot(isolated, monkeypatch):
    assert f.sha(f.REWARD) == "61bfc7ce59fd8c26fad1793db01702a71e0d5765b0aaf67099d380fbcf46d481"
    fake = isolated / "reward.py"
    fake.write_text("changed")
    monkeypatch.setattr(f, "REWARD", fake)
    with pytest.raises(ValueError, match="SHA256"):
        f.verify_frozen()
    f.write(isolated / "plan.json", {})
    with pytest.raises(ValueError, match="post-inference"):
        f.freeze()
    with pytest.raises(ValueError, match="already started"):
        f.run()


@pytest.mark.parametrize(("job", "cap"), [("extraction", 65), ("calibration", 320)])
def test_persistent_request_limit(isolated, job, cap):
    api = object.__new__(f.Metered)
    api.job, api.root = job, isolated
    (isolated / "reservations.jsonl").write_text("{}\n" * (cap - 1))
    assert api.reserve("test") == cap
    with pytest.raises(RuntimeError, match="budget"):
        api.reserve("test")
    assert api.count() == cap


def test_balance_blocks_requests(blind_bundle, isolated, monkeypatch):
    monkeypatch.setattr(f, "available", lambda api: False)
    monkeypatch.setattr(f, "Metered", lambda job: None)
    with pytest.raises(RuntimeError, match="balance"):
        f.freeze()
    assert not (isolated / "blind_rubrics.jsonl").exists()


def test_no_retry_on_payment_failure(isolated, monkeypatch):
    api = object.__new__(f.Metered)
    api.blocked = threading.Event()
    calls = []

    def reject(*_):
        calls.append(1)
        raise httpx.HTTPStatusError("payment", request=None, response=httpx.Response(402))

    monkeypatch.setattr(f.DeepSeek, "__call__", reject)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="Teacher"):
            api("system", {})
    assert len(calls) == 1


class FakeBackend:
    def __init__(self, more=False):
        self.usage = {"input_tokens": 100, "output_tokens": 1}
        self.seen = []
        self.more = more

    def generate(self, messages, tools):
        self.seen.append((messages.copy(), tools))
        self.usage["input_tokens"] += 17
        if self.more:
            return {"tool_calls": [{"function": {"name": "search_web", "arguments": {}}}]}
        return {"content": json.dumps({"answer": "ok", "abstain": False, "citations": []})}


@pytest.mark.parametrize("more", [False, True])
def test_one_local_search_even_if_model_requests_more(more):
    calls = []

    def search_docs(query):
        calls.append(query)
        return json.dumps({"documents": [{"chunk_id": str(i), "text": "body"} for i in range(3)]})

    model = FakeBackend(more)
    r = f.infer("raw question", model, [search_docs], f.config(f.SINGLE))
    assert len(model.seen) == 1 and calls == ["raw question"]
    messages, tools = model.seen[0]
    assert not tools and messages[0]["content"].startswith(SYSTEM_V2)
    assert messages[-1]["name"] == "search_docs"
    assert len(json.loads(messages[-1]["content"])["documents"]) == 2
    assert r["mechanical_validation"]["valid"] is not more
    assert r["executed_tool_calls"] == {"search_docs": 1} and r["usage"]["input_tokens"] == 17


def test_general_receives_only_question_and_four_mcp_tools(blind_bundle, isolated):
    cfg = f.config(f.BASE)
    retriever = f.ab.TimedRetriever(f.INDEX, cfg["retrieval"], count_tokens=len)
    tools = f.ab.project_tools("mcp", {"mcp": retriever}, None, len, isolated, cfg["local_tool_catalog"])
    assert tuple(t.__name__ for t in tools) == f.ab.TOOLS and "Task project: mcp" in tools[0].__doc__
    for arm in f.ARMS[1:]:
        model = FakeBackend()
        r = f.infer("synthetic user text", model, tools, f.config(arm))
        assert model.seen == [
            (
                [
                    {"role": "system", "content": SYSTEM_V2},
                    {"role": "user", "content": "synthetic user text"},
                ],
                tools,
            )
        ]
        assert not r["executed_tool_calls"]


def test_metrics_and_paired_resampling():
    fn = {"function": {"name": "search_docs", "arguments": {"query": "test"}}}
    labels = {"F": 1, "C": 1, "D": 1, "P": 0.2, "P_early_stop": 0.05, "X": 0, "X_mechanical": 0}
    records = [
        {
            "score": reward.result(v, b, decision={"ungrounded_claims": [1] if v == "X" else []}),
            "executed_tool_calls": {"search_docs": 2},
            "messages": [{"tool_calls": [fn, fn]}],
            "usage": {"input_tokens": 7},
            "latency_seconds": 2,
        }
        for v, b in labels.items()
    ]
    m = f.summarize(records)
    assert (m["complete_rate"], m["acceptable_rate"], m["partial_rate"], m["mechanical_pass_rate"]) == (
        3 / 7,
        4 / 7,
        1 / 7,
        6 / 7,
    )
    assert m["X_mech"] == m["X_sem"] == m["ungrounded_claims"] == 1
    assert m["mean_base_reward"] == m["mean_final_reward"] == pytest.approx(3.25 / 7)
    assert (
        m["repeated_calls"] == 7
        and m["tool_calls"] == 14
        and m["mean_input_tokens"] == 7
        and m["mean_seconds"] == 2
    )
    a = {k: records[0 if k < 14 else 5] for k in range(20)}
    b = {k: records[0 if k >= 10 else 5] for k in reversed(range(20))}
    p = f.paired(a, b, list(range(20)))
    assert (p["wins"], p["losses"], p["ties"], p["delta_pp"]) == (10, 6, 4, 20)
    rng = np.random.default_rng(20261221)
    delta = np.array([1] * 10 + [0] * 4 + [-1] * 6)
    values = delta[rng.integers(0, 20, (2000, 20))].mean(axis=1) * 100
    assert p["ci95_pp"] == pytest.approx(np.percentile(values, [2.5, 97.5]))
    assert f.paired(a, a, list(a))["ci95_pp"] == [0, 0]


def test_synthetic_freeze_and_295_blind_scores(blind_bundle, isolated, monkeypatch):
    calls = {"extraction": [], "calibration": []}

    class Fake:
        model = "offline"

        def __init__(self, job):
            self.job = job

        def count(self):
            return len(calls[self.job])

        def attempt(self, i):
            assert i == 0
            return self

        def __call__(self, system, payload):
            calls[self.job].append(1)
            if self.job == "extraction":
                assert "reference_answer" in payload
                return {"requirements": [{"text": "synthetic"}]}
            assert set(payload) == {
                "question",
                "kind",
                "requirements",
                "observed_documents",
                "tools_used",
                "final",
            }
            ids = ["a"] if payload["kind"] == "answerable" else []
            return {
                "material_error": False,
                "scope_or_version_error": False,
                "ungrounded_claims": [],
                "checks": [
                    {
                        "id": "r1",
                        "answered": True,
                        "supported": True,
                        "available_in_observed": bool(ids),
                        "evidence_ids": ids,
                    }
                ],
            }

    monkeypatch.setattr(f, "Metered", Fake)
    monkeypatch.setattr(f, "available", lambda api: True)
    f.freeze()
    info, _data = f.verify_frozen()
    assert info["kinds"] == {"answerable": 45, "missing_private": 9, "direct": 5} and info["requests"] == 45
    with pytest.raises(ValueError):
        f.freeze()
    lock = isolated / "rubric_lock.json"
    f.write(isolated / "plan.json", {"rubric_sha256": info["sha256"], "lock_sha256": f.sha(lock)})
    f.write(isolated / "joined.json", {"exit_codes": [0, 1]})
    with pytest.raises(ValueError, match="Scoring gate"):
        f.score_all()
    f.write(isolated / "joined.json", {"exit_codes": [0, 0]})
    for arm in f.ARMS:
        c = f.config(arm)
        for i, t in enumerate(f.public_tasks(), 1):
            local = arm == f.SINGLE or t["project"] == "mcp"
            msgs = (
                [
                    {
                        "role": "tool",
                        "name": "search_docs",
                        "content": json.dumps({"documents": [{"chunk_id": "a", "text": "synthetic"}]}),
                    }
                ]
                if local
                else []
            )
            msgs.append(
                {
                    "role": "assistant",
                    "content": json.dumps({"answer": "synthetic", "abstain": False, "citations": []}),
                }
            )
            ok = not (arm == f.GRPO and i == 1)
            record = {
                **t,
                "arm": arm,
                "number": i,
                "device": c["device"],
                "adapter_sha256": c["adapter_sha256"],
                "protocol_version": "v2",
                "stop_reason": "final",
                "messages": msgs,
                "transport": [],
                "http_requests": 0,
                "tools": [],
                "generation_metadata": [{}],
                "mechanical_validation": {"valid": ok, "errors": []},
                "executed_tool_calls": {"search_docs": 1} if local else {},
                "usage": {"input_tokens": 7},
                "latency_seconds": 2,
            }
            f.write(f.task_dir(arm, i) / "result.json", record)
    f.score_all()
    result = f.read(isolated / "ablation_summary.json")
    assert result["trajectories"] == 295 and result["judge_requests"] == 294
    assert result["arms"][f.SINGLE]["direct"]["zero_call_rate"] == 0
    assert result["arms"][f.GRPO]["direct"]["direct_zero_correct_rate"] == 1
    assert result["arms"][f.BASE]["clarification"]["clarification_accuracy"] == 1
    assert result["arms"][f.GRPO]["deduplicated"]["n"] == 56
    assert (
        result["common_solved"]["overall"]["n"] == 58 and result["common_solved"]["deduplicated"]["n"] == 55
    )
    assert len(result["paired"]["overall"]) == 5 and result["paired"]["overall"][2]["losses"] == 1
    assert result["common_solved"]["overall"]["arms"][f.HYBRID]["tool_calls"] == 44
    assert "reviewed=false" in (isolated / "FINAL_ABLATION_REPORT.md").read_text()
    for name, digest in f.read(isolated / "complete.json")["files"].items():
        assert f.sha(isolated / name) == digest
    path = isolated / "blind_rubrics.jsonl"
    path.chmod(0o644)
    path.write_text("modified")
    with pytest.raises(ValueError, match="SHA256"):
        f.verify_frozen()


def test_balance_wakeup_without_inference(blind_bundle, isolated, monkeypatch):
    import io
    from types import SimpleNamespace

    api = SimpleNamespace(client=SimpleNamespace(close=lambda: None), count=lambda: 15)
    ready = iter((False, True))
    monkeypatch.setattr(f, "Metered", lambda job: api)
    monkeypatch.setattr(f, "available", lambda _: next(ready))
    monkeypatch.setattr(f.sys, "stdin", io.StringIO("\n"))

    def wake(*args):
        assert f.read(isolated / "waiting_for_balance.json")["extraction_requests"] == 15
        return ([True], [], [])

    monkeypatch.setattr(f.select, "select", wake)
    assert f.funded_teacher(True) is api
    assert not (isolated / "waiting_for_balance.json").exists()


@pytest.mark.parametrize("code", [0, 1])
def test_worker_join_and_gpu_isolation(isolated, monkeypatch, code):
    launched = []

    class Worker:
        def __init__(self, cmd, env, **kwargs):
            rank = len(launched)
            assert cmd[-2:] == ["--rank", str(rank)]
            assert env["CUDA_VISIBLE_DEVICES"] == str(rank) and env["OMP_NUM_THREADS"] == "4"
            self.pid = 100 + rank
            self.code = code if rank == 1 else 0
            launched.append(self)

        def poll(self):
            return self.code

        def wait(self):
            return self.code

    monkeypatch.setattr(f.subprocess, "Popen", Worker)
    if code:
        with pytest.raises(RuntimeError, match="Worker failure"):
            f.launch()
        assert not (isolated / "joined.json").exists()
    else:
        f.launch()
        assert f.read(isolated / "joined.json")["exit_codes"] == [0, 0]
    assert f.read(isolated / "processes.json")["workers"] == [100, 101]
