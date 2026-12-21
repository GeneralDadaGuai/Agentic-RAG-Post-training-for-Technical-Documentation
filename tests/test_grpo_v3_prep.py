"""Offline tests for request accounting, stop-loss gates and pool boundaries."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import grpo_v3_api as api
from build_grpo_train_hybrid import isolation
from calibrate_grpo_v3 import metrics
from prepare_grpo_v3_pool import public, validate


@pytest.fixture
def transport(tmp_path, monkeypatch):
    monkeypatch.setattr(
        api,
        "load_teacher_environment",
        lambda *_: {
            "TEACHER_MODEL": "mock",
            "TEACHER_BASE_URL": "https://api.deepseek.com/v1",
            "TEACHER_API_KEY": "test",
        },
    )
    client = api.DeepSeek("calibration", tmp_path)
    yield client
    client.client.close()


def test_parallel_cache(transport, monkeypatch, tmp_path):
    def post(url, json):
        assert json["thinking"] == {"type": "disabled"} and json["response_format"] == {"type": "json_object"}
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={
                "choices": [{"message": {"content": '{"ok":true}'}, "finish_reason": "stop"}],
                "usage": {"total_tokens": 15},
            },
        )

    monkeypatch.setattr(transport.client, "post", post)
    with ThreadPoolExecutor(5) as pool:
        assert all(pool.map(lambda _: transport("judge", {"id": 1})["ok"], range(10)))
    assert len(api.usage("calibration", tmp_path)) == 1
    assert api.usage("calibration", tmp_path)[0]["usage"]["total_tokens"] == 15
    transport("changed", {"id": 1})
    assert len(api.usage("calibration", tmp_path)) == 2


def test_failed_request_counted_no_retry(transport, monkeypatch, tmp_path):
    def post(*args, **kw):
        raise httpx.ReadTimeout("timeout")

    monkeypatch.setattr(transport.client, "post", post)
    with pytest.raises(httpx.ReadTimeout):
        transport("judge", {})
    assert len(api.usage("calibration", tmp_path)) == 1
    assert len((tmp_path / "reservations.jsonl").read_text().splitlines()) == 1


@pytest.mark.parametrize("n,other", [(180, 0), (179, 181)])
def test_caps(transport, tmp_path, n, other):
    (tmp_path / "reservations.jsonl").write_text(
        '{"job":"calibration"}\n' * n + '{"job":"extraction"}\n' * other
    )
    with pytest.raises(RuntimeError, match="budget"):
        transport.reserve("test")


def test_gate_boundaries():
    rows = [
        {"name": "g3_s3", "base_reward": 1.0, "expected": 1.0, "verdict": "F", "passed": i < 65}
        for i in range(70)
    ]
    assert metrics(rows)["passed"]
    rows[0]["passed"] = False
    assert not metrics(rows)["passed"]
    rows[0]["passed"] = True
    rows[-1]["expected"] = 0.0
    assert not metrics(rows)["passed"]
    rows[-1].update(base_reward=0.0, verdict="INVALID")
    assert metrics(rows)["passed"]
    rows[-2].update(base_reward=0.0, verdict="INVALID")
    assert not metrics(rows)["passed"]


def test_public_projection_and_normalization():
    row = {"id": "t", "question": "Ａ B?", "project": "vllm"}
    assert public([{**row, "evidence": ["x"], "kind": "direct", "source_id": "private"}]) == [row]
    with pytest.raises(ValueError, match="collision"):
        validate([row, {"question": "ab"}] + [{"question": str(i)} for i in range(126)], {})


def test_document_isolation():
    keys = ["chunk_id", "doc_id", "group", "url", "product", "raw_sha256", "text"]
    train = dict.fromkeys(keys, "train")
    other = dict.fromkeys(keys, "test")
    assert not any(isolation([train], [other]).values())
    with pytest.raises(ValueError):
        isolation([train], [{**other, "text": "train"}])
