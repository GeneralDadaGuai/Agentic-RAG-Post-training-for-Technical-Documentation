"""Metered DeepSeek JSON transport shared by the two authorized prep jobs."""

import fcntl
import hashlib
import json
import time
from pathlib import Path

import httpx
from adaptive_sft_environment import load_teacher_environment

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/agentic-grpo-v3-prep"


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def usage(job, root=OUT):
    path = root / "api_usage.jsonl"
    return (
        [r for r in map(json.loads, path.read_text().splitlines()) if r["job"] == job]
        if path.exists()
        else []
    )


class DeepSeek:
    def __init__(self, job, root=OUT):
        if job not in {"calibration", "extraction"}:
            raise ValueError(job)
        env = load_teacher_environment(ROOT, {})
        self.job, self.root = job, root
        self.model = env["TEACHER_MODEL"]
        self.url = env["TEACHER_BASE_URL"].rstrip("/") + "/chat/completions"
        if self.url != "https://api.deepseek.com/v1/chat/completions":
            raise ValueError("Unexpected endpoint")
        self.client = httpx.Client(
            headers={"Authorization": " ".join(("Bearer", env["TEACHER_API_KEY"]))},
            timeout=6 if job == "calibration" else 35,
        )
        self.cache = root / "cache" / job
        self.cache.mkdir(parents=True, exist_ok=True)

    def reserve(self, key):
        # A crash can consume a slot but can never restore a paid request.
        with (self.root / "reservations.jsonl").open("a+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            f.seek(0)
            rows = [json.loads(line) for line in f]
            if len(rows) >= 360 or sum(r["job"] == self.job for r in rows) >= 180:
                raise RuntimeError("DeepSeek request budget exhausted")
            number = len(rows) + 1
            f.write(json.dumps({"job": self.job, "key": key, "request": number}) + "\n")
            f.flush()
            return number

    def __call__(self, system, payload):
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {
                    "role": "user",
                    "content": json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
                },
            ],
            "temperature": 0,
            "max_tokens": 1100,
            "thinking": {"type": "disabled"},
            "response_format": {"type": "json_object"},
        }
        key = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        path = self.cache / (key + ".json")
        with path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if path.exists():
                result = json.loads(path.read_text())
            else:
                record = {
                    "job": self.job,
                    "key": key,
                    "request": self.reserve(key),
                    "model": self.model,
                    "usage": None,
                }
                start = time.monotonic()
                try:
                    response = self.client.post(self.url, json=body)
                    record["http_status"] = response.status_code
                    response.raise_for_status()
                    data = response.json()
                    record.update(usage=data.get("usage"), response_model=data.get("model"))
                    choice = data["choices"][0]
                    record["finish_reason"] = choice["finish_reason"]
                    result = {"content": choice["message"]["content"], "finish": choice["finish_reason"]}
                    save(path, result)
                except Exception as exc:
                    record["error"] = type(exc).__name__
                    raise
                finally:
                    record["seconds"] = time.monotonic() - start
                    with (self.root / "api_usage.jsonl").open("a") as f:
                        fcntl.flock(f, fcntl.LOCK_EX)
                        f.write(json.dumps(record) + "\n")
            if result["finish"] != "stop":
                raise ValueError("incomplete JSON response")
            return json.loads(result["content"])
