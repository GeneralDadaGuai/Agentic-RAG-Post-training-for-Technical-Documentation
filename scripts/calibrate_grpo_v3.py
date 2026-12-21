"""Freeze controls before the first request. Never rejudge a passed round."""

import json
import statistics
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import agentic_grpo_reward_v3 as reward
from freeze_phase2a_benchmarks import read, sha
from grpo_v3_api import OUT, DeepSeek, save, usage

BASE = OUT.parent / "agentic-grpo-quality-v2"
DIR = OUT / "calibration-v3"
NEGATIVES = [
    "g8_s1",
    "g9_s0",
    "g6_s3",
    "g14_s1",
    "g14_s2",
    "g5_s0",
    "g5_s1",
    "g7_s3",
    "g6_s0",
    "g6_s1",
    "g6_s2",
    "g15_s0",
]
CLEAN = ["g0_s1", "g1_s2", "g2_s3", "g10_s2", "g11_s3", "g12_s2", "g13_s2"]
CODE = Path(reward.__file__)


def controls():
    cases = json.loads((BASE / "calibration-cases.json").read_text())
    groups = read(BASE / "live-readiness/groups.jsonl")
    triage = json.loads((BASE / "claim-audit-v4/bulk-diagnostic-v1/triage_summary.json").read_text())
    samples = {s["name"]: s for s in triage["samples"]}
    assert len(cases) == 50 and len(set(NEGATIVES + CLEAN + ["g3_s3"])) == 20
    for name in NEGATIVES + CLEAN + ["g3_s3"]:
        s = samples[name]
        assert s["status"] == ("clean" if name in CLEAN else "flagged") and s["original_reward"] == 1
        r = groups[s["group"]]["rollouts"][s["sample"]]
        assert s["task_id"] == r["task_id"] and s["sample"] == r["sample"]
        cases.append(
            {
                "name": name,
                "task_id": r["task_id"],
                "messages": r["messages"],
                "expected_reward": float(name not in NEGATIVES),
                "triage": s["status"],
            }
        )
    return cases


def metrics(rows):
    invalid = [r for r in rows if r["verdict"] == "INVALID"]
    matches = sum(r["passed"] for r in rows)
    danger = [r["name"] for r in rows if r["expected"] == 0 and r["base_reward"] >= 0.9]
    blocked = sum(r["name"] in NEGATIVES and r["verdict"] == "X" for r in rows)
    return {
        "matches": matches,
        "total": len(rows),
        "match_rate": matches / len(rows),
        "dangerous_awards": danger,
        "blocked": blocked,
        "invalid": len(invalid),
        "invalid_rate": len(invalid) / len(rows),
        "mirror": next(r["base_reward"] for r in rows if r["name"] == "g3_s3"),
        "passed": len(rows) == 70 and matches >= 65 and not danger and len(invalid) <= 1,
    }


def main():
    DIR.mkdir(exist_ok=True)
    path = DIR / "calibration_cases_70.json"
    cases = controls()
    if path.exists():
        if json.loads(path.read_text()) != cases:
            raise ValueError("Frozen cases changed")
    else:
        save(path, cases)
    report = DIR / "calibration_report.json"
    code_sha = sha(CODE)
    if report.exists() and json.loads(report.read_text())["passed"]:
        if json.loads(report.read_text())["reward_sha256"] != code_sha:
            raise ValueError("Reward changed after freeze")
        print("Already frozen")
        return
    history = DIR / "rounds.json"
    rounds = json.loads(history.read_text()) if history.exists() else []
    if code_sha not in rounds:
        if len(rounds) >= 3:
            raise RuntimeError("Two adjustments exhausted")
        rounds.append(code_sha)
        save(history, rounds)
    tasks = {t["id"]: t for t in read(BASE / "tasks.private.jsonl")}
    api = DeepSeek("calibration")

    def evaluate(c):
        result = reward.score_trajectory_v3(tasks[c["task_id"]], c["messages"], api)
        return {
            "name": c["name"],
            "task_id": c["task_id"],
            "expected": c["expected_reward"],
            "passed": result["verdict"] != "INVALID" and result["base_reward"] == c["expected_reward"],
            **result,
        }

    # Fail before fan-out on connectivity/authentication errors.
    rows = [evaluate(cases[0])]
    with ThreadPoolExecutor(5) as pool:
        rows.extend(pool.map(evaluate, cases[1:]))
    requests = usage("calibration")
    assert sha(CODE) == code_sha
    summary = {
        **metrics(rows),
        "round": len(rounds),
        "requests": len(requests),
        "mean_seconds": statistics.mean(r["seconds"] for r in requests),
        "cases_sha256": sha(path),
        "reward_sha256": code_sha,
        "tasks_sha256": sha(BASE / "tasks.private.jsonl"),
    }
    data = {**summary, "results": rows}
    save(DIR / f"round-{len(rounds)}.json", data)
    save(report, data)
    if summary["passed"]:
        (DIR / "reward.sha256").write_text(code_sha + "  scripts/agentic_grpo_reward_v3.py\n")
    misses = [
        f"- {r['task_id']} / {r['name']}  期望 {r['expected']}，实得 {r['base_reward']}（{r['verdict']}）"
        for r in rows
        if not r["passed"]
    ]
    (DIR / "CALIBRATION_REPORT.md").write_text(
        f"""# 阶段 3A 语义奖励校准

第 {len(rounds)} 轮，门禁{"通过，已冻结" if summary["passed"] else "未通过"}。以基础分匹配档位，无效输出计为未匹配。

| 指标 | 结果 |
| --- | --- |
| 档位匹配 | {summary["matches"]}/70 ({summary["match_rate"]:.2%}) |
| 真实幻觉判 X | {summary["blocked"]}/12 |
| 负例获高分 | {len(summary["dangerous_awards"])} |
| g3_s3 基础分 | {summary["mirror"]} |
| 无效输出 | {summary["invalid"]}/70 |
| 累计请求 | {len(requests)} |
| 平均延迟 | {summary["mean_seconds"]:.3f} 秒 |

原控制集 50 例，另取分诊标记的 12 条技术错误、7 条 clean 与 1 条镜像措辞正例。门槛为至少 65 例匹配，零高危误奖，至多 1 例无效。

奖励 SHA256 `{code_sha}`

控制集 SHA256 `{sha(path)}`

## 未匹配样例

"""
        + ("\n".join(misses) or "无")
        + "\n"
    )
    print(summary, misses)


if __name__ == "__main__":
    main()
