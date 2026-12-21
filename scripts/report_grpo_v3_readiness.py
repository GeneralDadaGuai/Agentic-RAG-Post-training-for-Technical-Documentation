"""Rebuild the 3B gates from the completed ledger and independent case notes, offline."""

import json
from collections import Counter
from datetime import datetime
from statistics import mean

from agentic_grpo_reward_v3 import INVALID_STATUSES, score_trajectory_v3, tool_data
from grpo_v3_api import DeepSeek
from run_grpo_v3_readiness import (
    OUT,
    PREP,
    QUOTAS,
    ROOT,
    check_files,
    inputs,
    load_rows,
    mask_ok,
    read,
    save,
)

TIERS = ("F", "C", "D", "P", "P_early_stop", "X_mechanical", "X_semantic", "INVALID")


def penalty_causes(messages):
    signatures, statuses = [], []
    for m in messages:
        if m["role"] == "tool":
            statuses.append(tool_data(m).get("status"))
        if m["role"] == "assistant":
            for call in m.get("tool_calls") or []:
                fn = call.get("function", call)
                args = fn.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except ValueError:
                        pass
                signatures.append(json.dumps([fn.get("name"), args], sort_keys=True))
    return {
        "repeated_calls": len(signatures) - len(set(signatures)),
        "calls_over_three": max(0, max(len(statuses), len(signatures)) - 3),
        "bad_results_after_first": max(
            0, sum(s in INVALID_STATUSES for s in statuses if isinstance(s, str)) - 1
        ),
    }


def group_stats(groups):
    rows = []
    for g in groups:
        samples = g["rollouts"]
        if len(samples) != 4 or [r["sample"] for r in samples] != list(range(4)):
            raise ValueError("Incomplete group or repeated sample")
        valid = all(r["mask_ok"] and not r["truncated"] and r["verdict"] != "INVALID" for r in samples)
        base = [r["base_reward"] for r in samples]
        final = [r["final_reward"] for r in samples]
        rows.append(
            {
                "id": g["task_id"],
                "route": g["route"],
                "base": base,
                "final": final,
                "eligible": valid,
                "base_diff": len(set(base)) > 1,
                "final_diff": len(set(final)) > 1,
                "seconds": g["seconds"],
            }
        )

    def count(items):
        return {
            "groups": len(items),
            "base_diff": sum(r["base_diff"] for r in items),
            "final_diff": sum(r["final_diff"] for r in items),
            "eligible_base_diff": sum(r["eligible"] and r["base_diff"] for r in items),
            "eligible_final_diff": sum(r["eligible"] and r["final_diff"] for r in items),
            "shaping_only": sum(r["eligible"] and r["final_diff"] and not r["base_diff"] for r in items),
        }

    return rows, {k: count([r for r in rows if r["route"] == k]) for k in QUOTAS} | {"total": count(rows)}


def gates(mixed, truncated, invalid, judged, masks):
    return {
        "mixed_groups": mixed >= 6,
        "truncation": truncated / 64 <= 0.05,
        "invalid_judge": judged > 0 and invalid / judged <= 0.05,
        "mask": masks == 64,
    }


def estimate(groups):
    # Time of the last step after native generation/scoring, from the prior real trainer.
    # This is a proxy for backward/update, never an observed DDP timing.
    # Pin the recorded delta so copying the output tree cannot change the forecast.
    # outputs/agentic-grpo-20261206-v1/training, step 16: optimizer_steps.jsonl
    # and groups.jsonl mtimes (seconds). Max completion + preflight prompt length.
    gap = 1796642684.1991405 - 1796642676.2750988
    prior_length = 2526 + 1224
    routes = read(PREP / "manifest.json")["routes"]

    def weight(g):
        return routes[g["route"]] / 128 / QUOTAS[g["route"]]

    def update(g):
        return gap * max(len(r["completion_ids"]) + r["prompt_tokens"] for r in g["rollouts"]) / prior_length

    # Two ranks process distinct 4-sample groups. TRL gathers rewards before the update.
    pairs = [(a, b, weight(a) * weight(b)) for a in groups for b in groups]
    wait = sum(w * max(a["seconds"], b["seconds"]) for a, b, w in pairs)
    step = sum(w * max(update(a), update(b)) for a, b, w in pairs)
    return {
        "steps": 160,
        "groups_per_step": 2,
        "rollouts": 1280,
        "historical_update_proxy_s": gap,
        "prior_padded_tokens": prior_length,
        "weighted_single_group_s": sum(weight(g) * g["seconds"] for g in groups),
        "slower_rank_probe_s": wait,
        "slower_rank_update_proxy_s": step,
        "hours_by_overhead": {
            str(percent): 160 * (wait + step) * (1 + percent / 100) / 3600 for percent in (0, 10, 25)
        },
    }


class OfflineJudge(DeepSeek):
    """Recompute the calibrated cache key. No HTTP client or credentials are loaded."""

    def __init__(self, root):
        self.job = "readiness"
        self.model = read(root / "started.json")["judge"]
        self.cache = root / "cache/calibration"

    def reserve(self, key):
        raise RuntimeError(f"Missing cached judgment for {key}")


def verify(groups, tasks, tokenizer):
    if len(groups) != 16 or [g["task_id"] for g in groups] != [t["id"] for t in tasks]:
        raise ValueError("Group order differs from frozen cohort")
    offline = OfflineJudge(OUT)
    for number, (g, t) in enumerate(zip(groups, tasks, strict=True), 1):
        if g["group"] != number or g["route"] != t["route"]:
            raise ValueError("Incorrect group or route")
        for r in g["rollouts"]:
            messages = r["messages"]
            if not messages[1]["content"].startswith(t["question"]):
                raise ValueError("Prompt mismatch")
            if r["verdict"] != "INVALID":
                replay = score_trajectory_v3(t, messages, offline)
                if any(r[k] != v for k, v in replay.items()):
                    raise ValueError("Score replay differs")
            ids, mask = r["completion_ids"], r["tool_mask"]
            if r["mask_ok"] and not mask_ok(tokenizer, ids, mask, messages[2:]):
                raise ValueError("Mask replay differs")
            if r["model_tokens"] != sum(mask) or len(ids) != len(mask) or len(ids) > 14000:
                raise ValueError("Token count mismatch")
            if not r["truncated"] and (ids[-1] != tokenizer.eos_token_id or r["loss_tokens"] != sum(mask)):
                raise ValueError("Incorrect termination or loss mask")


def summarize(groups, api, elapsed):
    details, stats = group_stats(groups)
    rows = [r for g in groups for r in g["rollouts"]]
    counts = Counter("X_semantic" if r["verdict"] == "X" else r["verdict"] for r in rows)
    if set(counts) - set(TIERS) or len(rows) != 64:
        raise ValueError("Unexpected verdict or rollout count")
    issues = [
        r["decision"]["ungrounded_claims"]
        for r in rows
        if r["verdict"] == "X" and r["decision"]["ungrounded_claims"]
    ]
    full = [r for r in rows if r["base_reward"] == 1]
    penalties = [penalty_causes(r["messages"]) for r in full if r["efficiency_penalty"] > 0]
    triggers = ("repeated_calls", "calls_over_three", "bad_results_after_first")
    dist = Counter(f"{r['final_reward']:.2f}" for r in full)
    mechanical = len(rows) - counts["X_mechanical"]
    masks = sum(r["mask_ok"] for r in rows)
    truncated = sum(r["truncated"] for r in rows)
    checks = gates(stats["total"]["eligible_final_diff"], truncated, counts["INVALID"], mechanical, masks)
    events = [e for g in groups for e in g["transport"]]
    web_by_route = {
        route: sum(
            any(m.get("name") in ("search_web", "read_web") for m in r["messages"] if m["role"] == "tool")
            for g in groups
            if g["route"] == route
            for r in g["rollouts"]
        )
        for route in QUOTAS
    }
    return {
        "web_trajectories_by_route": web_by_route,
        "completed": 64,
        "completion_rate": 1.0,
        "truncated": truncated,
        "truncation_rate": truncated / 64,
        "mechanical_pass": mechanical,
        "mechanical_failures": Counter(
            error for r in rows for error in {e.split(":")[-1] for e in r.get("errors", [])}
        ),
        "with_tool_observations": sum(r["observation_tokens"] > 0 for r in rows),
        "mixed_among_valid_reviews": sum(
            len({r["final_reward"] for r in g["rollouts"] if r["verdict"] not in ("INVALID", "X_mechanical")})
            > 1
            for g in groups
        ),
        "mechanical_pass_rate": mechanical / 64,
        "tool_mask_pass": masks,
        "tool_mask_pass_rate": masks / 64,
        "observation_tokens": sum(r["observation_tokens"] for r in rows),
        "assistant_tokens": sum(r["model_tokens"] for r in rows),
        "tools": Counter(m["name"] for r in rows for m in r["messages"] if m["role"] == "tool"),
        "transport": {
            "events": len(events),
            "cache_hits": sum(e["cached"] for e in events),
            "live": sum(not e["cached"] for e in events),
            "live_search_api": sum(not e["cached"] and e["host"] == "api.deepseek.com" for e in events),
            "live_network_errors": sum(not e["cached"] and bool(e.get("network_error")) for e in events),
            "network_errors": sum(bool(e.get("network_error")) for e in events),
        },
        "judge": {
            "requests": len(api),
            "mean_seconds": mean(r["seconds"] for r in api) if api else None,
            "transport_errors": sum("error" in r for r in api),
            "invalid": counts["INVALID"],
            "invalid_rate": counts["INVALID"] / mechanical if mechanical else None,
            "cache_hits": mechanical - len(api),
            "max_requests": 80,
            "retries": 0,
        },
        "elapsed_seconds": elapsed,
        "mean_group_seconds": elapsed / 16,
        "generation_seconds": sum(g["generation_seconds"] for g in groups),
        "judge_wall_seconds": sum(g["judge_seconds"] for g in groups),
        "verdicts": {k: counts[k] for k in TIERS},
        "ungrounded_blocked": len(issues),
        "claims_by_category": Counter(issue["category"] for row in issues for issue in row),
        "full_credit": {
            "total": len(full),
            "unpenalized": dist["1.00"],
            "penalized": len(penalties),
            "distribution": dict(sorted(dist.items())),
            "affected_trajectories": {k: sum(row[k] > 0 for row in penalties) for k in triggers},
            "trigger_counts": {k: sum(row[k] for row in penalties) for k in triggers},
        },
        "differences": stats,
        "groups": details,
        "phase4_estimate": estimate(groups),
        "gates": checks,
        "passed": all(checks.values()),
        "optimizer_steps": 0,
    }


def frequencies(counts):
    return "、".join(f"`{key}` × {value}" for key, value in counts.items()) or "无"


def markdown(s):
    j = s["judge"]
    f = s["full_credit"]
    a = s["phase4_estimate"]
    h = a["hours_by_overhead"]
    m = s["differences"]["total"]
    conclusion = "通过" if s["passed"] else "未通过"
    lines = [
        "# 阶段 3B ｜ SFT step 306 × Arm C × 冻结奖励 v3",
        "",
        f"**四项数值门禁{conclusion}。** {s['review']['recommendation']}本次仅采样和评分，优化步数为 0。未启动阶段 4。",
        "",
        "## 门禁与样本",
        "",
        "| 项目 | 实测 | 目标 | 结论 |",
        "|---|---:|---:|---|",
    ]
    for label, value, target, key in [
        ("有效 final 混合组", f"{m['eligible_final_diff']}/16", "≥6", "mixed_groups"),
        ("截断", f"{s['truncated']}/64 ({s['truncation_rate']:.2%})", "≤5%", "truncation"),
        (
            "无效裁判",
            f"{j['invalid']}/{s['mechanical_pass']} ({j['invalid_rate']:.2%})",
            "≤5%",
            "invalid_judge",
        ),
        ("tool_mask", f"{s['tool_mask_pass']}/64", "100%", "mask"),
    ]:
        lines.append(f"| {label} | {value} | {target} | {'通过' if s['gates'][key] else '未通过'} |")
    lines.extend(
        [
            "",
            f"采样完成 64/64，机械通过 {s['mechanical_pass']}/64（{s['mechanical_pass_rate']:.2%}）。总计 {s['assistant_tokens']} 个策略 token、{s['observation_tokens']} 个工具及模板 token。逐段重编码 Qwen3 工具返回，按 EOS 定位助手动作与回答，逐 token 比对原始掩码和 TRL 最终有效损失掩码（含 padding）。",
            "",
            f"机械失败原因按轨迹去重计数为 {frequencies(s['mechanical_failures'])}。有工具观察的轨迹共 {s['with_tool_observations']} 条，无工具轨迹也检查了助手 token 全保留。",
            "",
            f"实际工具次数 {frequencies(s['tools'])}。网页传输 {s['transport']['events']} 次，其中缓存命中 {s['transport']['cache_hits']}，实时 {s['transport']['live']}，异常返回 {s['transport']['network_errors']} 次，其中实时异常 {s['transport']['live_network_errors']} 次，其余为缓存回放。实时传输中有 {s['transport']['live_search_api']} 次 DeepSeek 网页搜索，和语义裁判分账。",
            "",
            f"按原训练池标签统计实际调用网页工具的轨迹数为 {frequencies(s['web_trajectories_by_route'])}。mixed 只表示来源记录曾混用两类工具，探针不强制联网。",
            "",
            "## 奖励与组内差异",
            "",
            "| 档位 | base | 条数 |",
            "|---|---:|---:|",
        ]
    )
    for tier, base in zip(TIERS, ["1.00"] * 3 + ["0.20", "0.05", "0.00", "0.00", "隔离"], strict=True):
        lines.append(f"| {tier} | {base} | {s['verdicts'][tier]} |")
    lines.extend(
        [
            "",
            f"X_semantic 对应冻结脚本的 X。其中 {s['ungrounded_blocked']} 条带非空 ungrounded_claims，按轨迹去重，可能同时命中其他错误条件。按断言统计为 {frequencies(s['claims_by_category'])}。",
            "",
            f"满档 {f['total']} 条，其中 1.00 共 {f['unpenalized']} 条，[0.92, 0.99] 共 {f['penalized']} 条。逐分值分布为 {frequencies(f['distribution'])}。",
            "",
            f"重复同参调用、超过三次的调用、首次以外的无效返回分别每次扣 0.03、0.01、0.01，累计上限 0.08。触发轨迹数（可重叠）为 {frequencies(f['affected_trajectories'])}，事件次数为 {frequencies(f['trigger_counts'])}。表中仅塑形指 base 全相同而 final 不同的有效组。",
            "",
            "| 路由 | 组数 | base 有差异 | final 有差异 | 有效 base | 有效 final | 仅塑形 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for route, r in s["differences"].items():
        lines.append(
            f"| {route} | {r['groups']} | {r['base_diff']} | {r['final_diff']} | {r['eligible_base_diff']} | {r['eligible_final_diff']} | {r['shaping_only']} |"
        )
    lines.extend(
        [
            "",
            f"任一成员截断、掩码未通过或裁判无效的组不计入有效差异。机械失败是有效零分。仅观察有效语义裁判结果时，仍有 {s['mixed_among_valid_reviews']}/16 组存在差异，该辅助统计不替代正式门禁。原始分数和 TRL advantages 保留在 groups.jsonl 中。",
            "",
            "## 典型轨迹复核",
            "",
            "G 为从 1 开始的组号，S 为从 0 开始的组内 sample。依据该轨迹实际工具正文、题目要求和回答复核，不改写裁判结果。",
            "",
        ]
    )
    for case in s["review"]["cases"]:
        g = case["group"]
        i = case["sample"]
        lines.append(
            f"- **G{g:02d}/S{i} · {case['verdict']} · {s['groups'][g - 1]['final'][i]:.2f}**　{case['note']}"
        )
    lines.extend(
        [
            "",
            s["review"]["assessment"],
            "",
            "### 离线对照（不计入 64 条）",
            "",
            s["review"]["offline_note"],
            "",
            "## 耗时与双卡外推",
            "",
            f"tmux 正常退出（exit 0）。从首组到末组落盘 {s['elapsed_seconds']:.2f} 秒，平均每组 {s['mean_group_seconds']:.2f} 秒。含加载与前后校验的进程墙钟约 {s['process_seconds']:.0f} 秒。生成及工具共 {s['generation_seconds']:.2f} 秒，并发裁判墙钟共 {s['judge_wall_seconds']:.2f} 秒，其余含参考策略前向、组内归一化和审计。",
            "",
            f"DeepSeek 实发 {j['requests']}/80 次，缓存命中 {j['cache_hits']} 次，传输异常 {j['transport_errors']} 次，单次均值 {j['mean_seconds']:.3f} 秒。四路并发，自动重试 0 次。无效率分母为机械通过的轨迹数。",
            "",
            f"**160 步预计 {h['10']:.2f} 小时**，按 0% 至 25% 附加开销的情景范围为 {h['0']:.2f}–{h['25']:.2f} 小时。假定两张 A800 各跑 1 组/步，每组 4 条，全局 8 条/步，共 1,280 条。若阶段 4 每步全局组数或微批设置改变，应重新估计。",
            "",
            f"按 128 题池的 50/50/20/8 路由比例重加权，单组均值 {a['weighted_single_group_s']:.2f} 秒。枚举独立两组配对，取较慢 rank 的期望 {a['slower_rank_probe_s']:.2f} 秒。参考历史 agentic-grpo-20261206-v1/training 最后一次 groups.jsonl 至 optimizer_steps.jsonl 的落盘间隔 {a['historical_update_proxy_s']:.3f} 秒，按各组最长填充序列相对 {a['prior_padded_tokens']} token 线性缩放，取两卡较慢值，另计 {a['slower_rank_update_proxy_s']:.2f} 秒/步。中心值按上述两项之和乘 160 和 1.10。此为容量规划估算，非实测 DDP 或统计置信区间。双卡同步、重排与策略共卡、CPU 争用、网络长尾、策略变化和保存间隔仍有不确定性。",
            "",
            "## 可复核记录",
            "",
            f"按请求内容重新定位缓存并离线重放了 {s['replayed_scores']}/64 条评分，结果与在线记录一致。请求编号及缓存键与预留记录一一相符。",
            "",
            "种子 20261221，按训练池文件顺序分层无放回抽样，取首个覆盖六项目的组合。仅公开问题与项目路由进入策略。任务单 private 值长 68 位，无法作为 SHA256。已按冻结的 3A readiness → manifest 链校验并固定实际值 `18f75fc290299dfd30dd1c47b5bb7051b0f3b468693721826ffb61d92a263860`。其余指定哈希相符，见 manifest.json。",
            "",
            "Qwen3-8B 在 cuda:0 使用 BF16，策略和参考各 504 个 FP32 LoRA 张量在采样前后均与 step 306 一致。867 块训练索引，BGE-M3 用 CPU 8 线程，重排用 cuda:1 FP32。原生 TRL 每轮最多 4096，累计 14000，上下文 16384，至多 8 轮工具。网页缓存复制后独立写入，起始文件哈希未变。",
            "",
            "| 组 | 训练题 ID | 路由 | base → final（S0 至 S3） | 秒 |",
            "|---|---|---|---|---:|",
        ]
    )
    for n, g in enumerate(s["groups"], 1):
        lines.append(f"| {n} | {g['id']} | {g['route']} | {g['base']} → {g['final']} | {g['seconds']:.2f} |")
    return "\n".join(lines) + "\n"


def main():
    from techrag.protocol import setup_tokenizer

    complete = read(OUT / "complete.json")
    if (
        (OUT / "exit_code.txt").read_text().strip() != "0"
        or complete["optimizer_steps"] != 0
        or not complete["adapter_unchanged"]
    ):
        raise ValueError("Missing clean zero-update completion")
    tasks, _ = inputs()
    check_files(
        {
            OUT / "groups.jsonl": complete["groups_sha256"],
            ROOT / "scripts/run_grpo_v3_readiness.py": read(OUT / "started.json")["script_sha256"],
        }
    )
    check_files({OUT / k: v for k, v in read(OUT / "manifest.json")["files"].items()})
    if load_rows(OUT / "tasks.private.jsonl") != tasks:
        raise ValueError("Cohort mismatch")
    groups = load_rows(OUT / "groups.jsonl")
    api = sorted(load_rows(OUT / "api_usage.jsonl"), key=lambda r: r["request"])
    if len(api) > 80 or [{k: r[k] for k in ("job", "request", "key")} for r in api] != load_rows(
        OUT / "reservations.jsonl"
    ):
        raise ValueError("Request ledger mismatch")
    verify(groups, tasks, setup_tokenizer(str(ROOT / "models/Qwen3-8B")))
    s = summarize(groups, api, complete["elapsed_seconds"])
    start, end = [
        datetime.fromisoformat((OUT / f"{k}_utc.txt").read_text().strip()) for k in ("start", "end")
    ]
    if (OUT / "offline_controls.json").exists():
        s["offline_controls"] = read(OUT / "offline_controls.json")
    s["exit_code"] = 0
    s["adapter_unchanged"] = complete["adapter_unchanged"]
    s["replayed_scores"] = sum(r["verdict"] != "INVALID" for g in groups for r in g["rollouts"])
    s["process_seconds"] = (end - start).total_seconds()
    s["groups_sha256"] = complete["groups_sha256"]
    s["sampling"] = {k: v for k, v in read(OUT / "manifest.json").items() if k != "sources"}
    s["sources"] = read(OUT / "manifest.json")["sources"]
    path = OUT / "review.json"
    if path.exists():
        review = read(path)
        cases = review["cases"]
        if not 6 <= len({(c["group"], c["sample"]) for c in cases}) == len(cases) <= 8:
            raise ValueError("Expected six to eight distinct cases")
        for c in cases:
            if not 1 <= c["group"] <= 16 or not 0 <= c["sample"] < 4:
                raise ValueError("Invalid case coordinates")
            r = groups[c["group"] - 1]["rollouts"][c["sample"]]
            if c["verdict"] != r["verdict"]:
                raise ValueError("Review label mismatch")
        s["review"] = review
        (OUT / "READINESS_REPORT.md").write_text(markdown(s))
    save(OUT / "readiness_summary.json", s)
    print(
        json.dumps(
            {k: v for k, v in s.items() if k not in ("groups", "review", "sources")},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
