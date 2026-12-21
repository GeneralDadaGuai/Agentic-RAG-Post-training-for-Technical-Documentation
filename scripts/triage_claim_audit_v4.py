"""Offline aggregation of three frozen inputs; never changes rewards or old artifacts."""
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = Path('outputs/agentic-grpo-quality-v2')
OUT = BASE / 'claim-audit-v4/bulk-diagnostic-v1'
STATES = ('clean', 'flagged', 'invalid', 'mechanical_excluded')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def aggregate(root=ROOT):
    paths = [OUT / 'reviews.json', OUT / 'status.json', BASE / 'live-readiness/groups.jsonl']
    raw = [(root / p).read_bytes() for p in paths]
    reviews, status = map(json.loads, raw[:2])
    groups = [json.loads(line) for line in raw[2].splitlines() if line.strip()]
    by_name = {r['name']: r for r in reviews}
    require(len(by_name) == len(reviews) == 52, 'Expected 52 unique reviews')
    require(len(groups) == 16 and len({g['group'] for g in groups}) == 16, 'Expected 16 unique groups')
    samples, signals, seen = [], [], set()
    for g in groups:
        require(len(g['rollouts']) == 4, 'Expected four rollouts per group')
        original, revised, conflicts = [], [], []
        for r in g['rollouts']:
            name = f'g{g["group"]}_s{r["sample"]}'
            require(name not in seen, 'Duplicate rollout identity')
            seen.add(name)
            require(r['task_id'] == g['task_id'], 'Group task mismatch')
            review = by_name.get(name)
            actual = review['actual'] if review else {}
            if review:
                require(review['task_id'] == r['task_id'], 'Review task mismatch')
                state = 'invalid' if actual.get('invalid') else 'flagged' if actual.get('issues') else 'clean'
                require('invalid' in actual or isinstance(actual.get('issues'), list), 'Malformed review')
            else:
                require(r['verdict'].get('reason') == 'mechanical_failure', 'Unreviewed nonmechanical sample')
                state = 'mechanical_excluded'
            issues = [{k: issue.get(k, [] if k == 'evidence_ids' else '') for k in ('claim', 'reason', 'evidence_ids')} for issue in actual.get('issues', [])]
            row = dict(name=name, task_id=r['task_id'], group=g['group'], sample=r['sample'], original_reward=r['reward'], status=state, issue_count=len(issues), issues=issues)
            if state == 'invalid':
                row.update(invalid_reason=actual['invalid'], error_type=actual.get('error_type'))
            if state == 'mechanical_excluded':
                row['mechanical_errors'] = r['verdict'].get('errors', [])
            samples.append(row)
            conflict = state == 'flagged' and r['reward'] == 1.0
            if conflict:
                conflicts.append(name)
            original.append(r['reward'])
            revised.append(0.0 if conflict else r['reward'])
        require(original == g['rewards'], 'Reward vector mismatch')
        signals.append(dict(group=g['group'], original_rewards=original, hypothetical_rewards=revised, original_mixed=len(set(original)) > 1, reclassified_mixed=len(set(revised)) > 1, quarantined=bool(conflicts), conflicts=conflicts))
    require(set(by_name) <= seen, 'Orphan reviews')
    counts = Counter(r['status'] for r in samples)
    for key in ('flagged', 'invalid', 'mechanical_excluded'):
        require(counts[key] == status[key], f'Status mismatch: {key}')
    require(status['completed'] == status['total'] == len(reviews), 'Completion mismatch')
    require(not status['training_enabled'] and not status['reward_updates'], 'Unexpected enabled gate')
    cross = {str(reward): {s: sum(r['original_reward'] == reward and r['status'] == s for r in samples) for s in STATES} for reward in sorted({r['original_reward'] for r in samples})}
    summary = dict(schema_version=1, source_sha256={str(p): hashlib.sha256(b).hexdigest() for p, b in zip(paths, raw)}, source_status=status, counts=dict(counts), crosstab=cross, samples=samples,
                   reward_one_flagged=[r for r in samples if r['original_reward'] == 1.0 and r['status'] == 'flagged'], invalid=[r for r in samples if r['status'] == 'invalid'], groups=signals,
                   group_signal=dict(total=16, original_mixed=sum(g['original_mixed'] for g in signals), reclassified_mixed=sum(g['reclassified_mixed'] for g in signals), quarantined_groups=sum(g['quarantined'] for g in signals), retained_groups=sum(not g['quarantined'] for g in signals), retained_mixed=sum(g['original_mixed'] and not g['quarantined'] for g in signals)),
                   external_requests=0, gpu_used=False, training_enabled=False, reward_updates=False)
    return summary


def render(s):
    lines = ['# 2026-12-10 bulk-diagnostic-v1 离线分诊', '', '仅聚合三个冻结输入；52 条已审 + 12 条机械排除 = 64 条。clean 仅表示审核未报 issue；flagged 是待人工裁定信号，不是金标。invalid 不算 clean 或已确认错误。未请求外部 API、未使用 GPU、未修改奖励或开训。', '', '## 原 reward × claim-audit 状态', '', '| reward | clean | flagged | invalid | mechanical_excluded |', '|---|---:|---:|---:|---:|']
    for reward, row in s['crosstab'].items():
        lines.append('| ' + ' | '.join([reward] + [str(row[k]) for k in STATES]) + ' |')
    lines += ['', f'## 原 reward=1.0 但 flagged：{len(s["reward_one_flagged"])} 条', '']
    for r in s['reward_one_flagged']:
        lines += [f'### {r["name"]} — {r["task_id"]}（{r["issue_count"]} issues）', '']
        for i, issue in enumerate(r['issues'], 1):
            lines += [f'{i}. claim: {issue["claim"]}', f'   reason: {issue["reason"]}', f'   evidence_ids: {json.dumps(issue["evidence_ids"], ensure_ascii=False)}', '']
    lines += ['## Invalid', '']
    for r in s['invalid']:
        reason = '审核 anchor 未能匹配原答案，审核结构校验失败；三份输入不含失败 anchor 原文，无法进一步定位。' if r['invalid_reason'] == 'anchor_not_in_answer' else '审核 API 连接失败（APIConnectionError），没有有效审核结论；不是模型答案错误。'
        lines.append(f'- {r["name"]} / {r["task_id"]}: reward={r["original_reward"]}; {r["invalid_reason"]}; {reason}')
    a = s['group_signal']
    lines += ['', '## 16 组奖励信号敏感性分析', '', f'原有混合奖励组 {a["original_mixed"]}/16；仅将上述冲突样本假设改为 0.0 后为 {a["reclassified_mixed"]}/16；隔离包含任一冲突样本的整组共 {a["quarantined_groups"]} 组，保留 {a["retained_groups"]} 组，其中混合奖励组 {a["retained_mixed"]}。', '', '混合定义为同组原始数值奖励不全相等。两种情景独立计算；其余奖励（含 invalid 和机械失败）保持原值。这是奖励方差敏感性，不是实际可训练组认证；未自动把 invalid 归零或隔离，人工裁定及既有截断等门禁仍需满足。', '', '| group | 原奖励 | 假设改判奖励 | 原混合 | 改判混合 | 整组隔离 |', '|---|---|---|---|---|---|']
    for g in s['groups']:
        lines.append(f'| {g["group"]} | {g["original_rewards"]} | {g["hypothetical_rewards"]} | {g["original_mixed"]} | {g["reclassified_mixed"]} | {g["quarantined"]} |')
    lines += ['', '## 输入绑定与门禁', '', '历史 status.phase=api_error_stopped，completed=52/52；最后一条连接失败，因此不能称为 52 条有效审核。manual_adjudication_required=true，training_enabled=false，reward_updates=false。', '']
    for p, digest in s['source_sha256'].items():
        lines.append(f'- `{p}`: `{digest}`')
    return '\n'.join(lines) + '\n'


def main():
    summary = aggregate()
    products = {'triage_summary.json': json.dumps(summary, ensure_ascii=False, indent=2) + '\n', 'TRIAGE_REPORT.md': render(summary)}
    # Re-runs validate identical artifacts, never replace existing content.
    for name, content in products.items():
        path = ROOT / OUT / name
        require(not path.exists() or path.read_text() == content, f'Refusing to overwrite {path}')
    for name, content in products.items():
        path = ROOT / OUT / name
        if not path.exists():
            with path.open('x') as f:
                f.write(content)
    print(json.dumps({k: summary[k] for k in ('counts', 'crosstab', 'group_signal')}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
