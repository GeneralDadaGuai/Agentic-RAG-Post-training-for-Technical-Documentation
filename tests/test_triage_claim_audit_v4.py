"""Offline reconciliation and fail-closed checks against frozen diagnostic fixtures."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("triage", ROOT / "scripts/triage_claim_audit_v4.py")
triage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(triage)


@pytest.fixture
def audit(tmp_path):
    # Preserve group sizes and verdict patterns, with invented tasks and claims.
    # C clean, F flagged, I invalid, M mechanical. Lowercase f is a zero-reward flag.
    patterns = "CCCC MCCC MIfC CCCF MMMf FFFF FFFF FMCF IFCM FMMF CCCC MMMC CCCC CCCF FFFF FCFI"
    reviews, groups = [], []
    for group, pattern in enumerate(patterns.split()):
        task = f"example-{group}"
        rollouts = []
        for sample, code in enumerate(pattern):
            verdict = {"reason": "mechanical_failure"} if code == "M" else {}
            rollouts.append(
                dict(task_id=task, sample=sample, reward=float(code not in "Mf"), verdict=verdict)
            )
            if code == "M":
                continue
            actual = {"issues": []}
            if code.upper() == "F":
                actual["issues"].append(dict(claim="Example claim", reason="Unsupported"))
            if code == "I":
                actual["invalid"] = "anchor_not_in_answer"
            reviews.append(dict(name=f"g{group}_s{sample}", task_id=task, actual=actual))
        groups.append(
            dict(group=group, task_id=task, rollouts=rollouts, rewards=[r["reward"] for r in rollouts])
        )
    out = tmp_path / triage.OUT
    out.mkdir(parents=True)
    (out / "reviews.json").write_text(json.dumps(reviews))
    status = dict(
        completed=52,
        total=52,
        flagged=23,
        invalid=3,
        mechanical_excluded=12,
        training_enabled=False,
        reward_updates=False,
    )
    (out / "status.json").write_text(json.dumps(status))
    path = tmp_path / triage.BASE / "live-readiness/groups.jsonl"
    path.parent.mkdir()
    path.write_text("".join(json.dumps(g) + "\n" for g in groups))
    return tmp_path


def test_reconciliation_and_independent_scenarios(audit):
    s = triage.aggregate(audit)
    assert len(s["samples"]) == 64
    assert len(s["reward_one_flagged"]) == 21
    assert s["crosstab"]["1.0"] == dict(clean=26, flagged=21, invalid=3, mechanical_excluded=0)
    assert s["group_signal"] == dict(
        total=16,
        original_mixed=6,
        reclassified_mixed=8,
        quarantined_groups=9,
        retained_groups=7,
        retained_mixed=3,
    )
    assert {r["name"] for r in s["invalid"]} == {"g2_s1", "g8_s0", "g15_s3"}
    assert all(r["original_reward"] == 1 for r in s["invalid"])
    report = triage.render(s)
    for row in s["reward_one_flagged"]:
        assert row["name"] in report and row["task_id"] in report
        for issue in row["issues"]:
            assert issue["claim"] in report and issue["reason"] in report


@pytest.mark.parametrize("mutation", ["duplicate_review", "wrong_task", "missing_review", "status_drift"])
def test_rejects_ambiguous_or_incomplete_alignment(audit, mutation):
    tmp_path = audit
    path = tmp_path / triage.OUT / ("status.json" if mutation == "status_drift" else "reviews.json")
    data = json.loads(path.read_text())
    if mutation == "duplicate_review":
        data[-1] = data[0]
    elif mutation == "wrong_task":
        data[0]["task_id"] = "incorrect"
    elif mutation == "missing_review":
        data.pop()
    else:
        data["flagged"] += 1
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        triage.aggregate(tmp_path)
