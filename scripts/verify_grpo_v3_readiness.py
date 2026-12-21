"""Fail-closed, offline readiness gate for the bounded grounded-v3 pilot.

This checks existing test/calibration evidence; it never repairs, re-judges,
changes a manifest, or starts training.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PILOT = "outputs/data-expansion-v5/grpo-v3-pilot-v1"


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(pilot, root=ROOT, calibration_dir="calibration-v2"):
    pilot, root = Path(pilot).resolve(), Path(root).resolve()
    calibration = Path(calibration_dir)
    if not calibration.is_absolute():
        calibration = pilot / calibration
    blockers, checks, artifacts, checked_hashes = [], {}, {}, {}

    def block(code, detail):
        blockers.append({"code": code, "detail": detail})

    def read_json(path, label):
        if not path.is_file():
            block("missing_file", str(path))
            return None
        artifacts[label] = {"path": str(path), "sha256": file_hash(path)}
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(value, dict):
                raise ValueError("Expected object")
            return value
        except (ValueError, UnicodeError):
            block("invalid_json", str(path))
            return None

    def verify_hash_map(mapping, base, label):
        if not isinstance(mapping, dict) or not mapping:
            block("missing_hash_map", label)
            return
        for name, expected in mapping.items():
            if not isinstance(name, str) or not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
                block("invalid_source_hash", label)
                continue
            path = (base / name).resolve()
            if not path.is_relative_to(root):
                block("hash_path_outside_project", str(path))
                continue
            if not path.is_file():
                block("missing_frozen_source", str(path))
                continue
            actual = file_hash(path)
            checked_hashes[str(path)] = {"expected": expected, "actual": actual}
            if actual != expected:
                block("source_hash_drift", str(path))

    test_path = pilot / "tests/reward-tests.xml"
    if not test_path.is_file():
        block("missing_file", str(test_path))
    else:
        artifacts["unit_tests"] = {"path": str(test_path), "sha256": file_hash(test_path)}
        try:
            tree = ET.fromstring(test_path.read_text(encoding="utf-8"))
            suites = [tree] if tree.tag == "testsuite" else list(tree.findall(".//testsuite"))
            if not suites:
                raise ValueError("No test suites")
            # pytest emits non-nested suites; count their actual cases as well as
            # declared totals so an empty edited XML cannot claim successful tests.
            leaf_suites = [suite for suite in suites if not suite.findall("testsuite")]
            counts = {key: sum(int(suite.attrib[key]) for suite in leaf_suites)
                      for key in ("tests", "failures", "errors", "skipped")}
            cases = [case for suite in leaf_suites for case in suite.findall("testcase")]
            if any(value < 0 for value in counts.values()) or counts["tests"] != len(cases):
                raise ValueError("Invalid test count")
            if counts["tests"] <= 0:
                block("zero_tests", "JUnit report contains no tests")
            if counts["failures"] or counts["errors"] or any(
                    case.find("failure") is not None or case.find("error") is not None for case in cases):
                block("tests_failed", counts)
            if counts["skipped"] or any(case.find("skipped") is not None for case in cases):
                block("tests_skipped", counts)
            checks["unit_tests"] = counts
        except (ValueError, KeyError, ET.ParseError, UnicodeError):
            block("invalid_test_report", str(test_path))

    smoke = read_json(pilot / "tests/callback_distributed_smoke.json", "distributed_smoke")
    if smoke is not None:
        checks["distributed_smoke"] = smoke
        if not (
            smoke.get("status") == "passed" and smoke.get("world_size") == 2
            and smoke.get("backend") == "gloo/cpu"
            and smoke.get("provider_calls_by_rank") == [1, 0]
            and smoke.get("provider_exception_synchronized") is True
            and smoke.get("local_schema_exception_synchronized") is True
            and smoke.get("model_loaded") is False
            and smoke.get("optimizer_updates") == 0
            and smoke.get("external_requests") == 0
        ):
            block("distributed_smoke_not_passed", "Expected passed two-rank CPU coordination checks")

    manifest = read_json(calibration / "manifest.json", "calibration_manifest")
    summary = read_json(calibration / "summary.json", "calibration_summary")
    if manifest is not None:
        verify_hash_map(manifest.get("source_sha256"), root, "calibration source_sha256")
    if summary is not None:
        checks["calibration"] = summary
        for field in ("cases", "passed_cases", "positive_cases", "false_successes",
                      "missed_successes", "unexpected_unknowns", "optimizer_updates"):
            if type(summary.get(field)) is not int or summary[field] < 0:
                block("invalid_calibration_field", field)
        if summary.get("status") != "passed":
            block("calibration_not_passed", summary.get("status"))
        for field in ("false_successes", "missed_successes", "unexpected_unknowns"):
            if summary.get(field) != 0:
                block("calibration_" + field, summary.get(field))
        if not isinstance(summary.get("cases"), int) or summary.get("cases", 0) <= 0:
            block("zero_calibration_cases", summary.get("cases"))
        if summary.get("passed_cases") != summary.get("cases"):
            block("calibration_incomplete", {"passed": summary.get("passed_cases"), "cases": summary.get("cases")})
        if summary.get("optimizer_updates") != 0:
            block("calibration_updated_model", summary.get("optimizer_updates"))
        if manifest is not None:
            if summary.get("cases") != manifest.get("cases"):
                block("calibration_case_count_mismatch", "Summary differs from frozen manifest")
            if summary.get("positive_cases") != manifest.get("expected_successes"):
                block("calibration_positive_count_mismatch", "Summary differs from frozen manifest")
            provider = summary.get("provider")
            requests = provider.get("requests_total") if isinstance(provider, dict) else None
            cap = manifest.get("request_cap")
            if type(requests) is not int or type(cap) is not int or not 0 <= requests <= cap:
                block("calibration_request_budget_invalid", {"requests": requests, "cap": cap})

    data_manifest = read_json(pilot / "data/manifest.json", "data_manifest")
    if data_manifest is not None:
        if data_manifest.get("checks_passed") is not True:
            block("data_checks_not_passed", "Data manifest checks_passed must be true")
        verify_hash_map(data_manifest.get("source_locks"), root, "data source_locks")
        verify_hash_map(data_manifest.get("output_sha256"), pilot / "data", "data output_sha256")
        outputs = data_manifest.get("output_sha256", {})
        if not isinstance(outputs, dict) or not {"train.jsonl", "dev.jsonl"} <= set(outputs):
            block("training_data_not_frozen", "Both pilot train and dev hashes are required")

    # Current trainer/config/test evidence must be frozen independently. Passing
    # an old calibration cannot certify subsequently changed training code.
    extra_manifest = pilot / "readiness-manifest.json"
    extra = read_json(extra_manifest, "readiness_manifest")
    if extra is not None:
        locked = extra.get("source_sha256")
        verify_hash_map(locked, root, "readiness source_sha256")
        required = [root / name for name in (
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
        )]
        required += [pilot / name for name in (
            "grpo_config.json", "data/train.jsonl", "data/dev.jsonl",
            "tests/reward-tests.xml", "tests/callback_distributed_smoke.json",
        )]
        locked_paths = {(root / name).resolve() for name in locked if isinstance(name, str)} if isinstance(locked, dict) else set()
        for path in required:
            if path.resolve() not in locked_paths:
                block("required_source_not_frozen", str(path))

    return {
        "status": "blocked" if blockers else "passed",
        "ready_for_training": not blockers,
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "pilot_dir": str(pilot),
        "calibration_dir": str(calibration.resolve()),
        "blockers": blockers,
        "checks": checks,
        "artifacts": artifacts,
        "checked_source_hashes": checked_hashes,
        "optimizer_updates": 0,
        "external_requests": 0,
        "scope": "Existing local test evidence, CPU distributed callback smoke, selected live online calibration, and frozen manifest hashes; no training or external requests.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", default=DEFAULT_PILOT)
    parser.add_argument("--calibration-dir", default="calibration-v2",
                        help="Calibration directory, absolute or relative to the pilot directory")
    args = parser.parse_args()
    pilot = Path(args.pilot)
    if not pilot.is_absolute():
        pilot = ROOT / pilot
    try:
        result = verify(pilot, calibration_dir=args.calibration_dir)
    except Exception as exc:
        # Corrupt or unreadable evidence is a blocked gate, never an accidental
        # successful exit or a stale prior readiness report.
        result = {
            "status": "blocked", "ready_for_training": False,
            "checked_at_utc": datetime.now(timezone.utc).isoformat(),
            "blockers": [{"code": "readiness_check_error", "detail": type(exc).__name__}],
            "optimizer_updates": 0, "external_requests": 0,
        }
    pilot.mkdir(parents=True, exist_ok=True)
    target = pilot / "readiness.json"
    temporary = pilot / "readiness.json.tmp"
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(target)
    print(json.dumps({"status": result["status"], "blockers": result["blockers"],
                      "report": str(target)}, ensure_ascii=False))
    return 0 if result["ready_for_training"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
