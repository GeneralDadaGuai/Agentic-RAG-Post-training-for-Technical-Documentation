"""Bounded expert demonstration pilot; separate prepare, launch and status."""
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from techrag.adaptive_collection import atomic, digest, file_sha, index_hashes, preflight, read_json, require, rows
from techrag.adaptive_expert_collection import collect_expert, source_hashes, validate_expert_inputs

BASE = ROOT / "outputs/adaptive-expert-demo-v1"
PLAN = BASE / "plan"
OUTPUT = BASE / "collection"
SOCKET = ROOT / "outputs/adaptive-expert.sock"


def inputs():
    return (read_json(PLAN / "runtime.json"), rows(PLAN / "public_tasks.jsonl"),
            read_json(PLAN / "task_plan.json"), read_json(PLAN / "source_plan.json"))


def environment():
    from adaptive_sft_environment import load_search_environment, load_teacher_environment
    os.environ.update(load_search_environment(ROOT, load_teacher_environment(ROOT, os.environ)))


def main():
    mode = sys.argv[1] if len(sys.argv) == 2 else ""
    if mode == "--status":
        for name in ("collection_summary.json", "exit_status.json"):
            if (OUTPUT / name).exists():
                print(json.dumps({name: read_json(OUTPUT / name)}, ensure_ascii=False, indent=2))
        if not OUTPUT.exists():
            print("Expert collection not started")
        return
    require(mode in {"--prepare", "--launch", "--worker"}, "Use --prepare, --launch or --status")
    environment()
    runtime, tasks, task_plan, source_plan = inputs()
    validate_expert_inputs(runtime, tasks, task_plan, source_plan)
    check = preflight(runtime, tasks, task_plan, source_plan)
    require(not check["blockers"], "Preflight blocked: " + ",".join(check["blockers"]))
    spec = {"schema": "adaptive-expert-launch-plan-v1", "source_sha256": source_hashes(),
            "files_sha256": {str(p.relative_to(ROOT)): file_sha(p) for p in sorted(PLAN.glob("*.json*"))
                             if p.name != "launch_manifest.json"},
            "index_sha256": index_hashes(runtime), "teacher": check["teacher"],
            "budget": task_plan["budget"], "training_eligible": False}
    path = PLAN / "launch_manifest.json"
    if mode == "--prepare":
        require(not path.exists(), "Launch plan already frozen; no overwrite")
        atomic(path, spec)
        atomic(BASE / "preflight.json", check)
        print(json.dumps({"prepared": len(tasks), "budget": task_plan["budget"], "http_requests": 0}))
        return
    require(read_json(path) == spec, "Frozen launch inputs or code changed")
    if mode == "--launch":
        with (BASE / "launch.lock").open("a") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            require(not (BASE / "launch_reservation.json").exists() and not OUTPUT.exists(), "Already launched; no retry")
            atomic(BASE / "launch_reservation.json", {"started_at": datetime.now(timezone.utc).isoformat(),
                                                      "launch_sha256": file_sha(path)})
            command = " ".join(shlex.quote(x) for x in [str(ROOT / ".venv/bin/python"), str(Path(__file__).resolve()), "--worker"])
            command += " > " + shlex.quote(str(BASE / "worker.log")) + " 2>&1"
            subprocess.run(["tmux", "-S", str(SOCKET), "new-session", "-d", "-s", "adaptive-expert", "-c", str(ROOT), command], check=True)
        print("Four-task expert demonstration launched under tmux; max 4 teacher/8 HTTP, zero retries.")
        return
    require(not OUTPUT.exists(), "Worker directory already exists; no repeat")
    exit_code = 0
    try:
        summary = collect_expert(runtime, tasks, task_plan, source_plan, OUTPUT)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    except Exception as exc:
        exit_code = 1
        print(json.dumps({"status": "failed_no_retry", "error_type": type(exc).__name__}))
    finally:
        OUTPUT.mkdir(parents=True, exist_ok=True)
        atomic(OUTPUT / "exit_status.json", {"exit_code": exit_code, "ended_at": datetime.now(timezone.utc).isoformat(),
                                            "training_started": False})
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
