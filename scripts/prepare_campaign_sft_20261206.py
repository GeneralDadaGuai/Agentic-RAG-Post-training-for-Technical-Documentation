"""Freeze checked campaign rows for user-authorized experimental SFT."""

import json, collections
from pathlib import Path
from train_related_docs_pilot import ROOT, write, sha
from train_adaptive_sft import load_tokenizer, encode_checked

OUT = ROOT / "outputs/related-docs-sft-current-20261206-v1"
SOURCE = ROOT / "outputs/related-docs-total1500-v1"


def main():
    summary = json.loads((OUT / "summary.json").read_text())
    assert summary["failure_count"] == 0 and not summary["exact_duplicate_groups"], summary
    rows = [json.loads(l) for l in (OUT / "snapshot.jsonl").read_text().splitlines()]
    assert len(rows) == len({r["id"] for r in rows}) == summary["count"]
    # Completed audit only; unintegrated candidates never enter this snapshot.
    for r in rows:
        if not r["id"].startswith("total1500-"):
            continue
        d = SOURCE / ("batch-" + r["id"].split("-")[1][1:])
        assert (d / "completed.json").exists(), d
        f = d / "cross_split_checks_v5.json"
        if not f.exists():
            f = d / "cross_split_checks_v4.json"
        if f.exists():
            for check in json.loads(f.read_text()):
                assert not (
                    check.get("status") == "pending_cross_split_review" and r["id"] in check["ids"]
                ), r["id"]
                assert not any(
                    r["id"] in pair
                    for pair in check.get("duplicate_groups", []) + check.get("uncertain_pairs", [])
                ), r["id"]
    groups = {s: [r for r in rows if r["split"] == s] for s in ["train", "dev", "test"]}
    assert all(groups.values())
    tok = load_tokenizer(ROOT / "models/Qwen3-8B")
    audit = {}
    files = {}
    for split, selected in groups.items():
        (OUT / (split + ".jsonl")).write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in selected)
        )
        write(OUT / (split + ".ids.json"), [r["id"] for r in selected])
        if split == "test":
            continue
        checks = []
        with (OUT / (split + ".encoded.jsonl")).open("w") as stream:
            for r in selected:
                item, check = encode_checked(
                    r, tok, r["tools"], 16384, protocol_version=r["protocol_version"]
                )
                stream.write(json.dumps(item) + "\n")
                checks.append(check)
        audit[split] = checks
        files[split + ".encoded.jsonl"] = sha(OUT / (split + ".encoded.jsonl"))
        print("ENCODED", split, len(selected), flush=True)
    config = {
        "seed": 20261128,
        "model": str(ROOT / "models/Qwen3-8B"),
        "epochs": 2,
        "learning_rate": 5e-05,
        "batch_size": 1,
        "gradient_accumulation_steps": 8,
        "max_length": 16384,
        "lora": {"r": 16, "lora_alpha": 32, "lora_dropout": 0.05, "target_modules": "all-linear"},
    }
    write(OUT / "config.json", config)
    write(OUT / "token_audit.json", audit)
    report = {
        "scope": "user_authorized_campaign_snapshot_experimental_sft",
        "main_training_eligible": False,
        "snapshot_sha256": sha(OUT / "snapshot.jsonl"),
        "config_sha256": sha(OUT / "config.json"),
        "files": files,
        "counts": {s: len(g) for s, g in groups.items()},
        "test_used_for_training_or_validation": False,
        "mask_verified": True,
        "truncated_rows": 0,
        "quality_summary_sha256": sha(OUT / "summary.json"),
        "tokens": {
            s: {
                "input": sum(x["input_tokens"] for x in a),
                "supervised": sum(x["assistant_tokens"] for x in a),
                "max": max(x["input_tokens"] for x in a),
            }
            for s, a in audit.items()
        },
        "limitations": [
            "Clarification demonstrations remain scarce; evaluate clarification separately.",
            "No new whole-campaign semantic adjudication; semantic screening inherited from collection and seed adjudication.",
            "MCP test is previously inspected regression set, not blind evaluation.",
            "Epoch checkpoints and live tool evaluation needed; validation loss alone is insufficient.",
        ],
    }
    write(OUT / "preflight.json", report)
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
