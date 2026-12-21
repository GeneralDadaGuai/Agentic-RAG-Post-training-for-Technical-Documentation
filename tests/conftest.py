"""Generate small, isolated inputs for the same file and hash checks used in evaluation."""

import json
from pathlib import Path

import pytest


def json_lines(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


@pytest.fixture
def checkpoints(tmp_path, monkeypatch):
    import run_grpo_v3_dev_select as dev
    import run_final_blind_ablation_v1 as blind

    monkeypatch.setattr(dev, "ROOT", tmp_path)
    for arm in dev.WEIGHTS:
        path = Path(dev.config(arm)["adapter"])
        path.mkdir(parents=True)
        config = path / "adapter_config.json"
        config.write_text(json.dumps({"family": arm.split("_")[0]}))
        weights = path / "adapter_model.safetensors"
        weights.write_bytes(arm.encode())
        monkeypatch.setattr(dev, "SFT_CONFIG" if arm == "sft_306" else "GRPO_CONFIG", dev.sha(config))
        monkeypatch.setitem(dev.WEIGHTS, arm, dev.sha(weights))
        if arm in blind.WEIGHTS:
            monkeypatch.setitem(blind.WEIGHTS, arm, dev.sha(weights))


@pytest.fixture
def dev_bundle(tmp_path, monkeypatch):
    import run_grpo_v3_dev_select as dev

    root = tmp_path / "eval-dev-retrieval-v1"
    monkeypatch.setattr(dev, "DEV", root)
    monkeypatch.setattr(dev, "OUT", tmp_path)
    tasks = [
        dict(id=str(i), question=f"Query {i}", project="mcp" if i < 18 else "sentence-transformers")
        for i in range(40)
    ]
    public = root / "public_tasks.jsonl"
    json_lines(public, tasks)
    dev.write(root / "manifest.json", {"projects": dev.ab.PROJECTS, "files": {public.name: dev.sha(public)}})
    monkeypatch.setattr(dev, "MANIFEST_SHA", dev.sha(root / "manifest.json"))
    rubrics = tmp_path / "dev_rubrics.jsonl"
    json_lines(rubrics, [dict(t, requirements=[dict(id="r1", text="Example")]) for t in tasks])
    monkeypatch.setattr(dev, "RUBRIC_SHA", dev.sha(rubrics))
    dev.write(tmp_path / "rubric_lock.json", {"sha256": dev.RUBRIC_SHA})


@pytest.fixture
def blind_bundle(tmp_path, monkeypatch):
    import run_final_blind_ablation_v1 as f
    from techrag.retrieval import digest

    root = tmp_path / "blind-test-v1"
    index = root / "mcp"
    monkeypatch.setattr(f, "ROOT", tmp_path)
    monkeypatch.setattr(f, "BLIND", root)
    monkeypatch.setattr(f, "INDEX", index)
    (tmp_path / ".env").touch()  # Empty file for the balance wake-up timestamp.
    corpus = [dict(chunk_id="a", title="Example", product="mcp", version="v1", text="Synthetic text")]
    json_lines(index / "chunks.jsonl", corpus)
    f.write(index / "manifest.json", {"corpus_sha256": digest(corpus)})
    tasks, refs = [], []
    for i in range(59):
        question = i - 3 if 3 <= i < 6 else i
        task = dict(id=str(i), question=f"Query {question}", project="mcp" if i < 45 else "general")
        tasks.append(task)
        refs.append(
            dict(
                **task,
                reference_answer="Example",
                gold_chunk_ids=[],
                reviewed=False,
                route_observed="local" if i < 33 else "mixed" if i < 45 else None,
                category="clarification" if i < 54 else "direct",
            )
        )
    json_lines(root / "public_tasks.jsonl", tasks)
    json_lines(root / "private_references.jsonl", refs)
    monkeypatch.setattr(f, "FILES", {name: f.sha(root / name) for name in f.FILES})
    f.write(
        root / "manifest.json",
        dict(
            files=f.FILES,
            corpora={"mcp": {"sha256": f.sha(index / "chunks.jsonl")}},
            internal_duplicate_question_groups=[[str(i), str(i + 3)] for i in range(3)],
        ),
    )
    monkeypatch.setattr(f, "MANIFEST_SHA", f.sha(root / "manifest.json"))
