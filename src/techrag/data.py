from __future__ import annotations

import json
import random

from .corpus import chunk_documents, split_qa, validate_qa
from .io import digest, resolve, write_json, write_jsonl
from .protocol import initial_messages


def create_demo(directory="data/demo", seed=42):
    """Generate fictional, templated fixtures. Never report their scores as real-world performance."""
    documents, questions = [], []
    rng = random.Random(seed)
    for number in range(20):
        product = f"DemoKit{number:02d}"
        family = f"module-{number:02d}"
        old = f"legacy_mode_{number}"
        new = f"engine_mode_{number}"
        limit = rng.choice([64, 96, 128, 192, 256])
        docs = [
            ("v1", "legacy", f"{product} v1: {old}=true enables the legacy engine. This applies only to v1."),
            ("v2", "migration", f"{product} v2 removed {old}. Replace it with {new}=fast. This change applies to v2."),
            ("v2", "limits", f"{product} v2: {new}=fast permits at most {limit} workers. Legacy configuration files require conversion."),
            ("v2", "similar", f"{product} v2: engine_cache_{number} controls caching, not engine selection."),
        ]
        ids = {}
        for version, section, text in docs:
            doc_id = f"{product}-{version}-{section}"
            ids[section] = f"{doc_id}:000"
            documents.append({"doc_id": doc_id, "group": family, "product": product, "version": version,
                              "title": f"{product} {section}", "text": text, "source_type": "synthetic_fixture",
                              "url": f"https://example.invalid/{product}/{version}/{section}"})
        specs = [
            ("single", f"{product} v2: what replaces {old}?", f"Use {new}=fast.", [[f"{new}=fast"]], [ids["migration"]], True),
            ("multi", f"{product} v2: what replaces {old}, and how many workers are supported?",
             f"Use {new}=fast, with at most {limit} workers.", [[f"{new}=fast"], [str(limit)]],
             [ids["migration"], ids["limits"]], True),
            ("version", f"{product} v1: how is the legacy engine enabled?", f"Set {old}=true.",
             [[f"{old}=true"]], [ids["legacy"]], True),
            ("unanswerable", f"{product} v3: what is the certified encryption algorithm?",
             "The corpus has no v3 encryption specification.", [], [], False),
        ]
        for kind, query, answer, groups, evidence, answerable in specs:
            questions.append({"id": f"{product}-{kind}", "group": family, "question": query,
                              "answer": answer, "answer_groups": groups, "evidence_ids": evidence,
                              "answerable": answerable, "type": kind, "version": "v1" if kind == "version" else "v2" if answerable else "v3",
                              "forbidden_answers": [], "synthetic": True})
    chunks = chunk_documents(documents)
    validate_qa(questions, chunks)
    write_jsonl(resolve(directory) / "documents.jsonl", documents)
    write_jsonl(resolve(directory) / "chunks.jsonl", chunks)
    write_jsonl(resolve(directory) / "qa.jsonl", questions)
    for split, rows in split_qa(questions, seed).items():
        write_jsonl(resolve(directory) / f"{split}.jsonl", rows)
    write_json(resolve(directory) / "manifest.json", {"synthetic": True, "seed": seed,
               "warning": "Templated fictional fixtures for integration only; not a benchmark.",
               "corpus_sha256": digest(chunks), "qa_sha256": digest(questions)})
    return {"documents": len(documents), "questions": len(questions)}


def tool_message(name, arguments):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"type": "function", "function": {"name": name, "arguments": arguments}}]}


def demo_trajectories(qa_rows, tools):
    """Use gold IDs only in the explicitly labeled synthetic bootstrap generator."""
    tool_map = {tool.__name__: tool for tool in tools}
    trajectories = []
    for qa in qa_rows:
        if not qa.get("synthetic"):
            raise ValueError("Demo trajectories are restricted to synthetic fixtures; use teacher for real data")
        messages = initial_messages(qa["question"])
        arguments = {"query": qa["question"], "version": qa.get("version", "")}
        messages.append(tool_message("search_docs", arguments))
        messages.append({"role": "tool", "name": "search_docs", "content": tool_map["search_docs"](**arguments)})
        from .protocol import observed_documents
        for evidence in qa["evidence_ids"]:
            if evidence not in observed_documents(messages):
                arguments = {"chunk_id": evidence}
                messages.append(tool_message("read_document", arguments))
                messages.append({"role": "tool", "name": "read_document", "content": tool_map["read_document"](**arguments)})
        observed = observed_documents(messages)
        if any(e not in observed for e in qa["evidence_ids"]):
            raise ValueError("Demo evidence exceeds tool budget; increase retrieval.token_budget")
        citations = [{"chunk_id": key, "quote": observed[key]["text"]} for key in qa["evidence_ids"]]
        messages.append({"role": "assistant", "content": json.dumps(
            {"answer": qa["answer"], "abstain": not qa["answerable"], "citations": citations}, ensure_ascii=False)})
        trajectories.append({**qa, "messages": messages, "trajectory_source": "synthetic_gold_bootstrap"})
    return trajectories


def filter_trajectories(rows, max_calls=6):
    from .rewards import score_trajectory
    accepted, rejected = [], []
    for row in rows:
        metrics = score_trajectory(row["messages"], row)
        reason = None
        if not metrics["answer_correct_proxy"]:
            reason = "answer_proxy_failed"
        elif metrics["evidence_proxy"] < 0.99:
            reason = "evidence_proxy_failed"
        elif metrics["calls"] > max_calls or metrics["failures"]:
            reason = "invalid_or_excessive_tools"
        if reason:
            rejected.append({**row, "rejection_reason": reason, "quality_metrics": metrics})
        else:
            accepted.append({**row, "quality_metrics": metrics})
    return accepted, rejected


def assert_disjoint(train_rows, eval_rows):
    if {r["group"] for r in train_rows} & {r["group"] for r in eval_rows}:
        raise ValueError("Training and validation document groups overlap")
    if {r["id"] for r in train_rows} & {r["id"] for r in eval_rows}:
        raise ValueError("Training and validation IDs overlap")
