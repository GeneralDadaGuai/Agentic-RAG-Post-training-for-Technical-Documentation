from __future__ import annotations

import re

from .io import digest, load_jsonl, resolve, write_jsonl


def lexical_tokens(text):
    # Preserve API identifiers; individual Han characters avoid requiring an external tokenizer in sparse mode.
    return re.findall(r"[a-z0-9_./:+-]+|[\u3400-\u9fff]", text.lower())


def import_documents(source, output):
    source = resolve(source)
    if source.is_dir():
        rows = []
        for path in sorted(source.rglob("*")):
            if path.suffix.lower() not in {".md", ".txt"}:
                continue
            relative = path.relative_to(source).as_posix()
            rows.append({"doc_id": digest(relative)[:16], "title": path.stem,
                         "text": path.read_text(encoding="utf-8"), "url": relative,
                         "group": relative, "version": "", "product": "", "source_type": "local"})
    elif source.suffix == ".jsonl":
        rows = load_jsonl(source)
    elif source.suffix == ".parquet":
        from datasets import load_dataset
        rows = list(load_dataset("parquet", data_files=str(source), split="train"))
    else:
        raise ValueError("Use a Markdown/text directory, JSONL file, or Parquet file")
    normalized = []
    seen = set()
    for row in rows:
        text = row.get("text", row.get("content", ""))
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Each document requires nonempty text or content")
        doc_id = str(row.get("doc_id") or digest([row.get("url"), text])[:16])
        if doc_id in seen:
            raise ValueError(f"Duplicate doc_id: {doc_id}")
        seen.add(doc_id)
        normalized.append({**row, "doc_id": doc_id, "text": text,
                           "title": row.get("title", doc_id), "url": row.get("url", ""),
                           "group": row.get("group", doc_id), "version": str(row.get("version", ""))})
    if not normalized:
        raise ValueError("No documents found")
    write_jsonl(output, normalized)
    return len(normalized)


def chunk_documents(documents, max_chars=1000):
    if max_chars < 100:
        raise ValueError("max_chars must be at least 100")
    chunks = []
    for doc in documents:
        # Character offsets remain exact, allowing citations to be checked against the original source.
        text = doc["text"]
        start = 0
        number = 0
        while start < len(text):
            end = min(start + max_chars, len(text))
            if end < len(text):
                boundary = text.rfind("\n\n", start + max_chars // 2, end)
                if boundary > start:
                    end = boundary + 2
            body = text[start:end]
            if body.strip():
                chunks.append({**doc, "chunk_id": f"{doc['doc_id']}:{number:03d}",
                               "text": body, "start": start, "end": end, "parent_id": doc["doc_id"]})
                number += 1
            start = end
    return chunks


def validate_qa(rows, chunks):
    ids = {c["chunk_id"] for c in chunks}
    seen = set()
    for row in rows:
        for key in ("id", "question", "group", "answerable", "answer", "evidence_ids", "answer_groups"):
            if key not in row:
                raise ValueError(f"QA missing {key}")
        if row["id"] in seen:
            raise ValueError(f"Duplicate QA id: {row['id']}")
        seen.add(row["id"])
        if not isinstance(row["answerable"], bool):
            raise ValueError("answerable must be a boolean")
        missing = set(row["evidence_ids"]) - ids
        if missing:
            raise ValueError(f"{row['id']}: nonexistent evidence: {sorted(missing)}")
        if row["answerable"] and (not row["evidence_ids"] or not row["answer_groups"]):
            raise ValueError(f"{row['id']}: answerable QA requires evidence and answer groups")
        if any(not group or any(not isinstance(a, str) or not a.strip() for a in group)
               for group in row["answer_groups"]):
            raise ValueError("answer_groups must contain nonempty lists of nonempty answer aliases")


def split_qa(rows, seed=42):
    import random
    groups = sorted({row["group"] for row in rows})
    if len(groups) < 3:
        raise ValueError("At least three document groups are required for train/dev/test")
    random.Random(seed).shuffle(groups)
    n_test = max(1, len(groups) // 5)
    n_dev = max(1, len(groups) // 5)
    mapping = {g: "test" if i < n_test else "dev" if i < n_test + n_dev else "train"
               for i, g in enumerate(groups)}
    question_groups = {}
    result = {key: [] for key in ("train", "dev", "test")}
    for row in rows:
        signature = " ".join(lexical_tokens(row["question"]))
        split = mapping[row["group"]]
        if signature in question_groups and question_groups[signature] != split:
            raise ValueError("Identical normalized question crosses data splits")
        question_groups[signature] = split
        result[split].append({**row, "split": split})
    return result
