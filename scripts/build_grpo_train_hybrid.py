"""One-shot CPU BGE-M3 index, with exact source copy and no sparse writes."""

import json
import os
import shutil
import time
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from freeze_phase2a_benchmarks import read, sha

from techrag.io import digest

SOURCE = Path("outputs/related-docs-total1500-v1/batch-114")
OUT = Path("outputs/agentic-grpo-v3-prep/index-train-hybrid")
MODEL = "models/bge-m3"


def isolation(chunks, other):
    overlap = {
        k: len({r[k] for r in chunks} & {r[k] for r in other})
        for k in ("chunk_id", "doc_id", "group", "url", "product", "raw_sha256", "text")
    }
    if any(overlap.values()):
        raise ValueError(overlap)
    return overlap


def build():
    if OUT.exists():
        raise FileExistsError(OUT)
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "8"
    os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", CUDA_VISIBLE_DEVICES="")
    import faiss
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(8)
    faiss.omp_set_num_threads(8)
    source = SOURCE / "index-train/chunks.jsonl"
    chunks = read(source)
    sparse = json.loads(source.with_name("manifest.json").read_text())
    if (
        not chunks
        or any(c["split"] != "train" or c["adaptive_source_split"] != "train" for c in chunks)
        or len({c["chunk_id"] for c in chunks}) != len(chunks)
        or digest(chunks) != sparse["corpus_sha256"]
        or sparse["count"] != len(chunks)
    ):
        raise ValueError("Invalid train corpus")
    checks = {}
    for split in ("dev", "test"):
        path = SOURCE / f"index-{split}/chunks.jsonl"
        checks[split] = {"sha256": sha(path), "overlaps": isolation(chunks, read(path))}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUT.parent) as tmp:
        directory = Path(tmp) / "index"
        directory.mkdir()
        start = time.perf_counter()
        encoder = SentenceTransformer(MODEL, device="cpu", local_files_only=True)
        texts = [f"{c['title']}\n{c['version']}\n{c['text']}" for c in chunks]
        vectors = np.asarray(
            encoder.encode(texts, batch_size=12, normalize_embeddings=True, show_progress_bar=True),
            dtype="float32",
        )
        if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5):
            raise ValueError("Invalid vectors")
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        dest = directory / "vectors.faiss"
        faiss.write_index(index, str(dest))
        shutil.copyfile(source, directory / "chunks.jsonl")
        elapsed = time.perf_counter() - start
        check = faiss.read_index(str(dest))
        if not np.array_equal(check.reconstruct_n(0, len(chunks)), vectors) or sha(
            directory / "chunks.jsonl"
        ) != sha(source):
            raise ValueError("Index round trip failed")
        manifest = {
            **sparse,
            "embedding_model": MODEL,
            "device": "cpu",
            "threads": 8,
            "model_sha256": sha(Path(MODEL) / "pytorch_model.bin"),
            "dimension": index.d,
            "build_seconds": elapsed,
            "source": str(source),
            "source_sha256": sha(source),
            "vectors_sha256": sha(dest),
            "faiss_type": "IndexFlatIP",
            "normalized": True,
            "projects": dict(Counter(c["product"] for c in chunks)),
            "isolation": checks,
        }
        (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        directory.rename(OUT)
        print(manifest, sha(OUT / "manifest.json"))


if __name__ == "__main__":
    build()
