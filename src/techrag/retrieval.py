from __future__ import annotations

import json

from .corpus import lexical_tokens
from .io import digest, load_jsonl, resolve, write_json, write_jsonl


def estimate_tokens(text):
    """Conservative byte budget, not a claim about any particular model tokenizer."""
    return len(text.encode("utf-8"))


def jaccard(left, right):
    a, b = set(lexical_tokens(left)), set(lexical_tokens(right))
    return len(a & b) / max(1, len(a | b))


def select_evidence(candidates, query, settings, count_tokens=estimate_tokens):
    if not candidates:
        return []
    mode = settings.get("selector", "topk")
    if mode not in {"topk", "mmr", "coverage"}:
        raise ValueError(f"Unknown selector: {mode}")
    # Lexical facets are only a coverage proxy. Gold evidence never enters online selection.
    facets = set(lexical_tokens(query))
    scores = [float(c["score"]) for c in candidates]
    lo, hi = min(scores), max(scores)
    pending = [{**c, "relevance": (float(c["score"]) - lo) / (hi - lo) if hi > lo else 1.0}
               for c in candidates]
    selected, covered, used = [], set(), 0
    while pending and len(selected) < settings["top_k"]:
        choices = []
        for i, candidate in enumerate(pending):
            # Budget includes metadata, not just source text.
            cost = count_tokens(json.dumps(candidate, ensure_ascii=False))
            if used + cost > settings["token_budget"]:
                continue
            gain = candidate["relevance"]
            if mode != "topk":
                redundancy = max((jaccard(candidate["text"], c["text"]) for c in selected), default=0.0)
                gain -= settings["redundancy_weight"] * redundancy
            if mode == "coverage":
                novel = (set(lexical_tokens(candidate["text"])) & facets) - covered
                gain += settings["coverage_weight"] * len(novel) / max(1, len(facets))
            choices.append((gain, -i, i, cost))
        if not choices:
            break
        _, _, index, cost = max(choices)
        candidate = pending.pop(index)
        selected.append(candidate)
        covered.update(set(lexical_tokens(candidate["text"])) & facets)
        used += cost
    return selected


def build_index(chunks_path, index_dir, embedding_model=None):
    chunks = load_jsonl(chunks_path)
    if not chunks:
        raise ValueError("Cannot index an empty corpus")
    if len({c["chunk_id"] for c in chunks}) != len(chunks):
        raise ValueError("Duplicate chunk IDs")
    directory = resolve(index_dir)
    directory.mkdir(parents=True, exist_ok=True)
    write_jsonl(directory / "chunks.jsonl", chunks)
    metadata = {"schema_version": 1, "corpus_sha256": digest(chunks), "count": len(chunks),
                "embedding_model": embedding_model}
    if embedding_model:
        import faiss
        import numpy as np
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(embedding_model, device="cpu")
        texts = [f"{c.get('title', '')}\n{c.get('version', '')}\n{c['text']}" for c in chunks]
        embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)
        embeddings = np.asarray(embeddings, dtype="float32")
        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)
        faiss.write_index(index, str(directory / "vectors.faiss"))
    write_json(directory / "manifest.json", metadata)
    return metadata


class Retriever:
    def __init__(self, index_dir, settings, count_tokens=None):
        import numpy as np
        from rank_bm25 import BM25Okapi
        self.np = np
        self.settings = settings
        self.count_tokens = count_tokens or estimate_tokens
        self.directory = resolve(index_dir)
        self.chunks = load_jsonl(self.directory / "chunks.jsonl")
        self.by_id = {c["chunk_id"]: c for c in self.chunks}
        self.manifest = json.loads((self.directory / "manifest.json").read_text())
        if digest(self.chunks) != self.manifest["corpus_sha256"]:
            raise ValueError("Index corpus changed; rebuild the index")
        self.bm25 = BM25Okapi([lexical_tokens(c.get("title", "") + " " + c["text"]) or ["_empty_"]
                               for c in self.chunks])
        self.encoder = self.dense = self.reranker = None
        if settings["mode"] == "hybrid":
            import faiss
            from sentence_transformers import SentenceTransformer
            if self.manifest["embedding_model"] != settings["embedding_model"]:
                raise ValueError("Hybrid retrieval requires rebuilding with the configured embedding model")
            self.encoder = SentenceTransformer(settings["embedding_model"], device=settings["device"])
            self.dense = faiss.read_index(str(self.directory / "vectors.faiss"))
        elif settings["mode"] != "sparse":
            raise ValueError("retrieval.mode must be sparse or hybrid")
        if settings.get("reranker_model"):
            from sentence_transformers import CrossEncoder
            device = settings.get("reranker_device", settings["device"])
            self.reranker = CrossEncoder(settings["reranker_model"], device=device)

    def candidates(self, query, version=""):
        if not query.strip():
            return []
        eligible = [i for i, c in enumerate(self.chunks) if not version or c.get("version") == version]
        if not eligible:
            return []
        sparse_scores = self.bm25.get_scores(lexical_tokens(query))
        sparse = sorted(eligible, key=lambda i: (-sparse_scores[i], self.chunks[i]["chunk_id"]))
        # Do not turn zero lexical overlap into positive sparse retrieval results.
        sparse = [i for i in sparse if sparse_scores[i] > 0][:self.settings["candidate_k"]]
        rankings = [sparse]
        if self.encoder:
            vector = self.encoder.encode([query], normalize_embeddings=True)
            # Exact index is deliberate for the small/medium project corpus. Filter before top-k selection.
            _, indices = self.dense.search(self.np.asarray(vector, dtype="float32"), len(self.chunks))
            allowed = set(eligible)
            rankings.append([int(i) for i in indices[0] if i in allowed][:self.settings["candidate_k"]])
        fused = {}
        for ranking in rankings:
            for rank, i in enumerate(ranking, 1):
                fused[i] = fused.get(i, 0.0) + 1.0 / (self.settings["rrf_k"] + rank)
        ordered = sorted(fused, key=lambda i: (-fused[i], self.chunks[i]["chunk_id"]))
        candidates = [{**self.chunks[i], "score": fused[i]} for i in ordered[:self.settings["candidate_k"]]]
        if candidates and self.reranker:
            pairs = [(query, f"Version: {c.get('version', '')}\n{c.get('title', '')}\n{c['text']}")
                     for c in candidates]
            scores = self.reranker.predict(pairs)
            for candidate, score in zip(candidates, scores):
                candidate["score"] = float(score)
            candidates.sort(key=lambda c: -c["score"])
        return candidates

    def search(self, query, version=""):
        return select_evidence(self.candidates(query, version), query, self.settings, self.count_tokens)

    def read(self, chunk_id):
        if chunk_id not in self.by_id:
            return {"error": "Unknown chunk_id"}
        chunk = self.by_id[chunk_id]
        siblings = [c for c in self.chunks if c["doc_id"] == chunk["doc_id"]]
        siblings.sort(key=lambda c: (abs(c["start"] - chunk["start"]), c["start"]))
        selected, used = [], 0
        for item in siblings:
            cost = self.count_tokens(json.dumps(item, ensure_ascii=False))
            if used + cost <= self.settings["token_budget"]:
                selected.append(item)
                used += cost
        return {"documents": sorted(selected, key=lambda c: c["start"])}


def make_tools(retriever):
    def search_docs(query: str, version: str = "") -> str:
        """Search the fixed technical-document corpus and return attributable evidence.

        Args:
            query: Search query preserving API names and any missing information.
            version: Exact version filter, or an empty string for all versions.
        """
        if len(query) > 2000 or len(version) > 100:
            return json.dumps({"error": "Tool argument exceeds size limit"})
        return json.dumps({"documents": retriever.search(query, version)}, ensure_ascii=False)

    def read_document(chunk_id: str) -> str:
        """Read a retrieved chunk and nearby chunks in the same document within the evidence budget.

        Args:
            chunk_id: Exact chunk identifier returned by search_docs.
        """
        return json.dumps(retriever.read(chunk_id), ensure_ascii=False)

    return [search_docs, read_document]
