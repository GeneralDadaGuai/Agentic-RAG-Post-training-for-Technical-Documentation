"""Opt-in product-aware retrieval contract; the frozen v1 retriever is unchanged.

Normalization uses indexed metadata only. It never infers a product from query
words, removes an unsuccessful version filter, or chooses a nearby release.
Document ranking, selection, text, and token accounting follow v1 exactly.
"""
from __future__ import annotations

import json
import re

from .corpus import lexical_tokens
from .retrieval import Retriever, select_evidence

_RELEASE = re.compile(r"v?(\d+\.\d+(?:\.\d+)*(?:[a-zA-Z][0-9A-Za-z.-]*|[-+][0-9A-Za-z.-]+)?)\Z")
_OPTION_LIMIT = 8
_LABEL_LIMIT = 100
_CATALOG_PAIR_LIMIT = 64
_CATALOG_CHAR_LIMIT = 8192


def validate_local_tool_catalog(catalog="none"):
    """Normalize the optional capability description before constructing tools."""
    if catalog is None:
        return "none"
    if not isinstance(catalog, str) or catalog not in ("none", "indexed_products_v1"):
        raise ValueError("Unknown local_tool_catalog; expected none or indexed_products_v1")
    return catalog


def local_tool_catalog_description(retriever, catalog="none"):
    """Expose only complete actual indexed product/version labels, never row text."""
    if validate_local_tool_catalog(catalog) == "none":
        return ""
    pairs = retriever.version_pairs
    if not isinstance(pairs, (set, frozenset, list, tuple)) or not pairs:
        raise ValueError("Indexed product catalog must contain actual version_pairs")
    if len(pairs) > _CATALOG_PAIR_LIMIT:
        raise ValueError("Indexed product catalog exceeds pair limit; refusing truncation")
    for pair in pairs:
        if (not isinstance(pair, (list, tuple)) or len(pair) != 2
                or any(not isinstance(label, str) or not label.strip() for label in pair)):
            raise ValueError("Indexed product catalog requires nonempty product/version labels")
        if any(len(label) > _LABEL_LIMIT for label in pair):
            raise ValueError("Indexed product catalog exceeds label limit; refusing truncation")
    records = [{"product": product, "version": version} for product, version in sorted(set(map(tuple, pairs)))]
    payload = json.dumps(records, ensure_ascii=False, separators=(",", ":"))
    if len(payload) > _CATALOG_CHAR_LIMIT:
        raise ValueError("Indexed product catalog exceeds character limit; refusing truncation")
    return ("Complete indexed product/version catalog (exact labels): " + payload + ". "
            "Only these products and versions are present in this local index; other products "
            "are not covered by the local index. This catalog describes coverage, not evidence "
            "for a factual answer.")


def _release(value):
    match = _RELEASE.fullmatch(value)
    return match.group(1) if match else None


def _pair_release(product, version):
    # A prefix is stripped only when it is exactly the indexed product name.
    # Arbitrary suffix extraction would conflate unrelated labels/snapshots.
    if product and version.startswith(product + "-"):
        return _release(version[len(product) + 1:])
    return _release(version)


def _options(pairs):
    ordered = sorted(pairs)
    options = []
    for product, version in ordered[:_OPTION_LIMIT]:
        item = {"product": product[:_LABEL_LIMIT], "version": version[:_LABEL_LIMIT]}
        if len(product) > _LABEL_LIMIT or len(version) > _LABEL_LIMIT:
            item["label_truncated"] = True
        options.append(item)
    return {"options": options, "option_count": len(ordered),
            "options_truncated": len(ordered) > _OPTION_LIMIT}


def _empty(reason, hint, pairs=()):
    return {"documents": [], "status": "empty", "reason": reason,
            "hint": hint, **_options(pairs)}


class RetrieverV2(Retriever):
    """V1 evidence retrieval with explicit, uniquely resolved product/version scope."""

    def __init__(self, index_dir, settings, count_tokens=None):
        super().__init__(index_dir, settings, count_tokens=count_tokens)
        self.version_pairs = frozenset((str(c.get("product", "")), str(c.get("version", "")))
                                       for c in self.chunks)
        self.products = frozenset(p for p, _ in self.version_pairs)

    def resolve_filter(self, version="", product=""):
        """Return a pair scope or actionable feedback; never drop a supplied filter."""
        scoped = {pair for pair in self.version_pairs if not product or pair[0] == product}
        if product and product not in self.products:
            return None, _empty("unknown_product", "Choose an indexed product from options; product names are exact.", self.version_pairs)
        if not version:
            return scoped, {"requested_version": version, "requested_product": product,
                            "resolved_version": "", "resolved_product": product,
                            "resolution": "product_only" if product else "unfiltered"}

        release = _release(version)
        if release:
            # A bare canonical release must still participate in cross-product
            # ambiguity checks against product-prefixed aliases of that release.
            matches = {pair for pair in scoped if _pair_release(*pair) == release}
        else:
            matches = {pair for pair in scoped if pair[1] == version}
        if not matches:
            return None, _empty("unknown_version", "Choose an indexed version for the intended product from options. Do not substitute a different release.", scoped)
        if len(matches) > 1:
            return None, _empty("ambiguous_version", "Set product to the intended indexed product and use its exact version from options.", matches)
        resolved_product, resolved_version = next(iter(matches))
        return matches, {"requested_version": version, "requested_product": product,
                         "resolved_version": resolved_version, "resolved_product": resolved_product,
                         "resolution": "exact" if version == resolved_version else "normalized"}

    def _scoped_candidates(self, query, pairs):
        """V1 rank/fuse/rerank algorithm, with eligibility restricted before top-k."""
        eligible = [i for i, c in enumerate(self.chunks)
                    if (str(c.get("product", "")), str(c.get("version", ""))) in pairs]
        if not query.strip() or not eligible:
            return []
        sparse_scores = self.bm25.get_scores(lexical_tokens(query))
        sparse = sorted(eligible, key=lambda i: (-sparse_scores[i], self.chunks[i]["chunk_id"]))
        sparse = [i for i in sparse if sparse_scores[i] > 0][:self.settings["candidate_k"]]
        rankings = [sparse]
        if self.encoder:
            vector = self.encoder.encode([query], normalize_embeddings=True)
            _, indices = self.dense.search(self.np.asarray(vector, dtype="float32"), len(self.chunks))
            allowed = set(eligible)
            rankings.append([int(i) for i in indices[0] if i in allowed][:self.settings["candidate_k"]])
        fused = {}
        for ranking in rankings:
            for rank, i in enumerate(ranking, 1):
                fused[i] = fused.get(i, 0.0) + 1.0 / (self.settings["rrf_k"] + rank)
        ordered = sorted(fused, key=lambda i: (-fused[i], self.chunks[i]["chunk_id"]))
        candidates = [{**self.chunks[i], "score": fused[i]}
                      for i in ordered[:self.settings["candidate_k"]]]
        if candidates and self.reranker:
            pairs_for_reranker = [(query, f"Version: {c.get('version', '')}\n{c.get('title', '')}\n{c['text']}")
                                  for c in candidates]
            scores = self.reranker.predict(pairs_for_reranker)
            for candidate, score in zip(candidates, scores):
                candidate["score"] = float(score)
            candidates.sort(key=lambda c: -c["score"])
        return candidates

    def candidates(self, query, version="", product=""):
        pairs, _ = self.resolve_filter(version, product)
        return [] if pairs is None else self._scoped_candidates(query, pairs)

    def search(self, query, version="", product=""):
        return self.search_response(query, version, product).get("documents", [])

    def search_response(self, query, version="", product=""):
        if not all(isinstance(arg, str) for arg in (query, version, product)):
            return {"error": "query, version, and product must be strings"}
        if len(query) > 2000 or len(version) > 100 or len(product) > 100:
            return {"error": "Tool argument exceeds size limit"}
        pairs, details = self.resolve_filter(version, product)
        if pairs is None:
            return details
        if not query.strip():
            return {**_empty("empty_query", "Provide a query with the exact API name or parameter being investigated."), "filter": details}
        if not pairs:
            return {**_empty("no_eligible_documents", "No indexed documents exist in the selected scope."), "filter": details}
        candidates = self._scoped_candidates(query, pairs)
        if not candidates:
            return {**_empty("no_matching_terms" if self.encoder is None else "no_candidates",
                             "Keep the intended product/version; rephrase the query using exact API names or parameter names."),
                    "filter": details}
        documents = select_evidence(candidates, query, self.settings, self.count_tokens)
        if not documents:
            return {**_empty("selection_budget", "Matching candidates exist but selection limits exclude them. Rephrase toward a smaller evidence chunk; this does not establish that the fact is absent."),
                    "filter": details}
        return {"documents": documents, "status": "ok", "reason": "matched", "filter": details}


def make_tools(retriever, *, catalog="none"):
    catalog_description = local_tool_catalog_description(retriever, catalog)
    def search_docs(query: str, version: str = "", product: str = "") -> str:
        """Search indexed technical documents with explicit product and version scope.

        Args:
            query: Search query preserving exact API names and missing information.
            version: Exact indexed version label, or a release such as 1.2.3 when it uniquely identifies one indexed product/version. Empty means all versions in the selected product. Ambiguous or unavailable versions return options and no documents; use those options to correct the filter, never substitute another release.
            product: Exact indexed product name to disambiguate a release, or empty for all products. Empty search feedback explains the reason; rephrasing cannot repair an unknown version filter.
        """
        return json.dumps(retriever.search_response(query, version, product), ensure_ascii=False)

    def read_document(chunk_id: str) -> str:
        """Read a retrieved chunk and nearby chunks in the same document within the evidence budget.

        Args:
            chunk_id: Exact chunk identifier returned by search_docs.
        """
        return json.dumps(retriever.read(chunk_id), ensure_ascii=False)

    if catalog_description:
        # Keep the parameter descriptions unchanged for get_json_schema.
        search_docs.__doc__ = search_docs.__doc__.replace(
            "\n        Args:\n", "\n        " + catalog_description + "\n\n        Args:\n", 1)
    return [search_docs, read_document]
