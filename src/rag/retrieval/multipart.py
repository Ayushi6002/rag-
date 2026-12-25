"""Multi-part question decomposition with balanced round-robin slot merging."""

from __future__ import annotations

import re
import time

from rag.retrieval.reference_expansion import expand_cross_references
from rag.retrieval.retriever import HybridRetriever, RetrievalMode
from rag.store.qdrant_store import ScoredChunk

# Split compound questions such as:
# "What share of X ... and what are Y ...?"
# "How is X evaluated ... and how does Y work?"
_MULTIPART_SPLIT_RE = re.compile(
    r"\s+and\s+(?=(?:what|how|why|which|where|when|who|compare|can)\b)",
    re.IGNORECASE,
)
_ANAPHORIC_REFERENCE_RE = re.compile(
    r"\b(?:it|its|itself|them|themselves|they|their|theirs|this|these|that|those|"
    r"he|him|his|she|her|hers|we|us|our|ours|"
    r"same|other|another|former|latter|remaining|both|either|neither|each)\b",
    re.IGNORECASE,
)
_RELATIONAL_REFERENCE_RE = re.compile(
    r"\b(?:difference|comparison|contrast|relationship|relation)\b",
    re.IGNORECASE,
)


def subquery_requires_full_query(subquery: str) -> bool:
    """Whether a sub-query is expressed as context-dependent discourse."""
    return bool(
        _ANAPHORIC_REFERENCE_RE.search(subquery)
        or (
            re.search(r"\bthe\b", subquery, re.IGNORECASE)
            and _RELATIONAL_REFERENCE_RE.search(subquery)
        )
    )


def split_multipart_query(query: str) -> list[str]:
    """Split a compound two-part question into distinct sub-questions if appropriate."""
    cleaned = query.strip()
    parts = [p.strip(" ?.,") for p in _MULTIPART_SPLIT_RE.split(cleaned) if p.strip()]
    if len(parts) < 2:
        return [cleaned]
    # Keep only substantive sub-questions (>= 4 words each).
    if any(len(p.split()) < 4 for p in parts):
        return [cleaned]
    return [f"{p}?" if not p.endswith("?") else p for p in parts]


def merge_balanced_slots(
    per_subquery_hits: list[list[ScoredChunk]],
    *,
    top_k: int = 5,
) -> list[ScoredChunk]:
    """Merge ranked hit lists round-robin so every sub-question gets balanced representation."""
    merged: list[ScoredChunk] = []
    seen_ids: set[str] = set()
    max_len = max((len(lst) for lst in per_subquery_hits), default=0)

    for slot_idx in range(max_len):
        for lst in per_subquery_hits:
            if slot_idx >= len(lst):
                continue
            cand = lst[slot_idx]
            if cand.chunk_id in seen_ids:
                continue
            seen_ids.add(cand.chunk_id)
            merged.append(cand.model_copy(update={"rank": len(merged) + 1}))
            if len(merged) >= top_k:
                return merged
    return merged


def retrieve_with_multipart(
    retriever: HybridRetriever,
    query: str,
    *,
    mode: RetrievalMode = "hybrid_rerank",
    top_k: int = 5,
) -> tuple[list[ScoredChunk], float, list[str]]:
    """Retrieve using sub-question decomposition + balanced slots when query is multi-part.

    Returns (results, total_latency_ms, sub_queries_used).
    """
    sub_queries = split_multipart_query(query)
    if len(sub_queries) == 1:
        hits, lat_ms = retriever.retrieve(query, mode=mode, top_k=top_k)
        expanded = expand_cross_references(query, hits, retriever.bm25_store, top_k=top_k)
        return expanded, lat_ms, sub_queries

    t0 = time.perf_counter()
    per_sub_hits: list[list[ScoredChunk]] = []
    # Include the full query only when a follow-up sub-question depends on prior context.
    needs_full = any(subquery_requires_full_query(sq) for sq in sub_queries[1:])
    queries_to_run = [*sub_queries, query.strip()] if needs_full else sub_queries
    for sq in queries_to_run:
        sq_hits, _ = retriever.retrieve(sq, mode=mode, top_k=top_k)
        per_sub_hits.append(sq_hits)
        slots = max(top_k, 5 * len(queries_to_run))
    merged = merge_balanced_slots(per_sub_hits, top_k=slots)
    expanded = expand_cross_references(query, merged, retriever.bm25_store, top_k=slots)
    total_ms = (time.perf_counter() - t0) * 1000.0
    return expanded, total_ms, sub_queries
