"""Reciprocal Rank Fusion (RRF) for combining BM25 and dense vector rankings."""

from __future__ import annotations

from rag.store.qdrant_store import ScoredChunk


def reciprocal_rank_fusion(
    ranked_lists: list[list[ScoredChunk]],
    *,
    k: int = 60,
    top_n: int = 30,
) -> list[ScoredChunk]:
    """Merge multiple ranked ScoredChunk lists using RRF: sum(1 / (k + rank)).

    Ranks are 1-indexed. Chunks appearing in multiple lists accumulate scores.
    """
    scores: dict[str, float] = {}
    best_chunk: dict[str, ScoredChunk] = {}

    for rlist in ranked_lists:
        for fallback_rank, chunk in enumerate(rlist, 1):
            rank = chunk.rank if chunk.rank > 0 else fallback_rank
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + (1.0 / (k + rank))
            if chunk.chunk_id not in best_chunk:
                best_chunk[chunk.chunk_id] = chunk

    ordered_ids = sorted(scores.keys(), key=lambda cid: (-scores[cid], cid))[:top_n]
    return [
        best_chunk[cid].model_copy(
            update={"score": float(scores[cid]), "rank": rank_idx, "source": "hybrid"}
        )
        for rank_idx, cid in enumerate(ordered_ids, 1)
    ]
