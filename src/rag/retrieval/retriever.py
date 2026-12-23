"""Unified retriever supporting selectable bm25, vector, hybrid, and hybrid_rerank modes."""

from __future__ import annotations

import time
from typing import Literal

from rag.config import RetrievalConfig
from rag.retrieval.reranker import CrossEncoderReranker
from rag.retrieval.rrf import reciprocal_rank_fusion
from rag.store.bm25_store import PersistentBM25Store
from rag.store.embedder import BGEEmbedder
from rag.store.qdrant_store import LocalQdrantStore, ScoredChunk

RetrievalMode = Literal["bm25", "vector", "hybrid", "hybrid_rerank"]


class HybridRetriever:
    """Executes selectable retrieval modes over aligned BM25 and Qdrant stores."""

    def __init__(
        self,
        *,
        bm25_store: PersistentBM25Store,
        qdrant_store: LocalQdrantStore,
        embedder: BGEEmbedder,
        retrieval_config: RetrievalConfig,
        reranker: CrossEncoderReranker | None = None,
    ) -> None:
        self.bm25_store = bm25_store
        self.qdrant_store = qdrant_store
        self.embedder = embedder
        self.config = retrieval_config
        self.reranker = reranker

    def retrieve(
        self,
        query: str,
        *,
        mode: RetrievalMode = "hybrid_rerank",
        top_k: int | None = None,
    ) -> tuple[list[ScoredChunk], float]:
        """Run retrieval in the requested mode and return (ranked_chunks, latency_ms)."""
        final_k = top_k if top_k is not None else self.config.rerank_top_k
        t0 = time.perf_counter()

        if mode == "bm25":
            results = self.bm25_store.search(query, top_k=final_k)
        elif mode == "vector":
            q_vec = self.embedder.embed_query(query)
            results = self.qdrant_store.search(q_vec, top_k=final_k)
        elif mode == "hybrid":
            bm25_hits = self.bm25_store.search(query, top_k=self.config.bm25_top_k)
            q_vec = self.embedder.embed_query(query)
            vec_hits = self.qdrant_store.search(q_vec, top_k=self.config.vector_top_k)
            results = reciprocal_rank_fusion(
                [bm25_hits, vec_hits],
                k=self.config.rrf_k,
                top_n=final_k,
            )
        elif mode == "hybrid_rerank":
            if self.reranker is None:
                raise RuntimeError("hybrid_rerank mode requires a CrossEncoderReranker instance.")
            bm25_hits = self.bm25_store.search(query, top_k=self.config.bm25_top_k)
            q_vec = self.embedder.embed_query(query)
            vec_hits = self.qdrant_store.search(q_vec, top_k=self.config.vector_top_k)
            fused = reciprocal_rank_fusion(
                [bm25_hits, vec_hits],
                k=self.config.rrf_k,
                top_n=self.config.hybrid_top_k,
            )
            results = self.reranker.rerank(query, fused, top_k=final_k)
        else:
            raise ValueError(f"Unsupported retrieval mode: {mode!r}")

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return results, latency_ms
