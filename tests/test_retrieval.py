"""Phase 6 tests for RRF fusion, selectable retrieval modes, boilerplate cleanup, and cache."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rag.chunking.schemas import Chunk
from rag.config import RetrievalConfig
from rag.retrieval.reference_expansion import expand_cross_references
from rag.retrieval.retriever import HybridRetriever
from rag.retrieval.rrf import reciprocal_rank_fusion
from rag.store.cleanup_and_cache import strip_boilerplate_from_chunks
from rag.store.embedding_cache import EmbeddingCache
from rag.store.qdrant_store import ScoredChunk


def _scored(cid: str, doc_id: str, page: int, rank: int, source: str) -> ScoredChunk:
    return ScoredChunk(
        chunk_id=cid,
        doc_id=doc_id,
        title=doc_id,
        year=2025,
        section="S",
        page=page,
        end_page=page,
        chunk_type="text",
        token_count=30,
        text=f"text {cid}",
        prefixed_text=f"[{doc_id} | S]\ntext {cid}",
        score=1.0 / rank,
        rank=rank,
        source=source,
    )


def test_rrf_combines_ranks_with_k_60() -> None:
    bm25_list = [_scored("a", "d1", 1, 1, "bm25"), _scored("b", "d2", 2, 2, "bm25")]
    vec_list = [_scored("b", "d2", 2, 1, "vector"), _scored("c", "d3", 3, 2, "vector")]

    fused = reciprocal_rank_fusion([bm25_list, vec_list], k=60, top_n=3)
    assert [r.chunk_id for r in fused] == ["b", "a", "c"]
    assert abs(fused[0].score - (1 / 62 + 1 / 61)) < 1e-9
    assert abs(fused[1].score - (1 / 61)) < 1e-9
    assert all(r.source == "hybrid" for r in fused)


def test_boilerplate_stripper_drops_pure_header_and_duplicates() -> None:
    def _c(cid: str, text: str, page: int) -> Chunk:
        return Chunk(
            chunk_id=cid,
            doc_id="stanford_ai_index_2025",
            title="AI Index 2025",
            year=2025,
            section="S",
            page=page,
            end_page=page,
            chunk_type="text",
            chunk_index=page,
            token_count=10,
            text=text,
            prefixed_text=f"[AI Index 2025 | S]\n{text}",
        )

    chunks = [
        _c("1", "Artificial Intelligence Index Report 2025", 10),
        _c("2", "Table of Contents Chapter 2 Preview", 11),
        _c("3", "Real substantive content about 78% AI adoption in 2024.", 265),
        _c("4", "Real substantive content about 78% AI adoption in 2024.", 266),
    ]
    cleaned, stats = strip_boilerplate_from_chunks(chunks)
    assert len(cleaned) == 1
    assert cleaned[0].chunk_id == "3"
    assert stats["dropped_boilerplate_chunks"] == 2
    assert stats["dropped_duplicate_chunks"] == 1


def test_embedding_cache_reuses_unchanged_text_hashes(tmp_path: Path) -> None:
    cache = EmbeddingCache(tmp_path)
    vec = np.ones((1, 8), dtype=np.float32)
    cache.put_many(["hello world"], vec)
    cache.save()

    reloaded = EmbeddingCache(tmp_path)
    assert reloaded.load() == 1
    assert reloaded.get("hello world") is not None
    assert reloaded.get("different text") is None


def test_retriever_supports_all_four_modes() -> None:
    class FakeBM25:
        def search(self, query: str, top_k: int = 30) -> list[ScoredChunk]:
            return [_scored("a", "d1", 1, 1, "bm25"), _scored("b", "d2", 2, 2, "bm25")][:top_k]

    class FakeQdrant:
        def search(self, qvec: np.ndarray, top_k: int = 30) -> list[ScoredChunk]:
            return [_scored("b", "d2", 2, 1, "vector"), _scored("c", "d3", 3, 2, "vector")][:top_k]

    class FakeEmbedder:
        def embed_query(self, query: str) -> np.ndarray:
            return np.zeros((4,), dtype=np.float32)

    class FakeReranker:
        def rerank(
            self, query: str, candidates: list[ScoredChunk], top_k: int = 5
        ) -> list[ScoredChunk]:
            rev = list(reversed(candidates))[:top_k]
            return [
                c.model_copy(update={"rank": i, "source": "reranked"}) for i, c in enumerate(rev, 1)
            ]

    retriever = HybridRetriever(
        bm25_store=FakeBM25(),  # type: ignore[arg-type]
        qdrant_store=FakeQdrant(),  # type: ignore[arg-type]
        embedder=FakeEmbedder(),  # type: ignore[arg-type]
        retrieval_config=RetrievalConfig(
            bm25_top_k=30, vector_top_k=30, hybrid_top_k=30, rrf_k=60, rerank_top_k=2
        ),
        reranker=FakeReranker(),  # type: ignore[arg-type]
    )

    for mode, expected_source in [
        ("bm25", "bm25"),
        ("vector", "vector"),
        ("hybrid", "hybrid"),
        ("hybrid_rerank", "reranked"),
    ]:
        hits, latency_ms = retriever.retrieve("test query", mode=mode)  # type: ignore[arg-type]
        assert len(hits) == 2
        assert hits[0].source == expected_source
        assert latency_ms >= 0.0

    with pytest.raises(ValueError):
        bad: Any = "invalid_mode"
        retriever.retrieve("test", mode=bad)


def test_cross_reference_expansion_appends_same_document_definition() -> None:
    mention = _scored("mention", "doc_a", 1, 1, "rerank")
    mention = mention.model_copy(
        update={"text": "Table 10 projects the 2030 results.", "prefixed_text": "Table 10"}
    )
    other_table = _scored("other_table", "doc_b", 1, 1, "bm25")
    other_table = other_table.model_copy(
        update={
            "chunk_type": "table",
            "text": "Table 10. Results from another document.",
        }
    )
    same_table = _scored("same_table", "doc_a", 2, 1, "bm25")
    same_table = same_table.model_copy(
        update={"chunk_type": "table", "text": "Table 10. Projected values.\n| A | B |"}
    )

    class FakeBM25:
        _chunks = [other_table, same_table]

        def search(self, query: str, top_k: int = 30) -> list[ScoredChunk]:
            return [other_table, same_table]

    expanded = expand_cross_references(
        "What are the 2030 results?",
        [mention],
        FakeBM25(),  # type: ignore[arg-type]
    )

    assert [h.chunk_id for h in expanded[:1]] == ["mention"]
    assert [h.chunk_id for h in expanded[1:]] == ["same_table"]
    assert all(h.doc_id != "doc_b" for h in expanded)


def test_cross_reference_expansion_never_uses_other_document_definition() -> None:
    mention = _scored("mention", "doc_a", 1, 1, "rerank")
    mention = mention.model_copy(
        update={"text": "Equation 7 is discussed below.", "prefixed_text": "Equation 7"}
    )
    other_equation = _scored("other_equation", "doc_b", 1, 1, "bm25")
    other_equation = other_equation.model_copy(
        update={"chunk_type": "equation", "text": "Example = value (7)"}
    )

    class FakeBM25:
        _chunks = [other_equation]

        def search(self, query: str, top_k: int = 30) -> list[ScoredChunk]:
            return [other_equation]

    expanded = expand_cross_references(
        "What does it say?",
        [mention],
        FakeBM25(),  # type: ignore[arg-type]
    )

    assert [h.chunk_id for h in expanded] == ["mention"]


def test_multipart_independent_subquestions_do_not_run_full_query() -> None:
    from rag.retrieval.multipart import retrieve_with_multipart

    seen_queries: list[str] = []

    class FakeBM25:
        def search(self, query: str, top_k: int = 30) -> list[ScoredChunk]:
            return []

    class FakeRetriever:
        bm25_store = FakeBM25()

        def retrieve(
            self, query: str, mode: str = "hybrid_rerank", top_k: int = 5
        ) -> tuple[list[ScoredChunk], float]:
            seen_queries.append(query)
            if "both" in query.lower() or ("doc a" in query.lower() and "doc b" in query.lower()):
                return [_scored("c_both", "doc_a", 1, 1, "hybrid")], 1.0
            if "doc a" in query.lower():
                return [_scored("c_a", "doc_a", 2, 1, "hybrid")], 1.0
            return [_scored("c_b", "doc_b", 3, 1, "hybrid")], 1.0

    # Independent sub-questions: only sub-queries are run (matches main).
    query = "How does Doc A handle attention and how does Doc B handle retrieval?"
    hits, _, sub_qs = retrieve_with_multipart(FakeRetriever(), query, top_k=5)  # type: ignore[arg-type]
    assert len(sub_qs) == 2
    assert seen_queries == sub_qs
    doc_ids = {h.doc_id for h in hits}
    assert {"doc_a", "doc_b"}.issubset(doc_ids)


def test_multipart_context_dependent_subquestion_runs_full_query() -> None:
    from rag.retrieval.multipart import retrieve_with_multipart

    seen_queries: list[str] = []

    class FakeBM25:
        def search(self, query: str, top_k: int = 30) -> list[ScoredChunk]:
            return []

    class FakeRetriever:
        bm25_store = FakeBM25()

        def retrieve(
            self, query: str, mode: str = "hybrid_rerank", top_k: int = 5
        ) -> tuple[list[ScoredChunk], float]:
            seen_queries.append(query)
            return [_scored("c_a", "doc_a", 1, 1, "hybrid")], 1.0

    # This follow-up uses both a definite relational reference and an anaphoric pronoun.
    dep_query = "How does Doc A differ from Doc B and what is the difference between them?"
    _, _, dep_sub_qs = retrieve_with_multipart(FakeRetriever(), dep_query, top_k=5)  # type: ignore[arg-type]
    assert len(dep_sub_qs) == 2
    assert dep_query in seen_queries
    assert len(seen_queries) == 3
    assert seen_queries[:2] == dep_sub_qs


def test_multipart_context_dependent_subquestion_with_it_runs_full_query() -> None:
    from rag.retrieval.multipart import retrieve_with_multipart

    seen_queries: list[str] = []

    class FakeBM25:
        def search(self, query: str, top_k: int = 30) -> list[ScoredChunk]:
            return []

    class FakeRetriever:
        bm25_store = FakeBM25()

        def retrieve(
            self, query: str, mode: str = "hybrid_rerank", top_k: int = 5
        ) -> tuple[list[ScoredChunk], float]:
            seen_queries.append(query)
            return [_scored("c_a", "doc_a", 1, 1, "hybrid")], 1.0

    dep_query = "How does Doc A handle attention and how does it compare with Doc B?"
    _, _, dep_sub_qs = retrieve_with_multipart(FakeRetriever(), dep_query, top_k=5)  # type: ignore[arg-type]
    assert dep_query in seen_queries
    assert len(seen_queries) == 3
