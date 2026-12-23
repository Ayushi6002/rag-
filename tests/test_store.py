"""Phase 5 tests for idempotent Qdrant + BM25 storage, stale removal, and normalization."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from rag.chunking.schemas import Chunk
from rag.store.bm25_store import PersistentBM25Store, tokenize_for_bm25
from rag.store.qdrant_store import LocalQdrantStore


def _make_chunk(cid: str, doc_id: str, text: str, page: int = 1) -> Chunk:
    return Chunk(
        chunk_id=cid,
        doc_id=doc_id,
        title=f"Title {doc_id}",
        year=2025,
        section="1. Intro",
        page=page,
        end_page=page,
        chunk_type="text",
        chunk_index=1,
        token_count=20,
        text=text,
        prefixed_text=f"[Title {doc_id} (2025) | 1. Intro]\n{text}",
    )


def _normalized_vec(seed: int, dim: int = 16) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(dim,)).astype(np.float32)
    return v / np.linalg.norm(v)


def test_bm25_tokenizer_preserves_decimals() -> None:
    toks = tokenize_for_bm25("Logistics managers DI = 0.77 and saved 2.2 hours (78%).")
    assert "0.77" in toks
    assert "2.2" in toks
    assert "78" in toks


def test_qdrant_and_bm25_idempotent_reingest_and_stale_removal(tmp_path: Path) -> None:
    c1 = _make_chunk("00000000-0000-5000-8000-000000000001", "doc_a", "logistics managers 0.77")
    c2 = _make_chunk(
        "00000000-0000-5000-8000-000000000002", "doc_b", "scaled dot-product attention"
    )
    c_stale = _make_chunk("00000000-0000-5000-8000-000000000003", "doc_c", "stale obsolete chunk")

    e1 = np.vstack([_normalized_vec(1), _normalized_vec(2), _normalized_vec(3)])
    e2 = np.vstack([_normalized_vec(1), _normalized_vec(2)])

    qdrant = LocalQdrantStore(tmp_path / "qdrant", "test_col", "Cosine")
    bm25 = PersistentBM25Store(tmp_path / "bm25.pkl")
    try:
        # Initial ingest with 3 chunks.
        s1 = qdrant.sync_chunks([c1, c2, c_stale], e1)
        b1 = bm25.build_and_save([c1, c2, c_stale])
        assert s1["total"] == 3
        assert b1 == 3

        # Re-ingest same 3 chunks -> identical counts, 0 duplicates.
        s2 = qdrant.sync_chunks([c1, c2, c_stale], e1)
        b2 = bm25.build_and_save([c1, c2, c_stale])
        assert s2["total"] == 3
        assert s2["deleted_stale"] == 0
        assert b2 == 3

        # Re-ingest only 2 chunks -> stale chunk MUST be deleted from both stores.
        s3 = qdrant.sync_chunks([c1, c2], e2)
        b3 = bm25.build_and_save([c1, c2])
        assert s3["total"] == 2
        assert s3["deleted_stale"] == 1
        assert b3 == 2
        assert bm25.chunk_ids() == {c1.chunk_id, c2.chunk_id}

        # Verify BM25 reload and search.
        bm25_reloaded = PersistentBM25Store(tmp_path / "bm25.pkl")
        assert bm25_reloaded.load() == 2
        hits = bm25_reloaded.search("logistics managers 0.77", top_k=2)
        assert hits[0].chunk_id == c1.chunk_id

        # Verify Qdrant vector search.
        v_hits = qdrant.search(_normalized_vec(1), top_k=2)
        assert v_hits[0].chunk_id == c1.chunk_id
        assert abs(v_hits[0].score - 1.0) < 1e-4
    finally:
        qdrant.close()
