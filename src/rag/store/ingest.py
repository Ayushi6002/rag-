"""Phase 5 ingestion runner: embed chunks, sync Qdrant & BM25, and run sanity queries."""

from __future__ import annotations

import json
import time
from pathlib import Path

from rag.chunking.schemas import Chunk
from rag.config import load_settings
from rag.logging_utils import get_logger
from rag.store.bm25_store import PersistentBM25Store
from rag.store.embedder import BGEEmbedder
from rag.store.qdrant_store import LocalQdrantStore

logger = get_logger("store.ingest")

TEST_QUERIES = [
    "logistics managers disruption index",
    "organizations using AI in 2024",
    "scaled dot-product attention",
]


def load_chunks_jsonl(chunks_path: Path) -> list[Chunk]:
    if not chunks_path.exists():
        raise FileNotFoundError(f"Chunks file not found: {chunks_path}")
    return [
        Chunk.model_validate(json.loads(line))
        for line in chunks_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def run_ingestion() -> dict[str, object]:
    """Ingest chunks.jsonl into local Qdrant + BM25, verify idempotency, and run sanity search."""
    settings = load_settings()
    chunks_path = settings.paths.chunks_dir / "chunks.jsonl"
    chunks = load_chunks_jsonl(chunks_path)
    if settings.corpus.seed_only:
        chunks = [c for c in chunks if c.doc_id == settings.corpus.seed_doc_id]

    t0 = time.perf_counter()
    embedder = BGEEmbedder(settings.models)
    embeddings = embedder.embed_passages([c.prefixed_text for c in chunks], batch_size=32)
    embed_sec = time.perf_counter() - t0

    qdrant = LocalQdrantStore(
        storage_dir=settings.paths.qdrant_dir,
        collection_name=settings.vector_store.collection_name,
        distance_metric=settings.vector_store.distance_metric,
    )
    try:
        t1 = time.perf_counter()
        sync_run1 = qdrant.sync_chunks(chunks, embeddings)
        bm25 = PersistentBM25Store(settings.paths.bm25_index_path)
        bm25_count_1 = bm25.build_and_save(chunks)
        store_sec_1 = time.perf_counter() - t1

        # Idempotency check: second sync must yield identical counts and 0 duplicates.
        sync_run2 = qdrant.sync_chunks(chunks, embeddings)
        bm25_count_2 = bm25.build_and_save(chunks)

        if sync_run1["total"] != sync_run2["total"] or bm25_count_1 != bm25_count_2:
            raise RuntimeError("Idempotency check failed: counts changed on second ingestion!")

        # Run sanity queries on both Vector and BM25.
        print("\n=== INGESTION SUMMARY ===")
        print(f"Chunks loaded: {len(chunks)}")
        print(f"Embedding dim: {embeddings.shape[1]} | Embedding time: {embed_sec:.2f}s")
        print(f"Qdrant run 1: {sync_run1} | Qdrant run 2: {sync_run2}")
        print(f"BM25 run 1: {bm25_count_1} | BM25 run 2: {bm25_count_2}")
        print(f"Store sync time (run 1): {store_sec_1:.2f}s")

        for q in TEST_QUERIES:
            q_vec = embedder.embed_query(q)
            v_hits = qdrant.search(q_vec, top_k=5)
            b_hits = bm25.search(q, top_k=5)
            print(f"\n=== QUERY: {q!r} ===")
            print("  [VECTOR TOP 5]")
            for h in v_hits:
                snippet = h.text[:110].replace("\n", " ")
                print(
                    f"    #{h.rank} ({h.score:.4f}) {h.doc_id} p.{h.page} "
                    f"[{h.chunk_type}] {snippet}..."
                )
            print("  [BM25 TOP 5]")
            for h in b_hits:
                snippet = h.text[:110].replace("\n", " ")
                print(
                    f"    #{h.rank} ({h.score:.2f}) {h.doc_id} p.{h.page} "
                    f"[{h.chunk_type}] {snippet}..."
                )

        return {
            "chunks": len(chunks),
            "embedding_dim": int(embeddings.shape[1]),
            "embed_seconds": round(embed_sec, 2),
            "store_sync_seconds": round(store_sec_1, 2),
            "qdrant_run1": sync_run1,
            "qdrant_run2": sync_run2,
            "bm25_count_run1": bm25_count_1,
            "bm25_count_run2": bm25_count_2,
        }
    finally:
        qdrant.close()


if __name__ == "__main__":
    run_ingestion()
