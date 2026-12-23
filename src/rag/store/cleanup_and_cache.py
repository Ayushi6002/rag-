"""Strip repeated running headers/footers, drop boilerplate chunks, and re-ingest with cache."""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from typing import Any

import numpy as np

from rag.chunking.schemas import Chunk
from rag.config import load_settings
from rag.store.bm25_store import PersistentBM25Store
from rag.store.embedder import BGEEmbedder
from rag.store.embedding_cache import EmbeddingCache
from rag.store.qdrant_store import LocalQdrantStore

PURE_BOILERPLATE_RE = re.compile(
    r"^(?:"
    r"artificial intelligence index report 2025|"
    r"table of contents\s+chapter\s+\d+\s+preview\s*\d*|"
    r"appendix\s+table\s+of\s+contents|"
    r"working paper|"
    r"continued on next page|"
    r"\d+"
    r")$",
    re.IGNORECASE,
)


def strip_boilerplate_from_chunks(chunks: list[Chunk]) -> tuple[list[Chunk], dict[str, Any]]:
    """Remove repeated running headers/footers across all docs & drop boilerplate-only chunks."""
    # Detect lines repeating >= 8 times inside a document (excluding markdown table rules).
    by_doc: dict[str, list[Chunk]] = {}
    for ch in chunks:
        by_doc.setdefault(ch.doc_id, []).append(ch)

    repeated_lines_by_doc: dict[str, set[str]] = {}
    for did, dchunks in by_doc.items():
        lc: Counter[str] = Counter()
        for ch in dchunks:
            for ln in ch.text.splitlines():
                norm = re.sub(r"\s+", " ", ln.strip())
                if (
                    len(norm) >= 12
                    and len(norm) <= 90
                    and not norm.startswith("|")
                    and not norm.endswith(":")
                ):
                    lc[norm] += 1
        repeated = {
            line
            for line, count in lc.items()
            if count >= 8
            and (
                "report 2025" in line.lower()
                or "table of contents" in line.lower()
                or "working paper" in line.lower()
                or "continued on next page" in line.lower()
                or "evaluating large language models trained on code" in line.lower()
                or "rag-fusion: a new take" in line.lower()
                or "source: ai index" in line.lower()
            )
        }
        if repeated:
            repeated_lines_by_doc[did] = repeated

    kept: list[Chunk] = []
    seen_exact: set[tuple[str, str]] = set()
    lines_stripped = 0
    dropped_boilerplate = 0
    dropped_duplicates = 0
    dropped_examples: list[str] = []

    for ch in chunks:
        bad_lines = repeated_lines_by_doc.get(ch.doc_id, set())
        new_lines: list[str] = []
        changed = False
        for ln in ch.text.splitlines():
            norm = re.sub(r"\s+", " ", ln.strip())
            if (norm in bad_lines or PURE_BOILERPLATE_RE.match(norm)) and (
                ch.chunk_type != "table" or PURE_BOILERPLATE_RE.match(norm)
            ):
                lines_stripped += 1
                changed = True
                continue
            new_lines.append(ln)

        cleaned_text = re.sub(r"\n{3,}", "\n\n", "\n".join(new_lines)).strip()
        # Check if remaining content is empty, tiny boilerplate, or pure double-glyph banner.
        flat = re.sub(r"\s+", " ", cleaned_text).strip()
        is_empty_or_boilerplate = (
            len(flat) < 20
            or bool(PURE_BOILERPLATE_RE.match(flat))
            or ("aarrttiifificciiaall" in flat.lower() and flat.startswith("Table of Contents"))
        )
        if is_empty_or_boilerplate:
            dropped_boilerplate += 1
            if len(dropped_examples) < 8:
                dropped_examples.append(f"{ch.doc_id} p.{ch.page}: {ch.text[:70]!r}")
            continue

        dedup_key = (ch.doc_id, flat)
        if dedup_key in seen_exact:
            dropped_duplicates += 1
            continue
        seen_exact.add(dedup_key)

        if changed:
            prefix = ch.prefixed_text.split("\n", 1)[0] + "\n"
            kept.append(
                ch.model_copy(
                    update={"text": cleaned_text, "prefixed_text": prefix + cleaned_text}
                )
            )
        else:
            kept.append(ch)

    stats: dict[str, Any] = {
        "input_chunks": len(chunks),
        "output_chunks": len(kept),
        "lines_stripped": lines_stripped,
        "dropped_boilerplate_chunks": dropped_boilerplate,
        "dropped_duplicate_chunks": dropped_duplicates,
        "total_chunks_removed": len(chunks) - len(kept),
        "repeated_lines_detected": {k: sorted(v) for k, v in repeated_lines_by_doc.items()},
        "dropped_examples": dropped_examples,
    }
    return kept, stats


def seed_cache_from_qdrant(qdrant: LocalQdrantStore, cache: EmbeddingCache) -> int:
    """Seed the hash-based embedding cache from vectors already stored in Qdrant."""
    existing_collections = {c.name for c in qdrant.client.get_collections().collections}
    if qdrant.collection_name not in existing_collections:
        return 0
    texts: list[str] = []
    vecs: list[np.ndarray] = []
    offset: Any = None
    while True:
        points, next_offset = qdrant.client.scroll(
            collection_name=qdrant.collection_name,
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=True,
        )
        for pt in points:
            payload = pt.payload or {}
            ptxt = payload.get("prefixed_text")
            if ptxt and pt.vector is not None:
                texts.append(str(ptxt))
                vecs.append(np.asarray(pt.vector, dtype=np.float32))
        if next_offset is None:
            break
        offset = next_offset
    if texts:
        cache.put_many(texts, np.vstack(vecs))
    return len(texts)


def run_cleanup_and_reingest() -> dict[str, Any]:
    """Strip boilerplate, reuse cached embeddings, re-ingest Qdrant + BM25, show top 5."""
    settings = load_settings()
    chunks_path = settings.paths.chunks_dir / "chunks.jsonl"
    raw_chunks = [
        Chunk.model_validate(json.loads(line))
        for line in chunks_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    cleaned_chunks, stats = strip_boilerplate_from_chunks(raw_chunks)
    with chunks_path.open("w", encoding="utf-8") as f:
        for ch in cleaned_chunks:
            f.write(ch.model_dump_json() + "\n")

    report_path = settings.paths.chunks_dir / "boilerplate_cleanup_report.json"
    report_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")

    qdrant = LocalQdrantStore(
        storage_dir=settings.paths.qdrant_dir,
        collection_name=settings.vector_store.collection_name,
        distance_metric=settings.vector_store.distance_metric,
    )
    try:
        cache = EmbeddingCache(settings.paths.chunks_dir)
        loaded = cache.load()
        if loaded == 0:
            seeded = seed_cache_from_qdrant(qdrant, cache)
            print(f"Seeded embedding cache from Qdrant: {seeded} vectors")

        # Identify which chunks actually need embedding.
        to_embed_indices: list[int] = []
        to_embed_texts: list[str] = []
        cached_count = 0
        ordered_vecs: list[np.ndarray | None] = [None] * len(cleaned_chunks)

        for idx, ch in enumerate(cleaned_chunks):
            hit = cache.get(ch.prefixed_text)
            if hit is not None:
                ordered_vecs[idx] = hit
                cached_count += 1
            else:
                to_embed_indices.append(idx)
                to_embed_texts.append(ch.prefixed_text)

        t0 = time.perf_counter()
        embedder = BGEEmbedder(settings.models)
        if to_embed_texts:
            print(f"Re-embedding {len(to_embed_texts)} changed/new chunk(s)...")
            new_vecs = embedder.embed_passages(to_embed_texts, batch_size=32)
            cache.put_many(to_embed_texts, new_vecs)
            for pos, orig_idx in enumerate(to_embed_indices):
                ordered_vecs[orig_idx] = new_vecs[pos]
        else:
            print("All chunks hit embedding cache (0 re-embedded).")
        cache.save()
        embed_sec = time.perf_counter() - t0

        embeddings = np.vstack([v for v in ordered_vecs if v is not None]).astype(np.float32)

        sync_stats = qdrant.sync_chunks(cleaned_chunks, embeddings)
        bm25 = PersistentBM25Store(settings.paths.bm25_index_path)
        bm25_count = bm25.build_and_save(cleaned_chunks)

        print("\n=== BOILERPLATE CLEANUP & RE-INGEST SUMMARY ===")
        print(f"Input chunks: {stats['input_chunks']} -> Output chunks: {stats['output_chunks']}")
        print(
            f"Removed: {stats['total_chunks_removed']} chunks "
            f"(boilerplate={stats['dropped_boilerplate_chunks']}, "
            f"duplicates={stats['dropped_duplicate_chunks']}), "
            f"lines_stripped={stats['lines_stripped']}"
        )
        print(
            f"Embedding cache hits: {cached_count} | Re-embedded: {len(to_embed_texts)} | "
            f"Time: {embed_sec:.2f}s"
        )
        print(f"Qdrant: {sync_stats} | BM25: {bm25_count}")

        q = "organizations using AI in 2024"
        q_vec = embedder.embed_query(q)
        v_hits = qdrant.search(q_vec, top_k=5)
        b_hits = bm25.search(q, top_k=5)
        print(f"\n=== NEW TOP 5 FOR: {q!r} ===")
        print("  [VECTOR]")
        for h in v_hits:
            print(
                f"    #{h.rank} ({h.score:.4f}) {h.doc_id} p.{h.page} "
                f"{h.text[:105].replace(chr(10), ' ')!r}"
            )
        print("  [BM25]")
        for h in b_hits:
            print(
                f"    #{h.rank} ({h.score:.2f}) {h.doc_id} p.{h.page} "
                f"{h.text[:105].replace(chr(10), ' ')!r}"
            )
        return stats
    finally:
        qdrant.close()


if __name__ == "__main__":
    run_cleanup_and_reingest()
