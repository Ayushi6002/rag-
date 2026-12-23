"""Persistent BM25 index built from the exact same Chunk list as Qdrant."""

from __future__ import annotations

import pickle
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

from rag.chunking.schemas import Chunk
from rag.logging_utils import get_logger
from rag.store.qdrant_store import ScoredChunk

logger = get_logger("store.bm25")

# Preserves numbers with decimals (e.g. "0.77", "2.2") and alphanumeric terms.
BM25_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


def tokenize_for_bm25(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer keeping decimal values intact."""
    return BM25_TOKEN_RE.findall(text.lower())


class PersistentBM25Store:
    """Disk-persisted BM25Okapi index aligned 1:1 with Qdrant chunk_ids."""

    def __init__(self, index_path: Path) -> None:
        self.index_path = index_path.resolve()
        self._bm25: BM25Okapi | None = None
        self._chunks: list[Chunk] = []

    def build_and_save(self, chunks: list[Chunk]) -> int:
        """Rebuild the BM25 index cleanly from chunks (replaces any stale entries)."""
        self._chunks = list(chunks)
        corpus_tokens = [tokenize_for_bm25(ch.prefixed_text) for ch in self._chunks]
        self._bm25 = BM25Okapi(corpus_tokens) if corpus_tokens else None

        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"bm25": self._bm25, "chunks": [c.model_dump() for c in self._chunks]}
        tmp_path = self.index_path.with_suffix(".pkl.tmp")
        with tmp_path.open("wb") as f:
            pickle.dump(payload, f)
        tmp_path.replace(self.index_path)

        logger.info("Saved BM25 index to %s (%d chunks)", self.index_path, len(self._chunks))
        return len(self._chunks)

    def load(self) -> int:
        """Load the persisted BM25 index from disk."""
        if not self.index_path.exists():
            raise FileNotFoundError(f"BM25 index not found: {self.index_path}")
        with self.index_path.open("rb") as f:
            payload = pickle.load(f)
        self._bm25 = payload["bm25"]
        self._chunks = [Chunk.model_validate(d) for d in payload["chunks"]]
        return len(self._chunks)

    def count(self) -> int:
        return len(self._chunks)

    def chunk_ids(self) -> set[str]:
        return {c.chunk_id for c in self._chunks}

    def search(self, query: str, top_k: int = 30) -> list[ScoredChunk]:
        """Score query against BM25 index and return top_k ranked ScoredChunk results."""
        if self._bm25 is None or not self._chunks:
            return []
        tokens = tokenize_for_bm25(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda idx: float(scores[idx]),
            reverse=True,
        )[:top_k]

        results: list[ScoredChunk] = []
        for rank_idx, idx in enumerate(ranked_indices, 1):
            ch = self._chunks[idx]
            results.append(
                ScoredChunk(
                    chunk_id=ch.chunk_id,
                    doc_id=ch.doc_id,
                    title=ch.title,
                    year=ch.year,
                    section=ch.section,
                    page=ch.page,
                    end_page=ch.end_page,
                    chunk_type=ch.chunk_type,
                    token_count=ch.token_count,
                    text=ch.text,
                    prefixed_text=ch.prefixed_text,
                    score=float(scores[idx]),
                    rank=rank_idx,
                    source="bm25",
                )
            )
        return results
