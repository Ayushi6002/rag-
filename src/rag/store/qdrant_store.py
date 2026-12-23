"""Local persistent Qdrant vector store with idempotent upsert and stale-chunk pruning."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointIdsList, PointStruct, VectorParams

from rag.chunking.schemas import Chunk
from rag.logging_utils import get_logger

logger = get_logger("store.qdrant")

DISTANCE_MAP: dict[str, Distance] = {
    "Cosine": Distance.COSINE,
    "Dot": Distance.DOT,
    "Euclid": Distance.EUCLID,
}


class ScoredChunk(BaseModel):
    """Retrieved chunk paired with its retriever score and rank."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    doc_id: str
    title: str
    year: int | None = None
    section: str
    page: int
    end_page: int
    chunk_type: str
    token_count: int
    text: str
    prefixed_text: str
    score: float
    rank: int
    source: str  # "vector" | "bm25" | "hybrid" | "reranked"


class LocalQdrantStore:
    """Manages a local persistent Qdrant collection synced from Chunk objects."""

    def __init__(
        self,
        storage_dir: Path,
        collection_name: str,
        distance_metric: str = "Cosine",
    ) -> None:
        self.storage_dir = storage_dir.resolve()
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.distance = DISTANCE_MAP.get(distance_metric, Distance.COSINE)
        self.client = QdrantClient(path=str(self.storage_dir))

    def close(self) -> None:
        self.client.close()

    def ensure_collection(self, vector_dim: int) -> None:
        existing = {c.name for c in self.client.get_collections().collections}
        if self.collection_name not in existing:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=vector_dim, distance=self.distance),
            )
            logger.info(
                "Created Qdrant collection '%s' (dim=%d, distance=%s)",
                self.collection_name,
                vector_dim,
                self.distance.value,
            )

    def _list_existing_ids(self) -> set[str]:
        ids: set[str] = set()
        offset: Any = None
        while True:
            points, next_offset = self.client.scroll(
                collection_name=self.collection_name,
                limit=256,
                offset=offset,
                with_payload=False,
                with_vectors=False,
            )
            for p in points:
                ids.add(str(p.id))
            if next_offset is None:
                break
            offset = next_offset
        return ids

    def count(self) -> int:
        existing = {c.name for c in self.client.get_collections().collections}
        if self.collection_name not in existing:
            return 0
        res = self.client.count(collection_name=self.collection_name, exact=True)
        return int(res.count)

    def sync_chunks(
        self,
        chunks: list[Chunk],
        embeddings: np.ndarray,
        batch_size: int = 128,
    ) -> dict[str, int]:
        """Idempotently upsert all chunks and remove any stale point IDs from earlier runs."""
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Chunk count ({len(chunks)}) does not match embeddings count ({len(embeddings)})."
            )
        if not chunks:
            return {"upserted": 0, "deleted_stale": 0, "total": self.count()}

        vector_dim = int(embeddings.shape[1])
        self.ensure_collection(vector_dim)

        current_ids = {c.chunk_id for c in chunks}
        existing_ids = self._list_existing_ids()
        stale_ids = sorted(existing_ids - current_ids)

        # Remove stale chunks first so final store mirrors the current chunk set exactly.
        if stale_ids:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=PointIdsList(points=list(stale_ids)),
                wait=True,
            )
            logger.info("Deleted %d stale Qdrant point(s)", len(stale_ids))

        # Upsert in batches using deterministic UUID5 chunk_id.
        for start in range(0, len(chunks), batch_size):
            end = min(start + batch_size, len(chunks))
            points = [
                PointStruct(
                    id=chunks[i].chunk_id,
                    vector=embeddings[i].tolist(),
                    payload=chunks[i].model_dump(),
                )
                for i in range(start, end)
            ]
            self.client.upsert(
                collection_name=self.collection_name,
                points=points,
                wait=True,
            )

        total = self.count()
        logger.info(
            "Qdrant sync complete: upserted=%d deleted_stale=%d total=%d",
            len(chunks),
            len(stale_ids),
            total,
        )
        return {"upserted": len(chunks), "deleted_stale": len(stale_ids), "total": total}

    def search(self, query_vector: np.ndarray, top_k: int = 30) -> list[ScoredChunk]:
        """Run cosine vector search returning ranked ScoredChunk results."""
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector.tolist(),
            limit=top_k,
            with_payload=True,
        )
        results: list[ScoredChunk] = []
        for rank_idx, pt in enumerate(response.points, 1):
            payload = pt.payload or {}
            results.append(
                ScoredChunk(
                    chunk_id=str(payload.get("chunk_id", pt.id)),
                    doc_id=str(payload.get("doc_id", "")),
                    title=str(payload.get("title", "")),
                    year=payload.get("year"),
                    section=str(payload.get("section", "")),
                    page=int(payload.get("page", 0)),
                    end_page=int(payload.get("end_page", 0)),
                    chunk_type=str(payload.get("chunk_type", "text")),
                    token_count=int(payload.get("token_count", 0)),
                    text=str(payload.get("text", "")),
                    prefixed_text=str(payload.get("prefixed_text", "")),
                    score=float(pt.score),
                    rank=rank_idx,
                    source="vector",
                )
            )
        return results
