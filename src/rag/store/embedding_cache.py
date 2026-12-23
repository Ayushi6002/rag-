"""Hash-based embedding cache so only new or changed chunks are re-embedded."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from rag.logging_utils import get_logger

logger = get_logger("store.embedding_cache")


def text_hash(text: str) -> str:
    """Stable SHA-256 key for a chunk's embedded text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class EmbeddingCache:
    """Maps sha256(prefixed_text) -> normalized float32 embedding vector on disk."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir.resolve()
        self.keys_path = self.cache_dir / "embedding_cache_keys.json"
        self.vecs_path = self.cache_dir / "embedding_cache_vecs.npy"
        self._map: dict[str, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self._map)

    def load(self) -> int:
        if not (self.keys_path.exists() and self.vecs_path.exists()):
            return 0
        keys = json.loads(self.keys_path.read_text(encoding="utf-8"))
        vecs = np.load(self.vecs_path)
        self._map = {str(k): vecs[i].astype(np.float32) for i, k in enumerate(keys)}
        logger.info("Loaded embedding cache: %d vectors", len(self._map))
        return len(self._map)

    def save(self) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        keys = list(self._map.keys())
        if keys:
            vecs = np.vstack([self._map[k] for k in keys]).astype(np.float32)
        else:
            vecs = np.zeros((0, 0), dtype=np.float32)
        self.keys_path.write_text(json.dumps(keys), encoding="utf-8")
        np.save(self.vecs_path, vecs)
        logger.info("Saved embedding cache: %d vectors", len(keys))

    def get(self, text: str) -> np.ndarray | None:
        return self._map.get(text_hash(text))

    def put_many(self, texts: list[str], vectors: np.ndarray) -> None:
        for txt, vec in zip(texts, vectors, strict=True):
            self._map[text_hash(txt)] = vec.astype(np.float32)
