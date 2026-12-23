"""Sentence-transformers embedder applying BGE query instruction to queries only."""

from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

from rag.config import ModelsConfig
from rag.logging_utils import get_logger

logger = get_logger("store.embedder")


class BGEEmbedder:
    """Thin wrapper over SentenceTransformer enforcing BGE query-vs-passage rules."""

    def __init__(self, models_config: ModelsConfig) -> None:
        self.config = models_config
        logger.info(
            "Loading embedding model %s on device=%s",
            models_config.embedding_model,
            models_config.embedding_device,
        )
        self._model = SentenceTransformer(
            models_config.embedding_model,
            device=models_config.embedding_device,
        )

    @property
    def embedding_dim(self) -> int:
        dim = self._model.get_sentence_embedding_dimension()
        if dim is None:
            raise RuntimeError("Embedding model did not report an embedding dimension.")
        return int(dim)

    def embed_passages(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """Embed document passages WITHOUT query instruction, L2-normalized.

        Sorts by text length before batching to minimize padding waste on CPU,
        then restores original passage order.
        """
        if not texts:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)

        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        sorted_texts = [texts[i] for i in order]
        n = len(sorted_texts)
        out = np.zeros((n, self.embedding_dim), dtype=np.float32)

        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch_vecs = self._model.encode(
                sorted_texts[start:end],
                batch_size=end - start,
                show_progress_bar=False,
                normalize_embeddings=self.config.normalize_embeddings,
                convert_to_numpy=True,
            )
            arr = np.asarray(batch_vecs, dtype=np.float32)
            for offset, orig_idx in enumerate(order[start:end]):
                out[orig_idx] = arr[offset]
            if end == n or (start // batch_size + 1) % 8 == 0:
                print(f"[embed_passages] {end}/{n} ({end / n * 100:.0f}%)", flush=True)

        return out

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a user query WITH BGE query instruction, L2-normalized."""
        formatted = self.config.format_query_for_embedding(query)
        vec = self._model.encode(
            [formatted],
            batch_size=1,
            show_progress_bar=False,
            normalize_embeddings=self.config.normalize_embeddings,
            convert_to_numpy=True,
        )
        return np.asarray(vec[0], dtype=np.float32)
