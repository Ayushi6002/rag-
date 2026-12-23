"""Cross-encoder reranker enforcing the 512-token combined (query + chunk) budget."""

from __future__ import annotations

from typing import Any

from sentence_transformers import CrossEncoder

from rag.config import ModelsConfig
from rag.logging_utils import get_logger
from rag.store.qdrant_store import ScoredChunk

logger = get_logger("retrieval.reranker")


class CrossEncoderReranker:
    """Reranks fused retrieval candidates with a CrossEncoder on CPU (max 512 pair tokens)."""

    def __init__(self, models_config: ModelsConfig) -> None:
        self.config = models_config
        self.max_tokens = models_config.reranker_max_tokens
        logger.info(
            "Loading reranker model %s on device=%s (max_length=%d)",
            models_config.reranker_model,
            models_config.reranker_device,
            self.max_tokens,
        )
        self._model = CrossEncoder(
            models_config.reranker_model,
            device=models_config.reranker_device,
            max_length=self.max_tokens,
        )

    @property
    def tokenizer(self) -> Any:
        return self._model.tokenizer

    def check_pair_token_count(self, query: str, chunk_text: str) -> int:
        """Count exact tokens for the (query, chunk) pair including special tokens."""
        encoded = self._model.tokenizer(
            query,
            chunk_text,
            add_special_tokens=True,
            truncation=False,
        )
        return len(encoded["input_ids"])

    def rerank(
        self,
        query: str,
        candidates: list[ScoredChunk],
        *,
        top_k: int = 5,
    ) -> list[ScoredChunk]:
        """Rerank candidate chunks for query and return top_k ScoredChunk objects."""
        if not candidates:
            return []

        pairs: list[tuple[str, str]] = []
        oversized = 0
        for ch in candidates:
            pair_toks = self.check_pair_token_count(query, ch.prefixed_text)
            if pair_toks > self.max_tokens:
                oversized += 1
            pairs.append((query, ch.prefixed_text))

        if oversized:
            logger.warning(
                "Reranker saw %d/%d pair(s) exceeding %d tokens; model max_length will truncate.",
                oversized,
                len(candidates),
                self.max_tokens,
            )

        raw_scores = self._model.predict(pairs, show_progress_bar=False)
        scored_pairs = sorted(
            zip(candidates, [float(s) for s in raw_scores], strict=True),
            key=lambda item: item[1],
            reverse=True,
        )[:top_k]

        return [
            ch.model_copy(update={"score": score, "rank": rank_idx, "source": "reranked"})
            for rank_idx, (ch, score) in enumerate(scored_pairs, 1)
        ]
