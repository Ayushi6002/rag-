"""Pydantic schemas for searchable chunks and chunking diagnostics."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Chunk(BaseModel):
    """Single searchable chunk strictly bounded by the embedding/reranker token budget."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str  # Deterministic UUID5
    doc_id: str
    title: str
    year: int | None = None
    section: str
    page: int
    end_page: int
    chunk_type: Literal["text", "table", "equation"] = "text"
    chunk_index: int
    table_id: str | None = None
    table_part: int | None = None
    table_total_parts: int | None = None
    has_unverified_formula: bool = False
    manual_override_applied: bool = False
    token_count: int  # Measured on prefixed_text with the model tokenizer
    text: str  # Body text without prefix
    prefixed_text: str  # Title/section prefix + text (what gets embedded & reranked)


class ChunkingReport(BaseModel):
    """Summary metrics for the entire chunked corpus."""

    model_config = ConfigDict(extra="forbid")

    total_chunks: int
    total_documents: int
    tokenizer_model: str
    target_min_tokens: int
    target_max_tokens: int
    hard_max_tokens: int
    overlap_ratio: float
    token_min: int
    token_median: float
    token_max: int
    oversized_count: int
    chunks_per_document: dict[str, int] = Field(default_factory=dict)
    ai_index_chunk_count: int = 0
    ai_index_share_pct: float = 0.0
    table_chunks_count: int = 0
    split_table_chunks_count: int = 0
    unverified_formula_chunks_count: int = 0
