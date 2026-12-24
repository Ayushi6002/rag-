"""Pydantic request and response schemas for the FastAPI RAG service."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from rag.llm.schemas import MappedCitation
from rag.retrieval.retriever import RetrievalMode

QueryStatus = Literal["answered", "abstained", "validation_rejected", "provider_error"]


class QueryRequest(BaseModel):
    """Input payload for POST /query."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(
        ...,
        min_length=3,
        max_length=1000,
        description="User question (3 to 1000 characters).",
    )
    mode: RetrievalMode = Field(
        default="hybrid_rerank",
        description="Retrieval mode: bm25, vector, hybrid, or hybrid_rerank.",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=10,
        description="Number of final context chunks to send to the generator.",
    )

    @field_validator("question")
    @classmethod
    def strip_and_reject_blank(cls, value: str) -> str:
        stripped = value.strip()
        if len(stripped) < 3:
            raise ValueError("question must contain at least 3 non-whitespace characters.")
        return stripped


class QueryResponse(BaseModel):
    """Structured output for POST /query with explicit outcome status."""

    model_config = ConfigDict(extra="forbid")

    status: QueryStatus
    answer: str
    citations: list[MappedCitation] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    mode: RetrievalMode
    missing_info: list[str] = Field(default_factory=list)
    error_code: str | None = None


class IngestRequest(BaseModel):
    """Optional configuration payload for POST /ingest."""

    model_config = ConfigDict(extra="forbid")

    force_reembed: bool = Field(
        default=False,
        description="If true, bypass hash cache and recompute embeddings for all chunks.",
    )


class IngestResponse(BaseModel):
    """Summary returned by POST /ingest."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["completed"]
    chunks_total: int
    qdrant_upserted: int
    qdrant_deleted_stale: int
    bm25_total: int
    cache_hits: int
    reembedded: int
    latency_ms: float


class HealthResponse(BaseModel):
    """Readiness and index health returned by GET /health."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "degraded"]
    models_loaded: bool
    qdrant_points: int
    bm25_chunks: int
    llm_provider: str
    llm_model: str
    ingest_in_progress: bool
