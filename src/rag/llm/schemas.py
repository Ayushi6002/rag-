"""Structured output schemas for LLM generation and citation mapping."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class Claim(BaseModel):
    """Single factual claim tied strictly to retrieved chunk_id(s)."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(description="A single concise factual claim supported by the cited chunks.")
    chunk_ids: list[str] = Field(
        default_factory=list,
        description="Exact chunk_id(s) from the provided context that support this claim.",
    )
    is_calculation: bool = Field(
        default=False,
        description="True only if this claim computes a derived value from cited source numbers.",
    )
    calculation_note: str | None = Field(
        default=None,
        description=(
            "Explicit formula showing inputs taken from cited chunks if is_calculation=true."
        ),
    )


class GeneratedAnswerSchema(BaseModel):
    """Strict structured JSON schema returned by every LLMProvider."""

    model_config = ConfigDict(extra="forbid")

    answer: str = Field(
        description=(
            "Direct answer grounded strictly in the provided chunks. "
            "Use 'I don't know based on the documents.' when unsupported. "
            "For multi-part questions, answer supported parts and state what is missing."
        )
    )
    claims: list[Claim] = Field(
        default_factory=list,
        description="Every factual claim in the answer with its supporting chunk_id(s).",
    )
    abstained: bool = Field(
        default=False,
        description="True if the provided chunks do not support answering the question.",
    )
    missing_info: list[str] = Field(
        default_factory=list,
        description="List of specific missing inputs or unanswered sub-questions, if any.",
    )
    confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Estimated grounding confidence in [0.0, 1.0].",
    )


class MappedCitation(BaseModel):
    """Citation resolved in Python code from a verified retrieved chunk_id."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    doc_id: str
    title: str
    page: int
    end_page: int
    section: str
    snippet: str = ""


class LLMResponse(BaseModel):
    """Envelope returned by any LLMProvider with latency and token usage metadata."""

    model_config = ConfigDict(extra="forbid")

    structured: GeneratedAnswerSchema
    provider: str
    model: str
    is_mock: bool = False
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
