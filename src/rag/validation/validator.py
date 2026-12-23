"""Strict answer validator: schema, cited IDs, numeric grounding, and claim support."""

from __future__ import annotations

import re

from pydantic import BaseModel, ConfigDict, Field

from rag.config import ValidationConfig
from rag.llm.schemas import GeneratedAnswerSchema
from rag.store.qdrant_store import ScoredChunk
from rag.validation.semantic import check_semantic_support

NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])(-?\d+(?:,\d{3})*(?:\.\d+)?%?)")
WORD_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "as", "or",
    "and", "that", "this", "it", "its", "their", "they", "which", "who",
    "than", "also", "not", "can", "may", "will", "has", "have", "had",
}


class ValidationResult(BaseModel):
    """Result of validating a generated answer against retrieved source chunks."""

    model_config = ConfigDict(extra="forbid")

    is_valid: bool
    errors: list[str] = Field(default_factory=list)
    invalid_citations: list[str] = Field(default_factory=list)
    ungrounded_numbers: list[str] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)


def _extract_numbers(text: str) -> list[str]:
    """Extract normalized numeric strings (strip commas and trailing '%')."""
    out: list[str] = []
    for raw in NUMBER_RE.findall(text):
        norm = raw.replace(",", "").rstrip("%")
        if norm:
            out.append(norm)
    return out


def _content_tokens(text: str) -> set[str]:
    return {w for w in WORD_RE.findall(text.lower()) if w not in STOPWORDS and len(w) >= 2}


class ResponseValidator:
    """Validates LLM output strictly against the retrieved ScoredChunk context."""

    def __init__(self, config: ValidationConfig) -> None:
        self.config = config

    def validate(
        self,
        answer: GeneratedAnswerSchema,
        retrieved_chunks: list[ScoredChunk],
        *,
        fallback_answer: str = "I don't know based on the documents.",
    ) -> ValidationResult:
        errors: list[str] = []
        invalid_citations: list[str] = []
        ungrounded_numbers: list[str] = []
        unsupported_claims: list[str] = []

        chunk_map = {c.chunk_id: c for c in retrieved_chunks}

        # Abstention is valid as long as it doesn't fabricate citations or numbers.
        if answer.abstained or answer.answer.strip() == fallback_answer:
            for claim in answer.claims:
                for cid in claim.chunk_ids:
                    if cid not in chunk_map:
                        invalid_citations.append(cid)
                        errors.append(f"Cited chunk_id '{cid}' was not in retrieved context.")
            return ValidationResult(
                is_valid=not errors,
                errors=errors,
                invalid_citations=invalid_citations,
            )

        if not answer.answer.strip():
            errors.append("Answer text is empty.")

        if not answer.claims:
            errors.append(
                "Non-abstaining answer must provide at least one factual claim with chunk_id(s)."
            )

        for idx, claim in enumerate(answer.claims, 1):
            if not claim.chunk_ids:
                unsupported_claims.append(f"claim_{idx}: missing chunk_id")
                errors.append(f"Claim #{idx} has no cited chunk_id.")
                continue

            bad_ids = [cid for cid in claim.chunk_ids if cid not in chunk_map]
            if bad_ids and self.config.enforce_citation_ids:
                invalid_citations.extend(bad_ids)
                errors.append(f"Claim #{idx} cites unknown/unretrieved chunk_id(s): {bad_ids}")
                continue

            cited_text = " \n ".join(
                chunk_map[cid].prefixed_text for cid in claim.chunk_ids if cid in chunk_map
            )
            cited_numbers = set(_extract_numbers(cited_text))

            # Numeric grounding: allow labelled calculations if operands come from cited chunks.
            if self.config.enforce_numeric_grounding:
                claim_nums = _extract_numbers(claim.text)
                if claim.is_calculation:
                    if not (claim.calculation_note and claim.calculation_note.strip()):
                        errors.append(
                            f"Claim #{idx} sets is_calculation=true without a calculation_note."
                        )
                    else:
                        note_nums = _extract_numbers(claim.calculation_note)
                        # At least one operand in the calculation note must exist in cited chunks.
                        if note_nums and not any(n in cited_numbers for n in note_nums):
                            ungrounded_numbers.append(f"claim_{idx}: {claim.calculation_note}")
                            errors.append(
                                f"Calculation claim #{idx} note has no operands from cited chunks."
                            )
                else:
                    missing_nums = [n for n in claim_nums if n not in cited_numbers]
                    if missing_nums:
                        ungrounded_numbers.extend(missing_nums)
                        errors.append(
                            f"Claim #{idx} contains ungrounded number(s) not in cited chunks: "
                            f"{missing_nums}"
                        )

            # Claim support check via content-token overlap with cited source text.
            claim_toks = _content_tokens(claim.text)
            if claim_toks:
                source_toks = _content_tokens(cited_text)
                overlap = len(claim_toks & source_toks) / len(claim_toks)
                if overlap < self.config.min_claim_support_overlap:
                    unsupported_claims.append(f"claim_{idx}: overlap={overlap:.2f}")
                    errors.append(
                        f"Claim #{idx} has low lexical support ({overlap:.2f} < "
                        f"{self.config.min_claim_support_overlap:.2f}) in cited chunks."
                    )

            # Semantic support check: negation/polarity and row/sentence number-entity binding.
            sem_issues = check_semantic_support(
                claim.text,
                cited_text,
                is_calculation=claim.is_calculation,
            )
            if sem_issues:
                for si in sem_issues:
                    unsupported_claims.append(f"claim_{idx}: {si}")
                    errors.append(f"Claim #{idx} failed semantic support check: {si}")

        return ValidationResult(
            is_valid=not errors,
            errors=errors,
            invalid_citations=invalid_citations,
            ungrounded_numbers=ungrounded_numbers,
            unsupported_claims=unsupported_claims,
        )
