"""Citation-mapped RAG generator with validation, single retry, and safe fallback."""

from __future__ import annotations

import time

from pydantic import BaseModel, ConfigDict, Field

from rag.config import GenerationConfig, ValidationConfig
from rag.generation.prompts import build_system_prompt, build_user_prompt
from rag.llm.provider import LLMProvider
from rag.llm.schemas import Claim, MappedCitation
from rag.logging_utils import get_logger
from rag.store.qdrant_store import ScoredChunk
from rag.validation.validator import ResponseValidator, ValidationResult

logger = get_logger("generation.generator")


class GenerationResult(BaseModel):
    """Final validated RAG answer with code-mapped citations, usage, and audit trace."""

    model_config = ConfigDict(extra="forbid")

    answer: str
    citations: list[MappedCitation] = Field(default_factory=list)
    claims: list[Claim] = Field(default_factory=list)
    abstained: bool = False
    missing_info: list[str] = Field(default_factory=list)
    confidence: float = 0.0
    used_fallback: bool = False
    validation_rejected: bool = False
    raw_rejected_answer: str | None = None
    provider_error: str | None = None
    attempts: int = 1
    validation: ValidationResult
    provider: str
    model: str
    is_mock: bool
    llm_latency_ms: float = 0.0
    total_latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


def map_citations_from_chunks(
    claims: list[Claim],
    retrieved_chunks: list[ScoredChunk],
) -> list[MappedCitation]:
    """Map cited chunk_ids to verified (doc_id, title, page, section) metadata in Python code."""
    chunk_map = {c.chunk_id: c for c in retrieved_chunks}
    seen: set[str] = set()
    mapped: list[MappedCitation] = []
    for claim in claims:
        for cid in claim.chunk_ids:
            if cid in chunk_map and cid not in seen:
                seen.add(cid)
                ch = chunk_map[cid]
                mapped.append(
                    MappedCitation(
                        chunk_id=ch.chunk_id,
                        doc_id=ch.doc_id,
                        title=ch.title,
                        page=ch.page,
                        end_page=ch.end_page,
                        section=ch.section,
                        snippet=ch.text,
                    )
                )
    return mapped


class RAGGenerator:
    """Orchestrates prompt building, LLM call, validation, 1 retry, and safe fallback."""

    def __init__(
        self,
        *,
        provider: LLMProvider,
        generation_config: GenerationConfig,
        validation_config: ValidationConfig,
    ) -> None:
        self.provider = provider
        self.gen_config = generation_config
        self.validator = ResponseValidator(validation_config)

    def generate_answer(
        self,
        query: str,
        retrieved_chunks: list[ScoredChunk],
    ) -> GenerationResult:
        t_start = time.perf_counter()
        system_prompt = build_system_prompt(self.gen_config.fallback_answer)
        max_attempts = 1 + self.gen_config.max_retries
        call_counter = (
            self.provider.create_call_counter(query)
            if hasattr(self.provider, "create_call_counter")
            else None
        )

        total_llm_ms = 0.0
        total_prompt_toks = 0
        total_comp_toks = 0
        total_toks = 0
        retry_feedback: list[str] | None = None
        last_raw_answer: str | None = None
        last_structured = None
        last_validation = ValidationResult(is_valid=False, errors=["No generation attempt run."])

        for attempt in range(1, max_attempts + 1):
            if call_counter is not None:
                call_counter.validation_attempt = attempt
            user_prompt = build_user_prompt(query, retrieved_chunks, retry_feedback=retry_feedback)
            try:
                if call_counter is not None:
                    llm_resp = self.provider.generate(
                        system_prompt, user_prompt, call_counter=call_counter
                    )
                else:
                    llm_resp = self.provider.generate(system_prompt, user_prompt)
            except Exception as exc:  # noqa: BLE001
                err_detail = str(exc).strip() or type(exc).__name__
                logger.error(
                    "LLM provider error on attempt %d (%s): %s",
                    attempt,
                    type(exc).__name__,
                    err_detail[:400],
                )
                last_validation = ValidationResult(
                    is_valid=False,
                    errors=[f"LLM provider error ({type(exc).__name__}): {err_detail[:300]}"],
                )
                # Report provider errors SEPARATELY from real abstention ("I don't know").
                if call_counter is not None and hasattr(self.provider, "end_question"):
                    self.provider.end_question(call_counter)
                return GenerationResult(
                    answer=f"Provider error: {err_detail[:300]}",
                    citations=[],
                    claims=[],
                    abstained=False,
                    missing_info=[],
                    confidence=0.0,
                    used_fallback=False,
                    provider_error=f"{type(exc).__name__}: {err_detail[:300]}",
                    attempts=attempt,
                    validation=last_validation,
                    provider=self.provider.provider_name,
                    model=self.provider.model_name,
                    is_mock=self.provider.is_mock,
                    llm_latency_ms=round(total_llm_ms, 2),
                    total_latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
                    prompt_tokens=total_prompt_toks,
                    completion_tokens=total_comp_toks,
                    total_tokens=total_toks,
                )

            total_llm_ms += llm_resp.latency_ms
            total_prompt_toks += llm_resp.prompt_tokens
            total_comp_toks += llm_resp.completion_tokens
            total_toks += llm_resp.total_tokens
            last_raw_answer = llm_resp.structured.answer
            last_structured = llm_resp.structured

            validation = self.validator.validate(
                llm_resp.structured,
                retrieved_chunks,
                fallback_answer=self.gen_config.fallback_answer,
                query=query,
            )
            last_validation = validation

            logger.info(
                "generation_timing attempt=%d llm_ms=%.1f total_ms=%.1f valid=%s",
                attempt,
                total_llm_ms,
                (time.perf_counter() - t_start) * 1000.0,
                validation.is_valid,
            )

            if validation.is_valid:
                if call_counter is not None and hasattr(self.provider, "end_question"):
                    self.provider.end_question(call_counter)
                is_abstained = (
                    llm_resp.structured.abstained
                    or llm_resp.structured.answer.strip() == self.gen_config.fallback_answer
                )
                if is_abstained:
                    return GenerationResult(
                        answer=self.gen_config.fallback_answer,
                        citations=[],
                        claims=[],
                        abstained=True,
                        missing_info=llm_resp.structured.missing_info,
                        confidence=llm_resp.structured.confidence,
                        validation=validation,
                        used_fallback=False,
                        attempts=attempt,
                        provider=llm_resp.provider,
                        model=llm_resp.model,
                        is_mock=llm_resp.is_mock,
                        llm_latency_ms=round(total_llm_ms, 2),
                        total_latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
                        prompt_tokens=total_prompt_toks,
                        completion_tokens=total_comp_toks,
                        total_tokens=total_toks,
                    )
                mapped = map_citations_from_chunks(llm_resp.structured.claims, retrieved_chunks)
                safe_answer = " ".join(
                    c.text.strip() for c in llm_resp.structured.claims if c.text.strip()
                )
                return GenerationResult(
                    answer=safe_answer,
                    citations=mapped,
                    claims=llm_resp.structured.claims,
                    abstained=False,
                    missing_info=llm_resp.structured.missing_info,
                    confidence=llm_resp.structured.confidence,
                    used_fallback=False,
                    attempts=attempt,
                    validation=validation,
                    provider=llm_resp.provider,
                    model=llm_resp.model,
                    is_mock=llm_resp.is_mock,
                    llm_latency_ms=round(total_llm_ms, 2),
                    total_latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
                    prompt_tokens=total_prompt_toks,
                    completion_tokens=total_comp_toks,
                    total_tokens=total_toks,
                )

            logger.warning(
                "Validation failed on attempt %d/%d: %s",
                attempt,
                max_attempts,
                validation.errors,
            )
            logger.warning("Claims: %s", [c.text for c in llm_resp.structured.claims])
            retry_feedback = validation.errors

            if call_counter is not None and call_counter.reached_cap:
                logger.warning(
                    "Stopping retries: call cap %d/%d reached",
                    call_counter.calls,
                    call_counter.cap,
                )
                break

        # Retries exhausted.
        if call_counter is not None and hasattr(self.provider, "end_question"):
            self.provider.end_question(call_counter)

        # Keep only the claims that pass validation on their own.
        good: list[Claim] = []
        if last_structured is not None:
            for claim in last_structured.claims:
                single = last_structured.model_copy(
                    update={"answer": claim.text, "claims": [claim], "abstained": False}
                )
                if self.validator.validate(
                    single,
                    retrieved_chunks,
                    fallback_answer=self.gen_config.fallback_answer,
                    query=query,
                ).is_valid:
                    good.append(claim)

        if good:
            return GenerationResult(
                answer=" ".join(c.text for c in good),
                citations=map_citations_from_chunks(good, retrieved_chunks),
                claims=good,
                missing_info=[
                    "Some parts of the question could not be verified and were left out."
                ],
                attempts=max_attempts,
                validation=ValidationResult(is_valid=True),
                provider=self.provider.provider_name,
                model=self.provider.model_name,
                is_mock=self.provider.is_mock,
                llm_latency_ms=round(total_llm_ms, 2),
                total_latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
                prompt_tokens=total_prompt_toks,
                completion_tokens=total_comp_toks,
                total_tokens=total_toks,
            )

        # Nothing verifiable -> validation_rejected (distinct from a real abstention).
        return GenerationResult(
            answer=self.gen_config.fallback_answer,
            citations=[],
            claims=[],
            abstained=False,
            missing_info=["Response failed validation after retry."],
            confidence=0.0,
            used_fallback=True,
            validation_rejected=True,
            raw_rejected_answer=last_raw_answer,
            attempts=max_attempts,
            validation=last_validation,
            provider=self.provider.provider_name,
            model=self.provider.model_name,
            is_mock=self.provider.is_mock,
            llm_latency_ms=round(total_llm_ms, 2),
            total_latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
            prompt_tokens=total_prompt_toks,
            completion_tokens=total_comp_toks,
            total_tokens=total_toks,
        )