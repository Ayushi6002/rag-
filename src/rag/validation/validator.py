"""Strict answer validator: schema, cited IDs, numeric grounding, and claim support."""

from __future__ import annotations

import ast
import operator
import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from rag.config import ValidationConfig
from rag.llm.schemas import GeneratedAnswerSchema
from rag.store.qdrant_store import ScoredChunk
from rag.validation.semantic import check_semantic_support

NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])(?<![A-Za-z]-)(-?\d+(?:,\d{3})*(?:\.\d+)?%?)")
WORD_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "as", "or",
    "and", "that", "this", "it", "its", "their", "they", "which", "who",
    "than", "also", "not", "can", "may", "will", "has", "have", "had",
}


_BIN_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _safe_eval_expr(expr: str) -> float:
    """Safely evaluate a basic arithmetic expression using AST (no eval)."""
    cleaned = expr.replace(",", "").replace("%", "").strip()
    tree = ast.parse(cleaned, mode="eval")

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            return float(_BIN_OPS[type(node.op)](_eval(node.left), _eval(node.right)))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return float(_UNARY_OPS[type(node.op)](_eval(node.operand)))
        raise ValueError(f"Unsupported expression node: {type(node).__name__}")

    return _eval(tree)


def _to_float(num_str: str) -> float:
    return float(num_str.replace(",", "").rstrip("%"))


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
        query: str | None = None,
    ) -> ValidationResult:
        errors: list[str] = []
        invalid_citations: list[str] = []
        ungrounded_numbers: list[str] = []
        unsupported_claims: list[str] = []
        allowed_answer_numbers: set[str] = set()
        if query:
            allowed_answer_numbers.update(re.findall(r"\b(?:19|20)\d{2}\b", query))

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
            if not WORD_RE.search(claim.text.lower()):
                unsupported_claims.append(f"claim_{idx}: empty or punctuation-only")
                errors.append(f"Claim #{idx} has no substantive text.")
                continue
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
            allowed_answer_numbers.update(cited_numbers)

            # Numeric grounding: allow labelled calculations if operands come from cited chunks.
            if self.config.enforce_numeric_grounding:
                claim_nums = _extract_numbers(claim.text)
                if claim.is_calculation:
                    if not (claim.calculation_note and claim.calculation_note.strip()):
                        errors.append(
                            f"Claim #{idx} sets is_calculation=true without a calculation_note."
                        )
                    else:
                        note = claim.calculation_note.strip()
                        parts = note.split("=")
                        lhs = parts[0].strip()
                        rhs = parts[-1].strip() if len(parts) >= 2 else ""
                        lhs_nums = _extract_numbers(lhs)
                        # Allow 100 for percentage scaling (* 100 / / 100) and row-count divisors.
                        allowed_calc_constants: set[str] = set()
                        if re.search(r"[*/]\s*100\b", lhs):
                            allowed_calc_constants.add("100")
                        avg_match = re.search(r"\(([^()]+)\)\s*/\s*(\d+)\s*$", lhs)
                        if avg_match:
                            term_count = len(avg_match.group(1).split("+"))
                            if term_count >= 2 and avg_match.group(2) == str(term_count):
                                allowed_calc_constants.add(avg_match.group(2))
                        missing_ops = [
                            n
                            for n in lhs_nums
                            if n not in cited_numbers and n not in allowed_calc_constants
                        ]
                        if not lhs_nums or missing_ops:
                            ungrounded_numbers.extend(missing_ops or [f"claim_{idx}: {note}"])
                            errors.append(
                                f"Calculation claim #{idx} has ungrounded operand(s): "
                                f"{missing_ops or note}"
                            )
                        else:
                            try:
                                expected = _safe_eval_expr(lhs)
                            except (SyntaxError, ValueError, ZeroDivisionError) as exc:
                                errors.append(
                                    f"Calculation claim #{idx} invalid arithmetic '{lhs}': {exc}"
                                )
                            else:
                                tol = max(1e-4, abs(expected) * 0.01)
                                rhs_nums = _extract_numbers(rhs) if rhs else []
                                if rhs_nums and abs(expected - _to_float(rhs_nums[0])) > tol:
                                    ungrounded_numbers.append(rhs_nums[0])
                                    errors.append(
                                        f"Calculation claim #{idx} arithmetic mismatch: "
                                        f"{lhs} = {expected:.4g}, got {rhs_nums[0]}."
                                    )
                                elif claim_nums and not any(
                                    abs(expected - _to_float(cn)) <= tol for cn in claim_nums
                                ):
                                    ungrounded_numbers.extend(claim_nums)
                                    errors.append(
                                        f"Calculation claim #{idx} result {claim_nums} does not "
                                        f"match {lhs} = {expected:.4g}."
                                    )
                                else:
                                    calc_allowed = (
                                        cited_numbers | allowed_answer_numbers | set(lhs_nums)
                                    )
                                    extra_nums = [
                                        cn
                                        for cn in claim_nums
                                        if cn not in calc_allowed
                                        and abs(expected - _to_float(cn)) > tol
                                    ]
                                    if extra_nums:
                                        ungrounded_numbers.extend(extra_nums)
                                        errors.append(
                                            f"Calculation claim #{idx} contains ungrounded "
                                            f"number(s): {extra_nums}"
                                        )
                                    else:
                                        allowed_answer_numbers.update(claim_nums)
                                        if rhs_nums:
                                            allowed_answer_numbers.add(rhs_nums[0])
                else:
                    claim_allowed = cited_numbers | allowed_answer_numbers
                    missing_nums = [n for n in claim_nums if n not in claim_allowed]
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

        if self.config.enforce_numeric_grounding and not answer.abstained:
            ans_nums = _extract_numbers(answer.answer)
            missing_ans_nums = [n for n in ans_nums if n not in allowed_answer_numbers]
            if missing_ans_nums:
                ungrounded_numbers.extend(missing_ans_nums)
                errors.append(
                    f"Final answer contains ungrounded number(s) not in cited chunks: "
                    f"{missing_ans_nums}"
                )

        return ValidationResult(
            is_valid=not errors,
            errors=errors,
            invalid_citations=invalid_citations,
            ungrounded_numbers=ungrounded_numbers,
            unsupported_claims=unsupported_claims,
        )
