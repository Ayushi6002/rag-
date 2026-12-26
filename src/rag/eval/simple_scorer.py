"""Simple diagnostic scorer derived only from each question's expected_answer text.

The 48-question Phase 9 set has been inspected, so any score computed here on that
set is **diagnostic, not blind**. This module reads saved eval rows plus the frozen
question file and gives each answer one of three verdicts:

- ``correct``: the answer contains every required number (or, when no number is
  required, shares enough wording with the expected answer).
- ``incorrect``: a required number is expected and none of the required numbers is
  in the answer; or abstention did not match; or validation rejected the answer.
- ``review``: anything uncertain (some but not all required numbers, numbers without
  enough wording to confirm what they refer to, non-numeric answers with only
  partial wording overlap, an expected answer that states a judgement call such as
  "Ambiguous:" or "either abstain or", or a row that cannot be scored at all).

Which numbers are required (a general rule, no question ids or per-question rules):
1. Page, table, figure, section and equation references are removed first
   ("p.18", "pp.20-21", "Table 9", "Figure 4.4.1").
2. Text inside balanced parentheses is supporting detail and is NOT required
   (for example "0.06 (with 0% exposure and 10% adoption)" requires only 0.06).
3. Numbers that already appear in the question are lookup keys, not answers, and
   are NOT required (for example the years in "in 2023 and 2024" when the question
   already states them). They remain allowed if the answer restates them.
4. Hyphenated identifiers (GPT-3, CIFAR-10) and letters glued to digits (o1) are not
   numbers; scale suffixes such as "13.8B" keep the numeric part (13.8); ranges such
   as "21-40%" yield 21 and 40.
5. Every remaining number in the expected answer is required, compared by numeric
   value (so "24.0" matches "24" and "276,300" matches "276300"). A missing required
   number is never given partial credit; it produces "review" when another required
   number was found and "incorrect" when none was.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from rag.config import PROJECT_ROOT
from rag.eval.run_phase9_retrieval import verify_frozen_sha256

SIMPLE_SCORER_VERSION = "simple-1"
DIAGNOSTIC_LABEL = "diagnostic, not blind"

# Wording support needed when required numbers are present but words must confirm units.
_WORD_SUPPORT = 0.25
# Wording overlap that makes a non-numeric expected answer correct.
_WORD_CORRECT = 0.60

_UNICODE_MINUS_RE = re.compile("[\u2212\u2013\u2014]")
_NUMBER_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")
_PAGE_REF_RE = re.compile(r"\bpp?\.\s*\d+(?:\s*[-\u2013]\s*\d+)?", re.IGNORECASE)
_OBJECT_REF_RE = re.compile(
    r"\b(?:tables?|figures?|figs?\.?|sections?|secs?\.?|chapters?|equations?|eqs?\.?)\s*"
    r"\d+(?:\.\d+)*",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"[a-z][a-z0-9\-]*")
_ABSTAIN_RE = re.compile(r"^\s*i\s+don'?t\s+know\b", re.IGNORECASE)
_JUDGEMENT_RE = re.compile(
    r"^\s*ambiguous\b|\b(?:accept either|either abstain or|clarify or|should clarify|"
    r"should disambiguate)\b",
    re.IGNORECASE,
)
_SCALE_SUFFIXES = frozenset("bBmMkTt")
_STOPWORDS = frozenset(
    {
        "about", "according", "after", "also", "among", "and", "are", "based", "been",
        "before", "being", "between", "but", "can", "could", "does", "doing", "done",
        "each", "first", "for", "from", "had", "has", "have", "her", "here", "his", "how",
        "into", "its", "may", "might", "more", "most", "must", "new", "not", "one", "only",
        "other", "our", "over", "per", "report", "reported", "reports", "second", "show",
        "shows", "some", "such", "than", "that", "the", "their", "them", "then", "there",
        "these", "they", "third", "this", "those", "three", "two", "used", "using", "was",
        "were", "what", "when", "where", "which", "while", "who", "why", "will", "with",
        "would", "your",
    }
)


def _strip_parentheses(text: str) -> str:
    """Remove balanced parenthesised text (supporting detail in expected answers)."""
    out: list[str] = []
    depth = 0
    for ch in text:
        if ch == "(":
            depth += 1
        elif ch == ")":
            if depth > 0:
                depth -= 1
        elif depth == 0:
            out.append(ch)
    return "".join(out)


def _strip_refs(text: str) -> str:
    """Remove page/table/figure/section/equation references from text."""
    text = _PAGE_REF_RE.sub(" ", text)
    return _OBJECT_REF_RE.sub(" ", text)


def _extract_numbers(text: str) -> list[float]:
    """Return numeric values in text, skipping identifiers and reference labels."""
    text = _UNICODE_MINUS_RE.sub("-", text)
    out: list[float] = []
    for match in _NUMBER_RE.finditer(text):
        start, end = match.span()
        token = match.group(0)
        before = text[start - 1] if start > 0 else ""
        after = text[end] if end < len(text) else ""
        value = float(token.replace(",", ""))
        if token.startswith("-"):
            if before.isalpha():
                continue  # hyphenated identifier, e.g. GPT-3 or CIFAR-10
            if before.isdigit():
                value = abs(value)  # range separator, e.g. 21-40%
        elif before.isalnum() or before == "_":
            continue  # letters glued to digits, e.g. o1 or 1st
        if after.isalpha():
            scale_ok = after in _SCALE_SUFFIXES and (
                end + 1 == len(text) or not text[end + 1].isalnum()
            )
            if not scale_ok:
                continue  # letters glued to digits, e.g. GPT-4o or 1st
        out.append(value)
    return out


def _dedupe(values: list[float]) -> list[float]:
    seen: set[float] = set()
    out: list[float] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            out.append(value)
    return out


def _fmt_num(value: float) -> str:
    if value == int(value) and abs(value) < 1e15:
        return str(int(value))
    return f"{value:g}"


def _content_words(text: str) -> set[str]:
    """Lower-case content words (length >= 4, non-stopword) from ref-free text."""
    words: set[str] = set()
    for raw in _WORD_RE.findall(_strip_refs(text).lower()):
        word = raw.strip("-")
        if len(word) >= 4 and word not in _STOPWORDS:
            words.add(word)
    return words


def score_answer(
    expected: str,
    answer: str,
    *,
    query: str = "",
    should_abstain: bool = False,
    abstained: bool = False,
    validation_rejected: bool = False,
    provider_error: str | None = None,
) -> dict[str, Any]:
    """Score one answer against its expected_answer; returns verdict and evidence."""
    result: dict[str, Any] = {
        "verdict": "review",
        "reason": "",
        "required_numbers": [],
        "matched_numbers": [],
        "missing_numbers": [],
        "optional_numbers": [],
        "word_coverage": None,
    }
    if provider_error:
        result["reason"] = "provider error; excluded from scoring"
        return result

    expected = expected or ""
    answer = answer or ""

    if _JUDGEMENT_RE.search(expected):
        result["reason"] = "expected answer states a judgement call (ambiguous / either-or)"
        return result

    did_abstain = bool(abstained) or bool(_ABSTAIN_RE.match(answer))

    if should_abstain or _ABSTAIN_RE.match(expected):
        result["verdict"] = "correct" if did_abstain else "incorrect"
        result["reason"] = (
            "expected abstention; answer abstained"
            if did_abstain
            else "expected abstention; answer did not abstain"
        )
        return result

    if did_abstain:
        result["verdict"] = "incorrect"
        result["reason"] = "answer abstained but expected_answer is answerable"
        return result

    if validation_rejected:
        result["verdict"] = "incorrect"
        result["reason"] = "answer was rejected by validation and replaced by fallback"
        return result

    expected_main = _strip_refs(_strip_parentheses(expected))
    all_expected_numbers = _extract_numbers(_strip_refs(expected))
    query_numbers = set(_extract_numbers(_strip_refs(query)))
    required = _dedupe([n for n in _extract_numbers(expected_main) if n not in query_numbers])
    optional = [n for n in _dedupe(all_expected_numbers) if n not in required]
    answer_numbers = set(_extract_numbers(_strip_refs(answer)))
    expected_words = _content_words(expected_main)
    answer_words = _content_words(answer)
    coverage = (
        round(len(expected_words & answer_words) / len(expected_words), 3)
        if expected_words
        else None
    )

    matched = [n for n in required if n in answer_numbers]
    missing = [n for n in required if n not in answer_numbers]
    result["required_numbers"] = [_fmt_num(n) for n in required]
    result["matched_numbers"] = [_fmt_num(n) for n in matched]
    result["missing_numbers"] = [_fmt_num(n) for n in missing]
    result["optional_numbers"] = [_fmt_num(n) for n in optional]
    result["word_coverage"] = coverage

    if required:
        if missing and not matched:
            result["verdict"] = "incorrect"
            result["reason"] = "none of the required numbers found: " + ", ".join(
                _fmt_num(n) for n in missing
            )
            return result
        if missing:
            result["verdict"] = "review"
            result["reason"] = "partial numbers; missing " + ", ".join(
                _fmt_num(n) for n in missing
            )
            return result
        if coverage is None:
            result["verdict"] = "correct"
            result["reason"] = "all required numbers found; no wording required"
        elif not answer_words:
            result["reason"] = (
                "all required numbers found, but the answer has no words to confirm "
                "what they refer to"
            )
        elif coverage >= _WORD_SUPPORT:
            result["verdict"] = "correct"
            result["reason"] = f"all required numbers found; word coverage {coverage}"
        else:
            result["reason"] = (
                f"all required numbers found but word coverage {coverage} < {_WORD_SUPPORT}"
            )
        return result

    if coverage is None:
        result["reason"] = "expected answer has no checkable content"
    elif coverage >= _WORD_CORRECT:
        result["verdict"] = "correct"
        result["reason"] = f"word coverage {coverage}"
    else:
        result["reason"] = (
            f"no required numbers; word coverage {coverage} < {_WORD_CORRECT} "
            "(wording alone cannot confirm)"
        )
    return result


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    counts = {"correct": 0, "incorrect": 0, "review": 0}
    excluded = 0
    for row in rows:
        if str(row.get("reason", "")).startswith("provider error"):
            excluded += 1
            continue
        counts[row["verdict"]] += 1
    total = len(rows) - excluded
    decided = counts["correct"] + counts["incorrect"]
    return {
        "rows": len(rows),
        "excluded_provider_errors": excluded,
        "scored": total,
        "correct": counts["correct"],
        "incorrect": counts["incorrect"],
        "review": counts["review"],
        "correct_rate_scored": round(counts["correct"] / total, 4) if total else None,
        "correct_rate_decided": round(counts["correct"] / decided, 4) if decided else None,
        "review_rate": round(counts["review"] / total, 4) if total else None,
    }


def score_saved_results(
    results_path: Path, questions_path: Path | None = None
) -> dict[str, Any]:
    """Score a saved Phase 9 eval JSON file against its question file."""
    default_questions = PROJECT_ROOT / "eval" / "phase9_questions_48.jsonl"
    default_sha = PROJECT_ROOT / "eval" / "phase9_questions_48.sha256"
    q_path = questions_path or default_questions
    if questions_path is None and default_sha.exists():
        verify_frozen_sha256(q_path, default_sha)

    questions = {
        str(row["id"]): row
        for row in (
            json.loads(line)
            for line in q_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    out_rows: list[dict[str, Any]] = []
    for row in payload.get("results", []):
        qid = str(row.get("id", ""))
        question = questions.get(qid)
        if question is None:
            out_rows.append(
                {
                    "id": qid,
                    "category": None,
                    "verdict": "review",
                    "reason": "question id not found in question file",
                }
            )
            continue
        scored = score_answer(
            str(question.get("expected_answer", "")),
            str(row.get("answer") or ""),
            query=str(question.get("query", "")),
            should_abstain=bool(question.get("should_abstain", False)),
            abstained=bool(row.get("abstained", False)),
            validation_rejected=bool(row.get("validation_rejected", False)),
            provider_error=row.get("provider_error"),
        )
        out_rows.append({"id": qid, "category": question.get("category"), **scored})

    return {
        "label": DIAGNOSTIC_LABEL,
        "scorer_version": SIMPLE_SCORER_VERSION,
        "results_file": results_path.name,
        "questions_file": q_path.name,
        "note": (
            "The 48-question set has been inspected; these numbers are diagnostic, "
            "not a blind benchmark, and do not replace the v1 metrics."
        ),
        "summary": _aggregate(out_rows),
        "results": out_rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Diagnostic scorer for saved Phase 9 eval results (expected_answer only)."
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=PROJECT_ROOT / "eval" / "phase9_eval_real.json",
    )
    parser.add_argument("--questions", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--show", action="store_true", help="Print one line per question.")
    args = parser.parse_args(argv)
    report = score_saved_results(args.results, args.questions)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    if args.show:
        for row in report["results"]:
            print(f"{row['id']:8} {row['verdict']:9} {row['reason']}")
    print(
        json.dumps(
            {
                "label": report["label"],
                "scorer_version": report["scorer_version"],
                "summary": report["summary"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
