"""Semantic claim-support checks: polarity/negation and row/sentence entity-number binding."""

from __future__ import annotations

import re

NEGATION_RE = re.compile(
    r"\b(?:not|never|no|none|neither|nor|cannot|can't|won't|don't|doesn't|didn't|"
    r"isn't|aren't|wasn't|weren't|without|impossible)\b",
    re.IGNORECASE,
)
WORD_RE = re.compile(r"[a-z0-9]+")
NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])(?<![A-Za-z]-)(-?\d+(?:,\d{3})*(?:\.\d+)?%?)")
REF_NUMBER_RE = re.compile(
    r"\b(?:table|figure|fig\.?|equation|eq\.?|section|page|p\.)\s*\d+(?:\.\d+)*",
    re.IGNORECASE,
)
_SENT_SPLIT_RE = re.compile(
    r"(?<!\bFig)(?<!\bEq)(?<!\bet al)(?<!\be\.g)(?<!\bi\.e)(?<!\bvs)(?<!\bDr)(?<!\bMr)(?<!\bU\.S)"
    r"(?<=[.!?])\s+(?=[A-Z0-9(\"'])"
)
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "as", "or",
    "and", "that", "this", "it", "its", "their", "they", "which", "who",
    "than", "also", "not", "can", "may", "will", "has", "have", "had",
    "do", "does", "did", "projected", "reported", "estimated", "value",
    "values", "using", "based", "according", "shown", "shows",
}


def _tokens(text: str) -> set[str]:
    cleaned = REF_NUMBER_RE.sub(" ", text.lower())
    return {w for w in WORD_RE.findall(cleaned) if w not in STOPWORDS and len(w) >= 3}


def _numbers(text: str) -> list[str]:
    cleaned = REF_NUMBER_RE.sub(" ", text)
    out: list[str] = []
    for raw in NUMBER_RE.findall(cleaned):
        norm = raw.replace(",", "").rstrip("%")
        if norm and not re.match(r"^(?:19|20)\d{2}$", norm):
            out.append(norm)
    return out


def _join_wrapped_prose_lines(lines: list[str]) -> str:
    """Rejoin PDF line-wrapped / column-broken prose lines into continuous text."""
    if not lines:
        return ""
    merged = lines[0].strip()
    for raw in lines[1:]:
        nxt = raw.strip()
        if not nxt:
            continue
        merged = merged[:-1] + nxt if merged.endswith("-") else f"{merged} {nxt}"
    return re.sub(r"\s+", " ", merged).strip()


def _parse_source_sections(source_text: str) -> tuple[list[str], list[str], list[str]]:
    """Return (table_header_lines, table_data_rows, prose_sentences)."""
    table_headers: list[str] = []
    table_rows: list[str] = []
    prose_sentences: list[str] = []
    prose_buf: list[str] = []

    def _flush_prose() -> None:
        if not prose_buf:
            return
        joined = _join_wrapped_prose_lines(prose_buf)
        prose_buf.clear()
        if not joined:
            return
        for sent in _SENT_SPLIT_RE.split(joined):
            ss = sent.strip()
            if ss:
                prose_sentences.append(ss)

    seen_table_row = False
    for line in source_text.splitlines():
        s = line.strip()
        if not s:
            if prose_buf and prose_buf[-1].strip().endswith((".", "?", "!", ":")):
                _flush_prose()
            continue
        if s.startswith("[") and s.endswith("]") and "|" in s:
            _flush_prose()
            continue
        if re.match(r"^\|[\s\-|]+\|$", s):
            _flush_prose()
            # Previous pipe line (if any) was the column header row.
            if table_rows and len(table_rows) == 1 and not table_headers:
                table_headers.append(table_rows.pop(0))
            seen_table_row = True
            continue
        if s.startswith("|"):
            _flush_prose()
            if not table_headers and not seen_table_row and not table_rows:
                # First pipe line may be header (confirmed if separator follows).
                table_rows.append(s)
            else:
                table_rows.append(s)
            continue
        prose_buf.append(s)

    _flush_prose()
    return table_headers, table_rows, prose_sentences


def split_source_units(source_text: str) -> list[str]:
    """Split source chunk text into table data rows and wrapped-joined prose sentences."""
    _headers, rows, prose = _parse_source_sections(source_text)
    return rows + prose


def has_negation(text: str) -> bool:
    """Return True if text contains an explicit negation cue."""
    return bool(NEGATION_RE.search(text))


def _row_label_tokens(row_line: str) -> set[str]:
    """Extract tokens from the first (label) cell of a markdown table row."""
    cells = [c.strip() for c in row_line.strip("|").split("|")]
    return _tokens(cells[0]) if cells else set()


def check_semantic_support(
    claim_text: str,
    source_text: str,
    *,
    is_calculation: bool = False,
) -> list[str]:
    """Detect negated claims and swapped numbers across table data rows OR prose sentences."""
    issues: list[str] = []
    table_headers, table_rows, prose_sentences = _parse_source_sections(source_text)
    all_units = table_rows + prose_sentences
    if not all_units:
        return issues

    claim_toks = _tokens(claim_text)
    if not claim_toks:
        return issues

    # 1. Polarity / negation mismatch check: split long units into sentences so an unrelated
    # negation in a flattened table cell doesn't taint a positive sentence, preferring sentences
    # that contain the claim's numbers.
    claim_nums = _numbers(claim_text)
    polarity_units: list[str] = []
    for u in all_units:
        parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+", u.strip()) if s.strip()]
        polarity_units.extend(parts if parts else [u])

    def _polarity_score(u: str) -> tuple[int, float]:
        ov = len(claim_toks & _tokens(u)) / len(claim_toks)
        has_num = 1 if (claim_nums and any(n in _numbers(u) for n in claim_nums)) else 0
        return (has_num, ov)

    best_all_unit = max(polarity_units, key=_polarity_score)
    _, best_all_ov = _polarity_score(best_all_unit)
    claim_neg = has_negation(claim_text)
    source_neg = has_negation(best_all_unit)
    if claim_neg != source_neg and best_all_ov >= 0.30:
        issues.append(
            f"polarity/negation mismatch against best-matching source unit "
            f"(claim_negated={claim_neg}, source_negated={source_neg}): {best_all_unit[:120]!r}"
        )

    if is_calculation:
        return issues

    if not claim_nums:
        return issues

    # 2a. Table data-row check (match using row label + column header, NEVER caption alone).
    if table_rows:
        header_toks = _tokens(" ".join(table_headers))
        row_scores: list[tuple[float, float, str]] = []
        for r in table_rows:
            label_toks = _row_label_tokens(r)
            label_ov = len(claim_toks & label_toks) / max(1, len(label_toks)) if label_toks else 0.0
            full_toks = _tokens(r) | header_toks
            full_ov = len(claim_toks & full_toks) / len(claim_toks)
            row_scores.append((label_ov, full_ov, r))
        row_scores.sort(key=lambda item: (item[0], item[1]), reverse=True)
        best_lbl_ov, _best_full_ov, best_row = row_scores[0]

        for num in claim_nums:
            rows_with_num = [(lo, fo, r) for lo, fo, r in row_scores if num in _numbers(r)]
            if not rows_with_num:
                # Number is not in table data rows; fall through to prose check below if present.
                continue
            best_num_lbl_ov, _bn_fo, best_num_row = rows_with_num[0]
            # Reject ONLY if a different data row's entity label matches clearly better.
            if num not in _numbers(best_row) and best_lbl_ov >= 0.5 and (
                best_lbl_ov - best_num_lbl_ov
            ) >= 0.25:
                issues.append(
                    f"number '{num}' is bound to a different row/sentence than the "
                    f"claim's entities (best entity match={best_row[:90]!r} vs "
                    f"unit with '{num}'={best_num_row[:90]!r})"
                )
        return issues

    # 2b. Prose sentence-level check (reject only when another sentence with a competing
    # number clearly owns the claim's entities; do NOT reject when the number's own
    # sentence supports the claim).
    context_units = [
    f"{prose_sentences[i - 1]} {s}"
    if i and re.match(r"(?:This|That|These|Those|It)\b", s)
    else s
    for i, s in enumerate(prose_sentences)
    ]
    prose_scores = sorted(
        ((len(claim_toks & _tokens(s)) / len(claim_toks), s) for s in context_units),
        key=lambda item: item[0],
        reverse=True,
    )
    if not prose_scores:
        return issues
    best_p_ov, best_p_sent = prose_scores[0]
    best_p_nums = set(_numbers(best_p_sent))

    for num in claim_nums:
        sents_with_num = [(ov, s) for ov, s in prose_scores if num in _numbers(s)]
        if not sents_with_num:
            continue
        best_num_ov, best_num_sent = sents_with_num[0]
        if (
            num not in best_p_nums
            and bool(best_p_nums)
            and (best_p_ov - best_num_ov) >= 0.25
        ):
            issues.append(
                f"number '{num}' is bound to a different row/sentence than the "
                f"claim's entities (best entity match={best_p_sent[:90]!r} vs "
                f"unit with '{num}'={best_num_sent[:90]!r})"
            )

    return issues
