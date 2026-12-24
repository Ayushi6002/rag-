"""Structured PDF extractor combining PyMuPDF (layout/text/equations) and pdfplumber (tables)."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pymupdf

from rag.config import to_project_relative
from rag.extraction.noise import classify_noise_block, scrub_inline_noise
from rag.extraction.schemas import (
    AuditNote,
    ExtractedDocument,
    ExtractedEquation,
    ExtractedReference,
    ExtractedTable,
    TypedBlock,
)
from rag.extraction.tables import TABLE_CAPTION_RE, extract_tables_from_pdf
from rag.logging_utils import get_logger

logger = get_logger("extraction")

NUMBERED_HEADING_RE = re.compile(r"^\s*(\d+(?:\.\d+)*)\.\s+([A-Z][^\n]{2,110})\s*$")
UNNUMBERED_HEADING_SET = {
    "abstract",
    "references",
    "acknowledgments",
    "funding",
    "data availability statement",
    "conflicts of interest",
    "institutional review board statement",
    "informed consent statement",
}
FIGURE_CAPTION_RE = re.compile(r"^\s*Figure\s+\d+\..+", re.IGNORECASE)
EQUATION_NUM_RE = re.compile(r"\((\d{1,2})\)\s*$")
CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffd]")
REF_NUM_ONLY_RE = re.compile(r"^(\d+)\.$")
REF_INLINE_RE = re.compile(r"^(\d+)\.\s+(.+)$")


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_doc_id(pdf_path: Path) -> str:
    """Generate a stable snake_case doc_id from a PDF filename without modifying the file."""
    stem = re.sub(r"[^a-zA-Z0-9]+", "_", pdf_path.stem.strip().lower()).strip("_")
    return stem or "document"


def _detect_equation_garble(raw_text: str) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if CONTROL_CHAR_RE.search(raw_text):
        bad_codes = sorted({f"0x{ord(ch):02x}" for ch in CONTROL_CHAR_RE.findall(raw_text)})
        reasons.append(f"control/replacement chars from math font encoding: {', '.join(bad_codes)}")
    if "\n!\n" in raw_text or raw_text.strip().endswith("!"):
        reasons.append("likely broken LaTeX big delimiter rendered as '!'")
    if "  " in raw_text and any(sym in raw_text for sym in ("√", "∑", "∏", "𝔼", "KL")):
        reasons.append("collapsed fraction or spacing anomaly in math block")
    return bool(reasons), reasons


def _bbox_overlaps_table(
    bbox: tuple[float, float, float, float],
    table_bboxes: list[tuple[float, float, float, float]],
    margin: float = 3.0,
) -> bool:
    x0, y0, x1, y1 = bbox
    for tx0, ty0, tx1, ty1 in table_bboxes:
        if x1 >= tx0 - margin and x0 <= tx1 + margin and y1 >= ty0 - margin and y0 <= ty1 + margin:
            return True
    return False


def _clean_paragraph_text(text: str) -> str:
    # De-hyphenate line breaks inside words while preserving real hyphenated terms.
    text = re.sub(r"([A-Za-z])-\s*\n\s*([a-z])", r"\1\2", text)
    text = re.sub(r"\s*\n\s*", " ", text)
    text = re.sub(r"\s{2,}", " ", text).strip()
    return text


def _heading_level(text: str) -> int | None:
    stripped = text.strip()
    if stripped.lower() in UNNUMBERED_HEADING_SET:
        return 1
    m = NUMBERED_HEADING_RE.match(stripped)
    if m:
        return min(len(m.group(1).split(".")), 3)
    return None


def _extract_references_from_text(
    ref_chunks: list[tuple[int, str]],
) -> list[ExtractedReference]:
    """Parse numbered reference entries kept separate from body text."""
    refs: list[ExtractedReference] = []
    current_num: int | None = None
    current_page = 0
    buf: list[str] = []

    def _flush() -> None:
        if buf:
            joined = _clean_paragraph_text(" ".join(buf))
            if joined:
                refs.append(
                    ExtractedReference(ref_number=current_num, page=current_page, text=joined)
                )

    for page_num, block_text in ref_chunks:
        lines = block_text.splitlines()
        i = 0
        while i < len(lines):
            stripped = lines[i].strip()
            if not stripped:
                i += 1
                continue
            m_only = REF_NUM_ONLY_RE.match(stripped)
            if m_only:
                _flush()
                current_num = int(m_only.group(1))
                current_page = page_num
                buf = []
                i += 1
                continue
            m_inline = REF_INLINE_RE.match(stripped)
            if m_inline:
                _flush()
                current_num = int(m_inline.group(1))
                current_page = page_num
                buf = [m_inline.group(2)]
                i += 1
                continue
            if current_page == 0:
                current_page = page_num
            buf.append(stripped)
            i += 1
    _flush()
    return refs


def _extract_equations_from_page(
    page_num: int,
    raw_blocks: list[tuple[float, float, float, float, str, int, int]],
    table_bboxes: list[tuple[float, float, float, float]],
) -> tuple[list[ExtractedEquation], set[int], dict[int, ExtractedEquation]]:
    """Detect numbered display equations where a block ends with '(N)'."""
    equations: list[ExtractedEquation] = []
    consumed_block_indices: set[int] = set()
    anchor_block_to_eq: dict[int, ExtractedEquation] = {}

    for idx, b in enumerate(raw_blocks):
        x0, y0, x1, y1, txt, _bno, btype = b
        if btype != 0:
            continue
        if _bbox_overlaps_table((x0, y0, x1, y1), table_bboxes):
            continue
        stripped = txt.strip()
        # Avoid false positives on prose lines ending in citation/year parentheticals like (2024).
        m = EQUATION_NUM_RE.search(stripped)
        if not m:
            continue
        eq_num = int(m.group(1))
        # Require standalone '(N)' line at end or short math-heavy block.
        lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
        if lines[-1] != f"({eq_num})":
            continue

        # Collect preceding short math blocks belonging to the same display equation.
        eq_parts: list[tuple[float, int, str]] = [(y0, idx, stripped)]
        for j in range(idx - 1, max(-1, idx - 6), -1):
            px0, py0, px1, py1, ptxt, _pbno, pbtype = raw_blocks[j]
            if pbtype != 0:
                continue
            if _bbox_overlaps_table((px0, py0, px1, py1), table_bboxes):
                continue
            p_clean = ptxt.strip()
            if py1 < y0 - 70 or p_clean.endswith(":"):
                break
            if len(p_clean) > 180 and not CONTROL_CHAR_RE.search(p_clean):
                break
            # Stop if the preceding block is clearly prose (contains multiple English sentences).
            math_markers = ("=", "≥", "≤", "∑", "∏", "min", "max")
            if ". " in p_clean and not any(sym in p_clean for sym in math_markers):
                break
            eq_parts.append((py0, j, p_clean))
            if py0 < y0 - 45:
                break

        eq_parts.sort(key=lambda item: item[0])
        raw_eq_text = "\n".join(item[2] for item in eq_parts)
        is_garbled, reasons = _detect_equation_garble(raw_eq_text)
        eq_obj = ExtractedEquation(
            equation_id=f"eq_{eq_num}",
            equation_number=eq_num,
            page=page_num,
            raw_text=raw_eq_text,
            is_garbled=is_garbled,
            garble_reasons=reasons,
        )
        equations.append(eq_obj)
        anchor_block_to_eq[idx] = eq_obj
        for _y, j, _t in eq_parts:
            consumed_block_indices.add(j)

    return equations, consumed_block_indices, anchor_block_to_eq


def extract_pdf(pdf_path: Path, doc_id: str | None = None) -> ExtractedDocument:
    """Extract structured JSON representation from a PDF without modifying the source file."""
    pdf_path = pdf_path.resolve()
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    resolved_doc_id = doc_id or make_doc_id(pdf_path)
    sha256 = compute_sha256(pdf_path)
    tables = extract_tables_from_pdf(pdf_path)
    tables_by_page: dict[int, list[ExtractedTable]] = {}
    for tbl in tables:
        tables_by_page.setdefault(tbl.page, []).append(tbl)

    doc = pymupdf.open(str(pdf_path))
    title = ""
    authors: list[str] = []
    abstract = ""
    keywords: list[str] = []
    blocks: list[TypedBlock] = []
    equations: list[ExtractedEquation] = []
    audit_notes: list[AuditNote] = []
    noise_counts: dict[str, int] = {}
    ref_chunks: list[tuple[int, str]] = []

    current_section = "Front Matter"
    in_references = False
    block_counter = 0

    try:
        meta = doc.metadata or {}
        if meta.get("title"):
            title = str(meta["title"]).strip()
        if meta.get("author"):
            authors = [a.strip() for a in re.split(r"[;,]", str(meta["author"])) if a.strip()]

        page_count = len(doc)
        for page_idx in range(page_count):
            page_num = page_idx + 1
            page = doc[page_idx]
            page_height = float(page.rect.height)
            raw_blocks = sorted(page.get_text("blocks"), key=lambda b: (round(b[1], 1), b[0]))

            page_tables = tables_by_page.get(page_num, [])
            page_table_bboxes = [t.bbox for t in page_tables if t.bbox is not None]
            emitted_table_ids: set[str] = set()

            page_equations, eq_consumed, anchor_to_eq = _extract_equations_from_page(
                page_num, raw_blocks, page_table_bboxes
            )
            equations.extend(page_equations)

            # Emit equation audit notes for garbled equations (kept separate from content).
            for eq in page_equations:
                if eq.is_garbled:
                    audit_notes.append(
                        AuditNote(
                            note_id=f"audit_eq_garbled_{eq.equation_id}",
                            category="equation_garbled",
                            severity="warning",
                            page=page_num,
                            target_id=eq.equation_id,
                            summary=(
                                f"Equation ({eq.equation_number}) on page {page_num} contains "
                                "garbled math-font symbols/delimiters in extracted text."
                            ),
                            details={"reasons": eq.garble_reasons, "raw_text": eq.raw_text},
                        )
                    )

            for b_idx, b in enumerate(raw_blocks):
                x0, y0, x1, y1, raw_text, _bno, btype = b
                if btype != 0:
                    continue
                bbox = (float(x0), float(y0), float(x1), float(y1))

                # 1. Remove running headers, DOI footers, page-1 sidebar.
                noise_cat = classify_noise_block(page_num, bbox, raw_text, page_height)
                if noise_cat is not None:
                    if noise_cat != "empty":
                        noise_counts[noise_cat] = noise_counts.get(noise_cat, 0) + 1
                    continue

                cleaned_text, inline_counts = scrub_inline_noise(raw_text)
                for k, v in inline_counts.items():
                    noise_counts[k] = noise_counts.get(k, 0) + v
                cleaned_text = cleaned_text.strip()
                if not cleaned_text:
                    continue

                # 2. Skip blocks that sit inside an extracted pdfplumber table bbox.
                if _bbox_overlaps_table(bbox, page_table_bboxes):
                    # Emit the structured table block once at the position of its first overlap.
                    for tbl in page_tables:
                        if (
                            tbl.table_id not in emitted_table_ids
                            and tbl.bbox is not None
                            and _bbox_overlaps_table(bbox, [tbl.bbox])
                        ):
                            emitted_table_ids.add(tbl.table_id)
                            block_counter += 1
                            blocks.append(
                                TypedBlock(
                                    block_id=f"b_{block_counter:04d}",
                                    block_type="table",
                                    section=current_section,
                                    page=page_num,
                                    text=tbl.caption,
                                    table=tbl,
                                )
                            )
                    continue

                # 3. Skip blocks consumed into an extracted equation (emit equation block once).
                if b_idx in eq_consumed:
                    eq_obj = anchor_to_eq.get(b_idx)
                    if eq_obj is not None:
                        block_counter += 1
                        blocks.append(
                            TypedBlock(
                                block_id=f"b_{block_counter:04d}",
                                block_type="equation",
                                section=current_section,
                                page=page_num,
                                text=eq_obj.raw_text,
                                equation=eq_obj,
                            )
                        )
                    continue

                # 4. Page-1 metadata capture (title / keywords / abstract).
                single_line = _clean_paragraph_text(cleaned_text)
                if page_num == 1 and single_line.lower().startswith("keywords:"):
                    kw_raw = single_line.split(":", 1)[1]
                    keywords = [k.strip() for k in re.split(r"[;,]", kw_raw) if k.strip()]
                    continue
                if page_num == 1 and single_line.lower() in {"review", "article"}:
                    continue
                if page_num == 1 and authors and single_line in authors:
                    continue
                if page_num == 1 and title and single_line.startswith(title[:40]):
                    continue
                if page_num == 1 and "University of" in single_line and "@" in single_line:
                    continue

                # 5. Detect References heading and route all following text separately.
                if single_line.lower() == "references":
                    in_references = True
                    current_section = "References"
                    continue
                if in_references:
                    # Stop if an end-matter MDPI disclaimer block starts after references.
                    if "disclaimer/publisher" in single_line.lower():
                        noise_counts["publisher_disclaimer"] = (
                            noise_counts.get("publisher_disclaimer", 0) + 1
                        )
                        continue
                    ref_chunks.append((page_num, cleaned_text))
                    continue

                # 6. Table / Figure captions.
                if TABLE_CAPTION_RE.match(single_line) or FIGURE_CAPTION_RE.match(single_line):
                    block_counter += 1
                    blocks.append(
                        TypedBlock(
                            block_id=f"b_{block_counter:04d}",
                            block_type="caption",
                            section=current_section,
                            page=page_num,
                            text=single_line,
                        )
                    )
                    continue

                # 7. Headings.
                h_level = _heading_level(single_line)
                if h_level is not None:
                    current_section = single_line
                    block_counter += 1
                    blocks.append(
                        TypedBlock(
                            block_id=f"b_{block_counter:04d}",
                            block_type="heading",
                            section=current_section,
                            page=page_num,
                            text=single_line,
                            heading_level=h_level,
                        )
                    )
                    continue

                # 8. Capture Abstract text on page 1 as well as emitting paragraph block.
                if current_section.lower() == "abstract" and not abstract:
                    abstract = single_line

                # 9. Regular body paragraph.
                block_counter += 1
                blocks.append(
                    TypedBlock(
                        block_id=f"b_{block_counter:04d}",
                        block_type="paragraph",
                        section=current_section,
                        page=page_num,
                        text=single_line,
                    )
                )

            # Ensure any table on this page whose bbox didn't hit a text block is still emitted.
            for tbl in page_tables:
                if tbl.table_id not in emitted_table_ids:
                    block_counter += 1
                    blocks.append(
                        TypedBlock(
                            block_id=f"b_{block_counter:04d}",
                            block_type="table",
                            section=current_section,
                            page=page_num,
                            text=tbl.caption,
                            table=tbl,
                        )
                    )
    finally:
        doc.close()

    references = _extract_references_from_text(ref_chunks)

    if not title:
        title = pdf_path.stem

    logger.info(
        "Extracted %s: %d pages, %d blocks, %d tables, %d equations, %d references, %d audit notes",
        resolved_doc_id,
        page_count,
        len(blocks),
        len(tables),
        len(equations),
        len(references),
        len(audit_notes),
    )

    return ExtractedDocument(
        doc_id=resolved_doc_id,
        title=title,
        authors=authors,
        source_path=to_project_relative(pdf_path),
        source_filename=pdf_path.name,
        sha256=sha256,
        page_count=page_count,
        abstract=abstract,
        keywords=keywords,
        blocks=blocks,
        tables=tables,
        equations=equations,
        references=references,
        audit_notes=audit_notes,
        removed_noise_counts=noise_counts,
    )
