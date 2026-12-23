"""General-purpose PDF extractor for non-seed documents (no MDPI/seed-specific rules).

Features:
- Stricter two-column reading-order detection (requires real prose columns)
- General pdfplumber table extraction with captions + unreliable-table flagging
- Appendix heading detection (prevents Acknowledgements from absorbing later pages)
- Footnote separation & figure-label burst filtering
- Empty-page, scanned/image-heavy page, and garbled-text flagging
- References section separation (avoids false positives in TOC)
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pdfplumber
import pymupdf

from rag.extraction.pdf_extractor import _clean_paragraph_text, compute_sha256
from rag.extraction.schemas import (
    AuditNote,
    ExtractedDocument,
    ExtractedReference,
    ExtractedTable,
    TypedBlock,
)
from rag.logging_utils import get_logger

logger = get_logger("extraction.general")

CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffd]")
REF_HEADING_RE = re.compile(r"^(?:\d+\.?\s+)?(?:references|bibliography)\s*$", re.IGNORECASE)
NUMBERED_HEADING_RE = re.compile(r"^\s*(\d+(?:\.\d+)*)\.?\s+([A-Z][^\n]{2,90})\s*$")
# Matches "Appendix A ...", "A.1 Subheading", "H Results on All Tasks for All Model Sizes"
APPENDIX_HEADING_RE = re.compile(
    r"^\s*(?:Appendix\s+[A-Z0-9]+(?:\s*[:.\-–—]\s*.*)?|"
    r"[A-Z](?:\.\d+)+\s+[A-Z][^\n]{2,80}|"
    r"[A-Z]\s+[A-Z][a-z][^\n]{4,75})\s*$"
)
FOOTNOTE_MARKER_RE = re.compile(r"^(?:[∗*†‡§¶]|\d{1,2}\s+(?=[A-Z][a-z]))")
CAPTION_RE = re.compile(r"^\s*(?:Table|Figure|Fig\.)\s+[\dA-Z]+(?:\.\d+)*[:.\s]", re.IGNORECASE)

COMMON_HEADINGS = {
    "abstract",
    "introduction",
    "background",
    "related work",
    "method",
    "methodology",
    "methods",
    "experiments",
    "evaluation",
    "results",
    "discussion",
    "conclusion",
    "conclusions",
    "limitations",
    "acknowledgments",
    "acknowledgements",
    "appendix",
    "broader impact",
    "ethics statement",
}


def sort_blocks_reading_order(
    raw_blocks: list[tuple[Any, ...]],
    page_width: float,
) -> tuple[list[tuple[Any, ...]], bool]:
    """Order text blocks in reading order, handling mixed two-column + full-width layouts.

    Detects true side-by-side columns using BOTH:
    - multi-line prose blocks (>= 80 chars on each side), OR
    - line-per-block columns (e.g. Stanford AI Index 2025) where >= 2 left lines and
      >= 2 right lines (>= 25 chars each) overlap vertically on opposite sides of center.
    Full-width spanning blocks partition the page into horizontal bands so two-column
    prose bands never interleave across full-width charts or headings.
    """
    text_blocks = [b for b in raw_blocks if b[6] == 0 and str(b[4]).strip()]
    if not text_blocks:
        return [], False

    mid_x = page_width / 2.0
    col_margin = page_width * 0.04

    left_col: list[tuple[Any, ...]] = []
    right_col: list[tuple[Any, ...]] = []
    spanning: list[tuple[Any, ...]] = []

    for b in text_blocks:
        x0, _y0, x1, _y1 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
        width = x1 - x0
        if width < page_width * 0.48 and x1 <= mid_x + col_margin:
            left_col.append(b)
        elif width < page_width * 0.48 and x0 >= mid_x - col_margin:
            right_col.append(b)
        else:
            spanning.append(b)

    # Path 1: Classic multi-line prose column blocks (academic papers).
    left_prose = [b for b in left_col if len(str(b[4]).strip()) >= 80]
    right_prose = [b for b in right_col if len(str(b[4]).strip()) >= 80]
    left_big = [b for b in left_col if len(str(b[4]).strip()) >= 160]
    right_big = [b for b in right_col if len(str(b[4]).strip()) >= 160]
    has_block_cols = (
        (len(left_prose) >= 2 and len(right_prose) >= 2)
        or (len(left_big) >= 1 and len(right_big) >= 1)
    )

    # Path 2: Line-per-block mixed layouts (e.g. Stanford AI Index 2025).
    # Require >= 2 left lines (>= 25 chars) sharing vertical bands with right lines (>= 25 chars),
    # and exclude extreme top/bottom header/footer margin strips (handled by y > 70 check).
    left_lines = [b for b in left_col if len(str(b[4]).strip()) >= 25 and float(b[1]) > 70]
    right_lines = [b for b in right_col if len(str(b[4]).strip()) >= 25 and float(b[1]) > 70]
    paired_y_count = 0
    for lb in left_lines:
        ly0, ly1 = float(lb[1]), float(lb[3])
        if any(
            not (float(rb[3]) < ly0 - 4 or float(rb[1]) > ly1 + 4)
            for rb in right_lines
        ):
            paired_y_count += 1
    has_paired_line_cols = paired_y_count >= 2

    is_two_col = has_block_cols or has_paired_line_cols
    if not is_two_col:
        return sorted(text_blocks, key=lambda b: (round(float(b[1]), 1), float(b[0]))), False

    # Partition the page vertically by full-width spanning blocks so each two-column
    # band outputs ALL left-column blocks top-to-bottom, then ALL right-column blocks.
    spanning_sorted = sorted(spanning, key=lambda b: (round(float(b[1]), 1), float(b[0])))
    col_blocks = left_col + right_col

    ordered: list[tuple[Any, ...]] = []
    prev_y = -1e9

    def _emit_band(lo_y: float, hi_y: float) -> None:
        band_left = sorted(
            [b for b in left_col if lo_y <= (float(b[1]) + float(b[3])) / 2.0 < hi_y],
            key=lambda b: (round(float(b[1]), 1), float(b[0])),
        )
        band_right = sorted(
            [b for b in right_col if lo_y <= (float(b[1]) + float(b[3])) / 2.0 < hi_y],
            key=lambda b: (round(float(b[1]), 1), float(b[0])),
        )
        ordered.extend(band_left)
        ordered.extend(band_right)

    for sp in spanning_sorted:
        sp_mid_y = (float(sp[1]) + float(sp[3])) / 2.0
        _emit_band(prev_y, sp_mid_y)
        ordered.append(sp)
        prev_y = sp_mid_y

    if col_blocks:
        _emit_band(prev_y, 1e9)

    return ordered, True


def _is_likely_heading(text: str) -> int | None:
    cleaned = text.strip()
    if len(cleaned) > 100 or "\n" in cleaned:
        return None
    if cleaned.lower() in COMMON_HEADINGS:
        return 1
    if CAPTION_RE.match(cleaned):
        return None
    m = NUMBERED_HEADING_RE.match(cleaned)
    if m and not cleaned.endswith("."):
        return min(len(m.group(1).split(".")), 3)
    if APPENDIX_HEADING_RE.match(cleaned) and not cleaned.endswith("."):
        # Exclude obvious short prose fragments like "A study showed..."
        first_tok = cleaned.split()[0]
        if first_tok.lower() == "appendix":
            return 1
        if first_tok in {"A", "I"} and len(cleaned.split()) > 6:
            return None
        if len(cleaned.split()) <= 10:
            return min(first_tok.count(".") + 1, 3)
    return None


def _is_footnote_block(text: str, y0: float, page_h: float) -> bool:
    """Detect bottom-of-page footnotes / author affiliation notes."""
    if y0 < page_h * 0.72:
        return False
    stripped = text.strip()
    if FOOTNOTE_MARKER_RE.match(stripped):
        return True
    lower = stripped.lower()
    return any(
        kw in lower
        for kw in (
            "is visiting universit",
            "equal contribution",
            "corresponding author",
            "preprint. under review",
            "work done while at",
            "author emails",
        )
    )


def _is_short_label_token(text: str) -> bool:
    """Identify short non-sentence diagram/figure label tokens."""
    stripped = text.strip()
    if not stripped or len(stripped) > 48:
        return False
    if stripped.endswith((".", "?", "!", ":")):
        return False
    if NUMBERED_HEADING_RE.match(stripped) or APPENDIX_HEADING_RE.match(stripped):
        return False
    if stripped.lower() in COMMON_HEADINGS:
        return False
    words = stripped.split()
    return len(words) <= 6


def _is_junk_table(
    cleaned_rows: list[list[str]],
    caption: str,
) -> tuple[bool, str]:
    """Detect unreliable or chart-label junk tables (e.g. AI Index p.393 bar labels)."""
    col_counts = [len(r) for r in cleaned_rows]
    max_cols = max(col_counts)
    all_cells = [c for r in cleaned_rows for c in r]
    total_cells = len(all_cells)
    empty_cells = sum(1 for c in all_cells if not c)
    empty_ratio = empty_cells / total_cells if total_cells else 1.0
    inconsistent_cols = len(set(col_counts)) > 1
    non_empty = [c for c in all_cells if c]
    tiny_cells = sum(1 for c in non_empty if len(c) <= 2 or c in {"%", "l %", "—", "-"})
    tiny_ratio = tiny_cells / len(non_empty) if non_empty else 1.0
    has_header_text = any(h.strip() for h in cleaned_rows[0])
    is_generic_caption = caption.startswith("Table (p.")

    reasons: list[str] = []
    if empty_ratio > 0.50:
        reasons.append(f"empty_ratio={empty_ratio:.2f}")
    if inconsistent_cols:
        reasons.append(f"inconsistent_cols={sorted(set(col_counts))}")
    if max_cols > 15:
        reasons.append(f"too_many_cols={max_cols}")
    if tiny_ratio > 0.55 and is_generic_caption:
        reasons.append(f"fragmented_chart_labels={tiny_ratio:.2f}")
    if not has_header_text and is_generic_caption:
        reasons.append("empty_header_no_caption")
    # Also catch fragmented word splits like "Portuga" | "l %" (single-letter "%" cell).
    if is_generic_caption and sum(1 for c in non_empty if c.endswith(" %") and len(c) <= 4) >= 2:
        reasons.append("split_percent_chart_labels")
    return bool(reasons), "; ".join(reasons)


def _extract_reliable_tables_on_page(
    plumber_page: pdfplumber.page.Page,
    doc_id: str,
    page_num: int,
    raw_blocks: list[tuple[Any, ...]],
    table_seq_start: int,
) -> tuple[list[ExtractedTable], list[AuditNote]]:
    """Detect tables via pdfplumber on a non-seed page; flag unreliable ones."""
    tables_out: list[ExtractedTable] = []
    notes_out: list[AuditNote] = []

    try:
        found = plumber_page.find_tables()
    except Exception:  # noqa: BLE001
        return [], []

    if not found:
        return [], []

    captions: list[tuple[float, float, str]] = []
    for b in raw_blocks:
        if b[6] != 0:
            continue
        t = _clean_paragraph_text(str(b[4]))
        if re.match(r"^(?:Table|Figure)\s+[\dA-Z]+(?:\.\d+)*[:.\s]", t, re.IGNORECASE):
            captions.append((float(b[1]), float(b[3]), t))

    seq = table_seq_start
    for ft in found:
        raw_rows = ft.extract()
        if not raw_rows or len(raw_rows) < 2:
            continue

        cleaned_rows: list[list[str]] = []
        for r in raw_rows:
            cr = [re.sub(r"\s+", " ", (c or "")).strip() for c in r]
            if any(cr):
                cleaned_rows.append(cr)

        if len(cleaned_rows) < 2:
            continue

        col_counts = [len(r) for r in cleaned_rows]
        max_cols = max(col_counts)
        if max_cols < 2:
            continue

        headers = cleaned_rows[0]
        body_rows = cleaned_rows[1:]
        bbox = tuple(round(float(v), 2) for v in ft.bbox)
        bx0, by0, bx1, by1 = bbox

        caption = f"Table (p.{page_num})"
        best_dist = 80.0
        for cy0, cy1, ctext in captions:
            dist = min(abs(by0 - cy1), abs(cy0 - by1))
            if dist < best_dist:
                best_dist = dist
                caption = ctext

        is_unreliable, reason = _is_junk_table(cleaned_rows, caption)

        seq += 1
        table_id = f"{doc_id}_t{seq:03d}"
        if is_unreliable:
            notes_out.append(
                AuditNote(
                    note_id=f"audit_unreliable_{table_id}",
                    category="table_mismatch",
                    severity="warning",
                    page=page_num,
                    target_id=table_id,
                    summary=(
                        f"Extracted table on page {page_num} flagged as unreliable ({reason}); "
                        "excluded from searchable index and kept in audit log."
                    ),
                    details={"reason": reason, "caption": caption, "bbox": bbox},
                )
            )

        tables_out.append(
            ExtractedTable(
                table_id=table_id,
                table_number=seq,
                caption=caption,
                page=page_num,
                headers=headers,
                rows=body_rows,
                bbox=(bx0, by0, bx1, by1),
                extraction_method="pdfplumber_find_tables",
                is_unreliable=is_unreliable,
                unreliable_reason=reason,
            )
        )

    return tables_out, notes_out


def _bbox_overlaps(
    bbox: tuple[float, float, float, float],
    targets: list[tuple[float, float, float, float]],
    margin: float = 2.0,
) -> bool:
    x0, y0, x1, y1 = bbox
    for tx0, ty0, tx1, ty1 in targets:
        if x1 >= tx0 - margin and x0 <= tx1 + margin and y1 >= ty0 - margin and y0 <= ty1 + margin:
            return True
    return False


def extract_general_pdf(
    pdf_path: Path,
    doc_id: str,
    title: str,
    authors: list[str],
    extract_tables: bool = True,
) -> tuple[ExtractedDocument, dict[str, object]]:
    """Extract a non-seed PDF with two-column handling, tables, footnotes & diagnostics."""
    pdf_path = pdf_path.resolve()
    sha256 = compute_sha256(pdf_path)

    blocks: list[TypedBlock] = []
    tables: list[ExtractedTable] = []
    references: list[ExtractedReference] = []
    footnotes: list[str] = []
    audit_notes: list[AuditNote] = []
    removed_counts: dict[str, int] = {}

    empty_pages: list[int] = []
    scanned_pages: list[int] = []
    garbled_pages: list[int] = []
    two_col_pages: int = 0
    unreliable_tables_count: int = 0

    current_section = "Front Matter"
    in_references = False
    block_counter = 0
    table_seq = 0

    doc = pymupdf.open(str(pdf_path))
    plumber_ctx = pdfplumber.open(str(pdf_path)) if extract_tables else None
    try:
        page_count = len(doc)
        min_ref_page = max(2, int(page_count * 0.4))

        for page_idx in range(page_count):
            page_num = page_idx + 1
            page = doc[page_idx]
            page_w = float(page.rect.width)
            page_h = float(page.rect.height)

            raw_blocks = page.get_text("blocks")
            ordered, is_two_col = sort_blocks_reading_order(raw_blocks, page_w)
            if is_two_col:
                two_col_pages += 1

            page_text = " ".join(str(b[4]).strip() for b in ordered)
            image_count = len(page.get_images(full=False))

            # Flag empty or suspected scanned pages instead of silently skipping.
            if len(page_text.strip()) < 30:
                if image_count > 0:
                    scanned_pages.append(page_num)
                    audit_notes.append(
                        AuditNote(
                            note_id=f"audit_scanned_{doc_id}_p{page_num}",
                            category="extraction_limitation",
                            severity="warning",
                            page=page_num,
                            summary=(
                                f"Page {page_num} has <30 chars of text and {image_count} "
                                "image(s); suspected scanned or image-only page."
                            ),
                        )
                    )
                else:
                    empty_pages.append(page_num)
                    audit_notes.append(
                        AuditNote(
                            note_id=f"audit_empty_{doc_id}_p{page_num}",
                            category="extraction_limitation",
                            severity="info",
                            page=page_num,
                            summary=f"Page {page_num} contains <30 chars of extracted text.",
                        )
                    )
                continue
            if len(page_text.strip()) < 80 and image_count > 0:
                scanned_pages.append(page_num)
                audit_notes.append(
                    AuditNote(
                        note_id=f"audit_scanned_{doc_id}_p{page_num}",
                        category="extraction_limitation",
                        severity="info",
                        page=page_num,
                        summary=(
                            f"Page {page_num} has low text ({len(page_text.strip())} chars) "
                            f"with {image_count} image(s); possible figure/slide/scan page."
                        ),
                    )
                )

            if CONTROL_CHAR_RE.search(page_text):
                garbled_pages.append(page_num)

            # Extract tables on this page via pdfplumber (skip reference pages).
            page_tables: list[ExtractedTable] = []
            if plumber_ctx is not None and not in_references:
                p_tbls, t_notes = _extract_reliable_tables_on_page(
                    plumber_page=plumber_ctx.pages[page_idx],
                    doc_id=doc_id,
                    page_num=page_num,
                    raw_blocks=raw_blocks,
                    table_seq_start=table_seq,
                )
                if p_tbls:
                    table_seq = p_tbls[-1].table_number or table_seq
                    page_tables = p_tbls
                    tables.extend(p_tbls)
                    unreliable_tables_count += sum(1 for t in p_tbls if t.is_unreliable)
                audit_notes.extend(t_notes)

            page_table_bboxes = [t.bbox for t in page_tables if t.bbox is not None]
            emitted_table_ids: set[str] = set()

            # Pre-identify short figure-label bursts (>=3 consecutive short non-sentence blocks).
            label_flags = [_is_short_label_token(str(b[4])) for b in ordered]
            skip_label_indices: set[int] = set()
            run_start = 0
            while run_start < len(label_flags):
                if label_flags[run_start]:
                    run_end = run_start
                    while run_end < len(label_flags) and label_flags[run_end]:
                        run_end += 1
                    if run_end - run_start >= 3:
                        for k in range(run_start, run_end):
                            skip_label_indices.add(k)
                    run_start = run_end
                else:
                    run_start += 1

            for b_idx, b in enumerate(ordered):
                x0, y0, x1, y1 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
                bbox = (x0, y0, x1, y1)
                raw_txt = str(b[4]).strip()

                # Skip tiny page-number margin bands at extreme top/bottom.
                if (y1 < 36 or y0 > page_h - 32) and len(raw_txt) <= 20:
                    removed_counts["margin_page_number"] = (
                        removed_counts.get("margin_page_number", 0) + 1
                    )
                    continue

                # Emit table block once when we hit its bbox, skipping flattened table text.
                if _bbox_overlaps(bbox, page_table_bboxes):
                    for tbl in page_tables:
                        if (
                            tbl.table_id not in emitted_table_ids
                            and tbl.bbox is not None
                            and _bbox_overlaps(bbox, [tbl.bbox])
                        ):
                            emitted_table_ids.add(tbl.table_id)
                            if not tbl.is_unreliable:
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

                cleaned = _clean_paragraph_text(raw_txt)
                if not cleaned:
                    continue

                # Separate bottom-of-page footnotes from body text (never capture headings).
                if _is_likely_heading(cleaned) is None and _is_footnote_block(cleaned, y0, page_h):
                    footnotes.append(f"[p.{page_num}] {cleaned}")
                    removed_counts["footnotes_separated"] = (
                        removed_counts.get("footnotes_separated", 0) + 1
                    )
                    continue

                # Skip consecutive diagram/figure-label bursts.
                if b_idx in skip_label_indices:
                    removed_counts["figure_label_noise"] = (
                        removed_counts.get("figure_label_noise", 0) + 1
                    )
                    continue

                # Separate References/Bibliography from searchable body text.
                # Works even when References appears before 40% of total pages (e.g. Perez 2022)
                # by verifying the next block starts with a reference citation marker ([1] / 1.).
                if not in_references and page_num >= 2 and REF_HEADING_RE.match(cleaned):
                    looks_like_refs = page_num >= min_ref_page
                    if not looks_like_refs and b_idx + 1 < len(ordered):
                        nxt = _clean_paragraph_text(str(ordered[b_idx + 1][4]))
                        looks_like_refs = bool(re.match(r"^(?:\[1\]|1\.)\s+", nxt))
                    if looks_like_refs:
                        in_references = True
                        current_section = "References"
                        continue

                if in_references:
                    # Exit references if an Appendix heading starts afterwards (keeps appendices).
                    if APPENDIX_HEADING_RE.match(cleaned) and not cleaned.endswith("."):
                        in_references = False
                        current_section = cleaned
                        block_counter += 1
                        blocks.append(
                            TypedBlock(
                                block_id=f"b_{block_counter:04d}",
                                block_type="heading",
                                section=current_section,
                                page=page_num,
                                text=cleaned,
                                heading_level=1,
                            )
                        )
                        continue
                    references.append(
                        ExtractedReference(ref_number=None, page=page_num, text=cleaned)
                    )
                    continue

                h_level = _is_likely_heading(cleaned)
                if h_level is not None:
                    current_section = cleaned
                    block_counter += 1
                    blocks.append(
                        TypedBlock(
                            block_id=f"b_{block_counter:04d}",
                            block_type="heading",
                            section=current_section,
                            page=page_num,
                            text=cleaned,
                            heading_level=h_level,
                        )
                    )
                    continue

                block_counter += 1
                blocks.append(
                    TypedBlock(
                        block_id=f"b_{block_counter:04d}",
                        block_type="paragraph",
                        section=current_section,
                        page=page_num,
                        text=cleaned,
                    )
                )

            # Emit any reliable table whose bbox didn't overlap a text block.
            for tbl in page_tables:
                if tbl.table_id not in emitted_table_ids and not tbl.is_unreliable:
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
        if plumber_ctx is not None:
            plumber_ctx.close()

    if garbled_pages:
        audit_notes.append(
            AuditNote(
                note_id=f"audit_garbled_{doc_id}",
                category="extraction_limitation",
                severity="warning",
                page=garbled_pages[0],
                summary=(
                    f"{len(garbled_pages)} page(s) contain control/replacement characters "
                    "(often math fonts or symbol encodings)."
                ),
                details={"garbled_pages": garbled_pages[:30]},
            )
        )

    extracted = ExtractedDocument(
        doc_id=doc_id,
        title=title,
        authors=authors,
        source_path=str(pdf_path),
        source_filename=pdf_path.name,
        sha256=sha256,
        page_count=page_count,
        blocks=blocks,
        tables=tables,
        references=references,
        footnotes=footnotes,
        audit_notes=audit_notes,
        removed_noise_counts=removed_counts,
    )
    stats: dict[str, object] = {
        "doc_id": doc_id,
        "page_count": page_count,
        "block_count": len(blocks),
        "table_count": len([t for t in tables if not t.is_unreliable]),
        "unreliable_table_count": unreliable_tables_count,
        "footnotes_count": len(footnotes),
        "figure_label_noise_removed": removed_counts.get("figure_label_noise", 0),
        "reference_blocks": len(references),
        "two_column_pages": two_col_pages,
        "empty_pages": empty_pages,
        "scanned_or_image_heavy_pages": scanned_pages,
        "garbled_pages": garbled_pages,
        "status": "ok",
    }
    return extracted, stats
