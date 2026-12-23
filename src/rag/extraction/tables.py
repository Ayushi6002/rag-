"""Booktabs-aware table extraction using pdfplumber + PyMuPDF geometry."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pdfplumber
import pymupdf

from rag.extraction.schemas import ExtractedTable

TABLE_CAPTION_RE = re.compile(r"^\s*Table\s+(\d+)\.\s*(.+)$", re.IGNORECASE)


def _clean_cell(value: str | None) -> str:
    if not value:
        return ""
    text = re.sub(r"-\s*\n\s*", "-", value)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _group_words_into_lines(
    words: list[dict[str, Any]],
    y_tolerance: float = 4.0,
) -> list[list[dict[str, Any]]]:
    """Group pdfplumber word dicts into visual lines ordered top-to-bottom."""
    if not words:
        return []
    sorted_words = sorted(words, key=lambda w: (float(w["top"]), float(w["x0"])))
    lines: list[list[dict[str, Any]]] = [[sorted_words[0]]]
    for w in sorted_words[1:]:
        prev_top = float(lines[-1][0]["top"])
        if abs(float(w["top"]) - prev_top) <= y_tolerance:
            lines[-1].append(w)
        else:
            lines.append([w])
    for line in lines:
        line.sort(key=lambda w: float(w["x0"]))
    return lines


def _infer_column_bounds_by_whitespace(
    words: list[dict[str, Any]],
    x_min: float,
    x_max: float,
    min_gap: float = 5.5,
) -> list[tuple[float, float]]:
    """Find true column boundaries using vertical whitespace gaps across all table words."""
    if not words:
        return [(x_min, x_max)]

    intervals = sorted((float(w["x0"]), float(w["x1"])) for w in words)
    merged: list[list[float]] = [[intervals[0][0], intervals[0][1]]]
    for start, end in intervals[1:]:
        if start <= merged[-1][1] + min_gap:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])

    bounds: list[tuple[float, float]] = []
    for idx, (_s, _e) in enumerate(merged):
        col_start = x_min - 20.0 if idx == 0 else (merged[idx - 1][1] + merged[idx][0]) / 2.0
        col_end = (
            x_max + 20.0
            if idx == len(merged) - 1
            else (merged[idx][1] + merged[idx + 1][0]) / 2.0
        )
        bounds.append((col_start, col_end))
    return bounds


def _assign_words_to_columns(
    words: list[dict[str, Any]],
    col_bounds: list[tuple[float, float]],
) -> list[str]:
    """Assign each word to its column by horizontal midpoint and join in reading order."""
    cols: list[list[dict[str, Any]]] = [[] for _ in col_bounds]
    for w in words:
        mid_x = (float(w["x0"]) + float(w["x1"])) / 2.0
        assigned = len(col_bounds) - 1
        for ci, (cs, ce) in enumerate(col_bounds):
            if cs <= mid_x < ce:
                assigned = ci
                break
        cols[assigned].append(w)

    result: list[str] = []
    for col_words in cols:
        if not col_words:
            result.append("")
            continue
        lines = _group_words_into_lines(col_words, y_tolerance=3.5)
        joined = " ".join(" ".join(str(w["text"]) for w in ln) for ln in lines)
        result.append(_clean_cell(joined))
    return result


def _extract_booktabs_table_on_page(
    plumber_page: pdfplumber.page.Page,
    bbox: tuple[float, float, float, float],
    table_num: int,
    caption: str,
    page_num: int,
) -> ExtractedTable:
    """Extract a LaTeX booktabs table using horizontal rules + vertical whitespace projection."""
    x0, y0, x1, y1 = bbox
    x_pad = 10.0
    y_pad = 2.0
    crop_bbox = (
        max(0.0, x0 - x_pad),
        max(0.0, y0 - y_pad),
        min(float(plumber_page.width), x1 + x_pad),
        min(float(plumber_page.height), y1 + y_pad),
    )
    cropped = plumber_page.crop(crop_bbox)

    # Collect wide horizontal rules (top, mid, row dividers, bottom).
    h_lines = sorted(
        {
            round(float(obj["top"]), 1)
            for obj in cropped.lines + cropped.rects
            if abs(float(obj.get("x1", 0)) - float(obj.get("x0", 0))) > (x1 - x0) * 0.5
        }
    )

    all_words = cropped.extract_words(
        x_tolerance=1.5,
        y_tolerance=3.0,
        keep_blank_chars=False,
    )
    if not all_words:
        return ExtractedTable(
            table_id=f"table_{table_num}",
            table_number=table_num,
            caption=caption,
            page=page_num,
            bbox=(round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)),
            extraction_method="pdfplumber_empty",
        )

    # Determine column boundaries using whitespace projection across all words.
    col_bounds = _infer_column_bounds_by_whitespace(
        all_words,
        x_min=crop_bbox[0],
        x_max=crop_bbox[2],
        min_gap=5.5,
    )

    # If ruled table (top, mid, internal row rules, bottom): group words into horizontal bands.
    if len(h_lines) >= 4:
        bands: list[list[dict[str, Any]]] = []
        for idx in range(len(h_lines) - 1):
            y_lo = h_lines[idx] - 0.5
            y_hi = h_lines[idx + 1] + 0.5
            band_words = [
                w
                for w in all_words
                if y_lo <= (float(w["top"]) + float(w["bottom"])) / 2.0 < y_hi
            ]
            if band_words:
                bands.append(band_words)
        rows = [_assign_words_to_columns(b, col_bounds) for b in bands]
        headers = rows[0] if rows else []
        body_rows = rows[1:] if len(rows) > 1 else []
        return ExtractedTable(
            table_id=f"table_{table_num}",
            table_number=table_num,
            caption=caption,
            page=page_num,
            headers=headers,
            rows=body_rows,
            bbox=(round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)),
            extraction_method="pdfplumber_whitespace_ruled",
        )

    # If unruled body (only top/mid/bottom rules, e.g. Tables 5, 9, 10):
    if len(h_lines) == 3:
        top_y, mid_y, bot_y = h_lines[0], h_lines[1], h_lines[-1]
        header_words = [
            w
            for w in all_words
            if (top_y - 1.0) <= (float(w["top"]) + float(w["bottom"])) / 2.0 < (mid_y + 0.5)
        ]
        body_words = [
            w
            for w in all_words
            if (mid_y + 0.5) <= (float(w["top"]) + float(w["bottom"])) / 2.0 <= (bot_y + 1.0)
        ]
        headers = _assign_words_to_columns(header_words, col_bounds)
        body_lines = _group_words_into_lines(body_words, y_tolerance=4.0)
        body_rows = [_assign_words_to_columns(ln, col_bounds) for ln in body_lines]
        body_rows = [r for r in body_rows if any(r)]
        return ExtractedTable(
            table_id=f"table_{table_num}",
            table_number=table_num,
            caption=caption,
            page=page_num,
            headers=headers,
            rows=body_rows,
            bbox=(round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)),
            extraction_method="pdfplumber_whitespace_unruled",
        )

    # Fallback: line-by-line grouping.
    lines = _group_words_into_lines(all_words, y_tolerance=4.0)
    rows = [_assign_words_to_columns(ln, col_bounds) for ln in lines]
    headers = rows[0] if rows else []
    body_rows = rows[1:] if len(rows) > 1 else []
    return ExtractedTable(
        table_id=f"table_{table_num}",
        table_number=table_num,
        caption=caption,
        page=page_num,
        headers=headers,
        rows=body_rows,
        bbox=(round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)),
        extraction_method="pdfplumber_whitespace_fallback",
    )


def _find_table_bboxes_for_page(
    fitz_page: pymupdf.Page,
) -> list[tuple[int, str, tuple[float, float, float, float]]]:
    """Locate (table_number, caption, table_bbox) on a page using captions and rules."""
    blocks = fitz_page.get_text("blocks")
    captions: list[tuple[int, str, float, float]] = []
    for b in blocks:
        _x0, y0, _x1, y1, txt, _bno, btype = b
        if btype != 0:
            continue
        single_line = re.sub(r"\s+", " ", txt).strip()
        m = TABLE_CAPTION_RE.match(single_line)
        if m:
            captions.append((int(m.group(1)), single_line, float(y0), float(y1)))

    if not captions:
        return []

    captions.sort(key=lambda item: item[2])

    page_w = float(fitz_page.rect.width)
    wide_rules: list[tuple[float, float, float]] = []
    for d in fitz_page.get_drawings():
        rect = d.get("rect")
        if rect is None:
            continue
        w = float(rect.x1 - rect.x0)
        h = float(rect.y1 - rect.y0)
        if w > page_w * 0.55 and h <= 3.0:
            wide_rules.append((float(rect.y0), float(rect.x0), float(rect.x1)))
    wide_rules.sort(key=lambda item: item[0])

    results: list[tuple[int, str, tuple[float, float, float, float]]] = []
    for idx, (tnum, caption, _cy0, cy1) in enumerate(captions):
        next_cap_y = (
            captions[idx + 1][2] if idx + 1 < len(captions) else float(fitz_page.rect.height)
        )
        table_rules = [r for r in wide_rules if (cy1 - 2.0) <= r[0] < (next_cap_y - 4.0)]
        if len(table_rules) >= 2:
            top_y = table_rules[0][0]
            bot_y = table_rules[-1][0]
            tx0 = min(r[1] for r in table_rules)
            tx1 = max(r[2] for r in table_rules)
            results.append((tnum, caption, (tx0, top_y, tx1, bot_y)))

    return results


def extract_tables_from_pdf(pdf_path: Path) -> list[ExtractedTable]:
    """Extract all caption-anchored tables from a PDF using PyMuPDF + pdfplumber."""
    tables: list[ExtractedTable] = []
    fitz_doc = pymupdf.open(str(pdf_path))
    try:
        with pdfplumber.open(str(pdf_path)) as plumber_doc:
            for page_idx in range(len(fitz_doc)):
                fitz_page = fitz_doc[page_idx]
                located = _find_table_bboxes_for_page(fitz_page)
                if not located:
                    continue
                plumber_page = plumber_doc.pages[page_idx]
                for tnum, caption, bbox in located:
                    tbl = _extract_booktabs_table_on_page(
                        plumber_page=plumber_page,
                        bbox=bbox,
                        table_num=tnum,
                        caption=caption,
                        page_num=page_idx + 1,
                    )
                    tables.append(tbl)
    finally:
        fitz_doc.close()

    return tables
