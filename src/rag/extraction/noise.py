"""Noise detection and scrubbing for academic PDFs (MDPI and general)."""

from __future__ import annotations

import re

# Patterns for running headers, DOI footers, page-1 sidebar, and stray %MDPI notes.
RUNNING_HEADER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^\s*Big\s+Data\s+Cogn\.\s+Comput\.\s+\d{4},\s*\d+,\s*\d+\s*$", re.IGNORECASE),
    re.compile(r"^\s*\d+\s+of\s+\d+\s*$", re.IGNORECASE),
    re.compile(
        r"^\s*Big\s+Data\s+Cogn\.\s+Comput\.\s+\d{4},\s*\d+,\s*\d+\s+\d+\s+of\s+\d+\s*$",
        re.IGNORECASE,
    ),
)

DOI_FOOTER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^\s*https?://doi\.org/\S+\s*$", re.IGNORECASE),
    re.compile(r"^\s*doi:\s*10\.\d{4,9}/\S+\s*$", re.IGNORECASE),
)

MDPI_STRAY_PATTERN = re.compile(r"%MDPI[^\n]*", re.IGNORECASE)

SIDEBAR_LINE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^\s*Academic\s+Editor:", re.IGNORECASE),
    re.compile(r"^\s*Received:\s*\d", re.IGNORECASE),
    re.compile(r"^\s*Revised:\s*\d", re.IGNORECASE),
    re.compile(r"^\s*Accepted:\s*\d", re.IGNORECASE),
    re.compile(r"^\s*Published:\s*\d", re.IGNORECASE),
    re.compile(r"^\s*Copyright:\s*©", re.IGNORECASE),
    re.compile(r"^\s*Licensee\s+MDPI", re.IGNORECASE),
    re.compile(r"^\s*This\s+article\s+is\s+an\s+open\s+access\s+article", re.IGNORECASE),
    re.compile(r"^\s*distributed\s+under\s+the\s+terms\s+and", re.IGNORECASE),
    re.compile(r"^\s*conditions\s+of\s+the\s+Creative\s+Commons", re.IGNORECASE),
    re.compile(r"^\s*Attribution\s*\(CC\s+BY\)\s*license\.?\s*$", re.IGNORECASE),
)


def is_page1_sidebar_bbox(
    page_num: int,
    bbox: tuple[float, float, float, float],
) -> bool:
    """Detect MDPI page-1 left sidebar metadata column by geometry."""
    x0, y0, x1, _y1 = bbox
    return page_num == 1 and x0 < 155 and x1 < 160 and y0 > 580


def is_running_header_or_footer_bbox(
    page_num: int,
    bbox: tuple[float, float, float, float],
    page_height: float,
) -> bool:
    """Detect running header/footer bands by vertical page position."""
    _x0, y0, _x1, y1 = bbox
    if page_num > 1 and y1 < 58:
        return True
    return y0 > page_height - 46


def classify_noise_block(
    page_num: int,
    bbox: tuple[float, float, float, float],
    text: str,
    page_height: float,
) -> str | None:
    """Return noise category if the entire block should be dropped, else None."""
    cleaned = text.strip()
    if not cleaned:
        return "empty"

    if is_page1_sidebar_bbox(page_num, bbox):
        return "page1_sidebar"

    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]

    if all(any(p.match(ln) for p in DOI_FOOTER_PATTERNS) for ln in lines):
        return "doi_footer"

    if all(any(p.match(ln) for p in RUNNING_HEADER_PATTERNS) for ln in lines):
        return "running_header"

    if page_num == 1 and all(any(p.match(ln) for p in SIDEBAR_LINE_PATTERNS) for ln in lines):
        return "page1_sidebar"

    if is_running_header_or_footer_bbox(page_num, bbox, page_height):
        # Double-check against typical header/footer contents to avoid dropping body text.
        joined = " ".join(lines)
        if (
            "doi.org" in joined.lower()
            or "big data cogn. comput." in joined.lower()
            or re.search(r"\b\d+\s+of\s+\d+\b", joined)
        ):
            if "doi.org" in joined.lower():
                return "doi_footer"
            return "running_header"

    return None


def scrub_inline_noise(text: str) -> tuple[str, dict[str, int]]:
    """Strip stray %MDPI notes, inline DOI footers, and running header lines."""
    counts: dict[str, int] = {}

    text, n_mdpi = MDPI_STRAY_PATTERN.subn("", text)
    if n_mdpi:
        counts["stray_mdpi"] = n_mdpi

    kept_lines: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if any(p.match(stripped) for p in DOI_FOOTER_PATTERNS):
            counts["doi_footer"] = counts.get("doi_footer", 0) + 1
            continue
        if any(p.match(stripped) for p in RUNNING_HEADER_PATTERNS):
            counts["running_header"] = counts.get("running_header", 0) + 1
            continue
        kept_lines.append(line)

    return "\n".join(kept_lines), counts
