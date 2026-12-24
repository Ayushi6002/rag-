"""Safe open-access PDF downloader with magic-byte, PyMuPDF, and metadata verification."""

from __future__ import annotations

import hashlib
import re
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pymupdf

from rag.config import to_project_relative
from rag.corpus.schemas import CorpusDocument, DownloadFailure
from rag.logging_utils import get_logger

logger = get_logger("corpus.downloader")

USER_AGENT = "RAG-Research-Corpus-Builder/0.1 (academic open-access verification)"


def compute_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def verify_pdf_file(
    pdf_path: Path,
    expected_title: str,
    expected_authors: list[str],
) -> tuple[bool, int, bool, bool, str]:
    """Verify PDF magic bytes, readability, page count, and title/author presence."""
    if not pdf_path.exists() or pdf_path.stat().st_size < 1024:
        return False, 0, False, False, "file missing or smaller than 1KB"

    header = pdf_path.read_bytes()[:8]
    if not header.startswith(b"%PDF-"):
        return False, 0, False, False, f"invalid PDF magic header: {header!r}"

    try:
        doc = pymupdf.open(str(pdf_path))
    except Exception as exc:  # noqa: BLE001
        return False, 0, False, False, f"PyMuPDF open error: {exc}"

    try:
        page_count = len(doc)
        if page_count <= 0:
            return False, 0, False, False, "PDF has 0 pages"

        # Inspect metadata + first 3 pages (covers cover pages on reports like AI Index).
        front_parts = [str(doc.metadata.get("title", "")), str(doc.metadata.get("author", ""))]
        for i in range(min(3, page_count)):
            front_parts.append(doc[i].get_text("text"))
        front_norm = _normalize(" ".join(front_parts))

        # Title match: check that meaningful words from expected_title appear.
        title_tokens = [
            tok for tok in _normalize(expected_title).split() if len(tok) >= 4
        ]
        matched_title_tokens = sum(1 for tok in title_tokens if tok in front_norm)
        title_ratio = matched_title_tokens / len(title_tokens) if title_tokens else 1.0
        title_match = title_ratio >= 0.6

        # Author match: check surnames/org tokens of expected_authors.
        author_surnames = [
            _normalize(a).split()[-1]
            for a in expected_authors
            if _normalize(a).split()
        ]
        matched_authors = sum(1 for s in author_surnames if s in front_norm)
        author_match = (matched_authors >= 1) if author_surnames else True

        note = (
            f"title_token_hit={matched_title_tokens}/{len(title_tokens)}, "
            f"author_hit={matched_authors}/{len(author_surnames)}"
        )
        return True, page_count, title_match, author_match, note
    finally:
        doc.close()


def download_and_verify(
    *,
    client: httpx.Client,
    raw_dir: Path,
    doc_id: str,
    filename: str,
    title: str,
    authors: list[str],
    year: int | None,
    category: str,
    source_url: str,
    license_label: str,
) -> tuple[CorpusDocument | None, DownloadFailure | None]:
    """Download an open-access PDF without bypassing paywalls and verify integrity."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    dest = raw_dir / filename
    now_iso = datetime.now(UTC).isoformat()

    # Reuse already-downloaded valid file to stay idempotent.
    if dest.exists():
        ok, pages, t_ok, a_ok, note = verify_pdf_file(dest, title, authors)
        if ok and t_ok and a_ok:
            logger.info("Already verified locally: %s (%d pages)", doc_id, pages)
            return (
                CorpusDocument(
                    doc_id=doc_id,
                    filename=filename,
                    local_path=to_project_relative(dest),
                    title=title,
                    authors=authors,
                    year=year,
                    category=category,
                    source_url=source_url,
                    license=license_label,
                    sha256=compute_sha256(dest),
                    size_bytes=dest.stat().st_size,
                    page_count=pages,
                    download_date=now_iso,
                    verified_pdf=True,
                    title_match=t_ok,
                    author_match=a_ok,
                    verification_notes=f"cached; {note}",
                ),
                None,
            )

    try:
        with client.stream(
            "GET",
            source_url,
            follow_redirects=True,
            headers={"User-Agent": USER_AGENT},
        ) as resp:
            if resp.status_code != 200:
                msg = (
                    f"HTTP {resp.status_code} "
                    "(not downloaded; no paywall/access bypass attempted)"
                )
                logger.warning("Failed %s: %s", doc_id, msg)
                return None, DownloadFailure(
                    candidate_id=doc_id,
                    expected_title=title,
                    source_url=source_url,
                    attempted_at=now_iso,
                    reason=msg,
                    http_status=resp.status_code,
                )

            content_type = resp.headers.get("content-type", "").lower()
            tmp_dest = dest.with_suffix(".pdf.part")
            with tmp_dest.open("wb") as f:
                for chunk in resp.iter_bytes(chunk_size=65536):
                    f.write(chunk)

            # Check if response is actually a PDF rather than an HTML login/paywall page.
            ok, pages, t_ok, a_ok, note = verify_pdf_file(tmp_dest, title, authors)
            if not ok:
                tmp_dest.unlink(missing_ok=True)
                msg = f"Not a valid PDF (content-type={content_type!r}): {note}"
                logger.warning("Failed %s: %s", doc_id, msg)
                return None, DownloadFailure(
                    candidate_id=doc_id,
                    expected_title=title,
                    source_url=source_url,
                    attempted_at=now_iso,
                    reason=msg,
                    http_status=200,
                )

            if not (t_ok and a_ok):
                tmp_dest.unlink(missing_ok=True)
                msg = f"Title/author verification mismatch: {note}"
                logger.warning("Failed %s: %s", doc_id, msg)
                return None, DownloadFailure(
                    candidate_id=doc_id,
                    expected_title=title,
                    source_url=source_url,
                    attempted_at=now_iso,
                    reason=msg,
                    http_status=200,
                )

            tmp_dest.replace(dest)
            logger.info(
                "Downloaded & verified %s (%d pages, %d bytes)",
                doc_id,
                pages,
                dest.stat().st_size,
            )
            return (
                CorpusDocument(
                    doc_id=doc_id,
                    filename=filename,
                    local_path=to_project_relative(dest),
                    title=title,
                    authors=authors,
                    year=year,
                    category=category,
                    source_url=source_url,
                    license=license_label,
                    sha256=compute_sha256(dest),
                    size_bytes=dest.stat().st_size,
                    page_count=pages,
                    download_date=now_iso,
                    verified_pdf=True,
                    title_match=t_ok,
                    author_match=a_ok,
                    verification_notes=note,
                ),
                None,
            )
    except Exception as exc:  # noqa: BLE001
        if dest.with_suffix(".pdf.part").exists():
            dest.with_suffix(".pdf.part").unlink(missing_ok=True)
        logger.warning("Error downloading %s: %s", doc_id, exc)
        return None, DownloadFailure(
            candidate_id=doc_id,
            expected_title=title,
            source_url=source_url,
            attempted_at=now_iso,
            reason=str(exc),
        )
