"""Pydantic schemas for corpus manifest, download failures, and claim audit."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class CorpusDocument(BaseModel):
    """Metadata and verification record for a single PDF in the corpus."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str
    filename: str
    local_path: str
    title: str
    authors: list[str]
    year: int | None = None
    category: str
    source_url: str
    license: str = "Not stated"
    sha256: str
    size_bytes: int
    page_count: int
    download_date: str
    is_seed: bool = False
    verified_pdf: bool = True
    title_match: bool = True
    author_match: bool = True
    verification_notes: str = ""


class DownloadFailure(BaseModel):
    """Logged download or verification failure (never silently dropped or bypassed)."""

    model_config = ConfigDict(extra="forbid")

    candidate_id: str
    expected_title: str
    source_url: str
    attempted_at: str
    reason: str
    http_status: int | None = None
    replacement_id: str | None = None


class ClaimAuditEntry(BaseModel):
    """Independent audit comparing a seed paper claim against its cited reference."""

    model_config = ConfigDict(extra="forbid")

    ref_number: int
    seed_claim_quote: str
    seed_pages: list[int]
    cited_reference_text: str
    cited_source_actual_topic: str
    verdict: Literal["supported", "unsupported", "unverifiable"]
    evidence: str
    suggested_better_source: str | None = None
    in_corpus_doc_id: str | None = None


class CorpusManifest(BaseModel):
    """Complete corpus manifest including verified PDFs, failures, and claim audit."""

    model_config = ConfigDict(extra="forbid")

    generated_at: str
    total_verified_pdfs: int
    documents: list[CorpusDocument] = Field(default_factory=list)
    failures: list[DownloadFailure] = Field(default_factory=list)
    claim_audit: list[ClaimAuditEntry] = Field(default_factory=list)
