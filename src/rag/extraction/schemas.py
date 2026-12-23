"""Pydantic schemas for structured PDF extraction and separate audit notes."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

BlockType = Literal["heading", "paragraph", "table", "equation", "caption"]


class ExtractedTable(BaseModel):
    """Structured representation of a table as printed in the source PDF."""

    model_config = ConfigDict(extra="forbid")

    table_id: str  # e.g. "table_10"
    table_number: int | None = None
    caption: str = ""
    page: int
    headers: list[str] = Field(default_factory=list)
    rows: list[list[str]] = Field(default_factory=list)
    bbox: tuple[float, float, float, float] | None = None
    extraction_method: str = "pdfplumber"
    is_unreliable: bool = False
    unreliable_reason: str = ""


class ExtractedEquation(BaseModel):
    """Equation block extracted from the PDF, with garble flag if symbols broke."""

    model_config = ConfigDict(extra="forbid")

    equation_id: str  # e.g. "eq_7"
    equation_number: int | None = None
    page: int
    raw_text: str
    is_garbled: bool = False
    garble_reasons: list[str] = Field(default_factory=list)


class TypedBlock(BaseModel):
    """Ordered typed content block within a document section."""

    model_config = ConfigDict(extra="forbid")

    block_id: str
    block_type: BlockType
    section: str
    page: int
    text: str = ""
    heading_level: int | None = None
    table: ExtractedTable | None = None
    equation: ExtractedEquation | None = None


class ExtractedReference(BaseModel):
    """Bibliographic reference kept separate from body text."""

    model_config = ConfigDict(extra="forbid")

    ref_number: int | None = None
    page: int
    text: str


class AuditNote(BaseModel):
    """Auditor finding kept strictly separate from what the paper itself says."""

    model_config = ConfigDict(extra="forbid")

    note_id: str
    category: Literal[
        "table_mismatch",
        "equation_garbled",
        "equation_inconsistency",
        "extraction_limitation",
    ]
    severity: Literal["info", "warning", "error"] = "warning"
    page: int | None = None
    target_id: str | None = None  # e.g. "table_10", "eq_5"
    summary: str
    details: dict[str, object] = Field(default_factory=dict)


class ExtractedDocument(BaseModel):
    """Complete structured extraction output for a single PDF document."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str
    title: str
    authors: list[str] = Field(default_factory=list)
    source_path: str
    source_filename: str
    sha256: str
    page_count: int
    abstract: str = ""
    keywords: list[str] = Field(default_factory=list)
    blocks: list[TypedBlock] = Field(default_factory=list)
    tables: list[ExtractedTable] = Field(default_factory=list)
    equations: list[ExtractedEquation] = Field(default_factory=list)
    references: list[ExtractedReference] = Field(default_factory=list)
    footnotes: list[str] = Field(default_factory=list)
    audit_notes: list[AuditNote] = Field(default_factory=list)
    removed_noise_counts: dict[str, int] = Field(default_factory=dict)
