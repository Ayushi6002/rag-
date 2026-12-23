"""Structured PDF extraction package using PyMuPDF and pdfplumber."""

from rag.extraction.pdf_extractor import extract_pdf
from rag.extraction.schemas import (
    AuditNote,
    ExtractedDocument,
    ExtractedEquation,
    ExtractedReference,
    ExtractedTable,
    TypedBlock,
)

__all__ = [
    "AuditNote",
    "ExtractedDocument",
    "ExtractedEquation",
    "ExtractedReference",
    "ExtractedTable",
    "TypedBlock",
    "extract_pdf",
]
