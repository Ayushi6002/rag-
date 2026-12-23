"""Phase 2 tests for seed PDF extraction, table accuracy, noise removal, and section order."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rag.config import load_settings
from rag.extraction.schemas import ExtractedDocument
from rag.extraction.seed_audit import run_seed_extraction_and_audit


@pytest.fixture(scope="module")
def seed_doc() -> ExtractedDocument:
    settings = load_settings()
    json_path = settings.paths.extracted_dir / "gen_ai_as_a_general_purpose_technology.json"
    if not json_path.exists():
        doc, _, _ = run_seed_extraction_and_audit()
        return doc
    return ExtractedDocument.model_validate(json.loads(Path(json_path).read_text(encoding="utf-8")))


def test_table_count_and_numbers_1_to_11(seed_doc: ExtractedDocument) -> None:
    assert len(seed_doc.tables) == 11
    assert [t.table_number for t in seed_doc.tables] == list(range(1, 12))


def test_table_10_values_and_logistics_managers_di(seed_doc: ExtractedDocument) -> None:
    table_10 = next(t for t in seed_doc.tables if t.table_number == 10)
    assert table_10.page == 19
    assert len(table_10.headers) == 4
    assert len(table_10.rows) == 8

    rows_by_occ = {r[0]: r for r in table_10.rows}
    assert rows_by_occ["Logistics managers"] == ["Logistics managers", "95", "60", "0.77"]
    assert rows_by_occ["Software developers"] == ["Software developers", "25", "65", "0.44"]
    assert rows_by_occ["Clerical support workers"] == [
        "Clerical support workers",
        "85",
        "50",
        "0.71",
    ]
    assert rows_by_occ["Bus/truck mechanics"] == ["Bus/truck mechanics", "0", "10", "0.06"]


def test_noise_removed_from_body_blocks(seed_doc: ExtractedDocument) -> None:
    forbidden_substrings = [
        "https://doi.org/10.3390/bdcc10030069",
        "Big Data Cogn. Comput. 2026, 10, 69",
        "Academic Editor: Giuseppe Ciaburro",
        "Licensee MDPI, Basel, Switzerland.",
        "%MDPI",
    ]
    for block in seed_doc.blocks:
        for bad in forbidden_substrings:
            assert bad.lower() not in block.text.lower(), (
                f"Noise '{bad}' leaked into block {block.block_id} (p.{block.page})"
            )


def test_section_order_and_references_separated(seed_doc: ExtractedDocument) -> None:
    top_headings = [
        b.text for b in seed_doc.blocks if b.block_type == "heading" and b.heading_level == 1
    ]
    expected_prefix = [
        "Abstract",
        "1. Introduction",
        "2. Foundations of Generative AI",
        "3. Use Cases Across Sectors",
        "4. Labor Disruption and Exposure",
        "5. Empirical Evaluation of Disruption to 2030",
        "6. Discussion and Implications",
        "7. Conclusions",
    ]
    assert top_headings == expected_prefix

    # Ensure pages across sequential blocks are monotonically non-decreasing.
    pages = [b.page for b in seed_doc.blocks]
    assert pages == sorted(pages)

    # References must be stored separately from body blocks.
    assert len(seed_doc.references) >= 50
    assert all(b.section != "References" for b in seed_doc.blocks)


def test_audit_notes_separate_and_flag_table10_eq7(seed_doc: ExtractedDocument) -> None:
    note_ids = {n.note_id for n in seed_doc.audit_notes}
    assert "audit_table10_eq7_inconsistency" in note_ids
    assert any(n.category == "equation_garbled" and n.page == 9 for n in seed_doc.audit_notes)
    # Audit note must record missing inputs rather than altering Table 10's printed DI.
    t10_note = next(
        n for n in seed_doc.audit_notes if n.note_id == "audit_table10_eq7_inconsistency"
    )
    assert "S_{j,2030}" in str(t10_note.details.get("missing_inputs"))
    assert "C_j" in str(t10_note.details.get("missing_inputs"))
