"""Phase 4 tests for corpus extraction, two-column ordering, and token-bounded chunking."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from transformers import AutoTokenizer

from rag.chunking.chunker import _merge_tiny_chunks, chunk_document, normalize_searchable_text
from rag.chunking.schemas import Chunk, ChunkingReport
from rag.config import ChunkingConfig, load_settings
from rag.extraction.general_extractor import (
    _is_footnote_block,
    _is_junk_table,
    _is_likely_heading,
    sort_blocks_reading_order,
)
from rag.extraction.schemas import ExtractedDocument, ExtractedTable, TypedBlock


@pytest.fixture(scope="module")
def bge_tokenizer() -> Any:
    settings = load_settings()
    return AutoTokenizer.from_pretrained(settings.models.embedding_model)


@pytest.fixture(scope="module")
def all_chunks() -> list[Chunk]:
    settings = load_settings()
    chunks_path = settings.paths.chunks_dir / "chunks.jsonl"
    assert chunks_path.exists(), f"Missing {chunks_path}; run Phase 4 pipeline first."
    rows = [
        Chunk.model_validate(json.loads(line))
        for line in chunks_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return rows


@pytest.fixture(scope="module")
def chunking_report() -> ChunkingReport:
    settings = load_settings()
    rep_path = settings.paths.chunks_dir / "chunking_report.json"
    assert rep_path.exists()
    return ChunkingReport.model_validate(json.loads(rep_path.read_text(encoding="utf-8")))


def test_zero_oversized_chunks_under_420_tokens(
    all_chunks: list[Chunk], chunking_report: ChunkingReport
) -> None:
    assert chunking_report.oversized_count == 0
    for ch in all_chunks:
        assert ch.token_count <= 420, (
            f"Oversized chunk {ch.chunk_id} ({ch.doc_id} p.{ch.page}): {ch.token_count} tokens"
        )
        assert ch.text.strip(), f"Empty chunk text in {ch.chunk_id}"
        assert ch.doc_id and ch.title and ch.section and ch.chunk_id


def test_references_and_audit_notes_excluded(all_chunks: list[Chunk]) -> None:
    for ch in all_chunks:
        assert ch.section.lower() != "references", (
            f"Reference leaked into chunk {ch.chunk_id} ({ch.doc_id})"
        )
        assert "audit_table10_eq7_inconsistency" not in ch.text


def test_two_column_reading_order_synthetic() -> None:
    page_w = 600.0
    # Synthetic two-column page with real prose (>80 chars per block).
    prose_l1 = "LEFT_1 " + "alpha beta gamma delta epsilon zeta eta theta " * 3
    prose_l2 = "LEFT_2 " + "iota kappa lambda mu nu xi omicron pi rho " * 3
    prose_r1 = "RIGHT_1 " + "sigma tau upsilon phi chi psi omega alpha " * 3
    prose_r2 = "RIGHT_2 " + "beta gamma delta epsilon zeta eta theta iota " * 3
    raw = [
        (50.0, 20.0, 550.0, 60.0, "Paper Title", 0, 0),
        (320.0, 100.0, 560.0, 180.0, prose_r1, 1, 0),
        (40.0, 100.0, 280.0, 180.0, prose_l1, 2, 0),
        (320.0, 200.0, 560.0, 280.0, prose_r2, 3, 0),
        (40.0, 200.0, 280.0, 280.0, prose_l2, 4, 0),
        (50.0, 720.0, 550.0, 750.0, "Footer Note", 5, 0),
    ]
    ordered, is_two_col = sort_blocks_reading_order(raw, page_w)
    assert is_two_col is True
    texts = [str(b[4]) for b in ordered]
    assert texts == ["Paper Title", prose_l1, prose_l2, prose_r1, prose_r2, "Footer Note"]


def test_single_column_with_short_corner_labels_not_two_column() -> None:
    page_w = 600.0
    raw = [
        (40.0, 20.0, 180.0, 40.0, "Chapter 2", 0, 0),
        (450.0, 20.0, 560.0, 40.0, "AI Index 2025", 1, 0),
        (40.0, 120.0, 560.0, 200.0, "Full width body paragraph " * 10, 2, 0),
        (40.0, 740.0, 140.0, 760.0, "Table of Contents", 3, 0),
        (500.0, 740.0, 560.0, 760.0, "219", 4, 0),
    ]
    _, is_two_col = sort_blocks_reading_order(raw, page_w)
    assert is_two_col is False


def test_mixed_line_per_block_two_column_with_full_width_chart() -> None:
    page_w = 600.0
    raw = [
        (40.0, 100.0, 280.0, 114.0, "LEFT_LINE_1 about generative AI adoption", 0, 0),
        (320.0, 100.0, 560.0, 114.0, "RIGHT_LINE_1 which is shown in Figure 4.4.1", 1, 0),
        (40.0, 118.0, 280.0, 132.0, "LEFT_LINE_2 lower than the percentage using AI", 2, 0),
        (320.0, 118.0, 560.0, 132.0, "RIGHT_LINE_2 contracted from 22 to 7 points", 3, 0),
        (40.0, 220.0, 560.0, 240.0, "FULL_WIDTH_CHART_CAPTION Figure 4.4.7", 4, 0),
    ]
    ordered, is_two_col = sort_blocks_reading_order(raw, page_w)
    assert is_two_col is True
    texts = [str(b[4]) for b in ordered]
    assert texts == [
        "LEFT_LINE_1 about generative AI adoption",
        "LEFT_LINE_2 lower than the percentage using AI",
        "RIGHT_LINE_1 which is shown in Figure 4.4.1",
        "RIGHT_LINE_2 contracted from 22 to 7 points",
        "FULL_WIDTH_CHART_CAPTION Figure 4.4.7",
    ]


def test_unicode_nfkc_normalizes_ligatures_and_preserves_math() -> None:
    sample = "The ﬁrst ﬂow uses ∑ x_i ≥ 0, α + β − δ, x ∈ ℝ, and ∏ p_i ≤ 1."
    norm = normalize_searchable_text(sample)
    assert "first" in norm
    assert "flow" in norm
    assert "ﬁ" not in norm and "ﬂ" not in norm
    for sym in ("∑", "∏", "≥", "≤", "∈", "−", "α", "β", "δ"):
        assert sym in norm, f"Math symbol {sym!r} was damaged by NFKC"


def test_appendix_heading_detected_after_acknowledgements() -> None:
    assert _is_likely_heading("H Results on All Tasks for All Model Sizes") == 1
    assert _is_likely_heading("Appendix A: Additional Results") == 1
    assert _is_likely_heading("B.2 Hyperparameters") == 2
    assert _is_likely_heading("A study showed that AI adoption grew rapidly across firms") is None


def test_footnote_detection_separates_author_notes() -> None:
    assert _is_footnote_block(
        "∗Jean Pouget-Abadie is visiting Université de Montréal from Ecole Polytechnique.",
        y0=660.0,
        page_h=792.0,
    )
    assert not _is_footnote_block(
        "Generative models have transformed natural language processing.",
        y0=200.0,
        page_h=792.0,
    )


def test_tiny_chunk_merging_stays_within_420_tokens(bge_tokenizer: Any) -> None:
    c1 = Chunk(
        chunk_id="id1",
        doc_id="d1",
        title="Doc",
        year=2025,
        section="1. Intro",
        page=1,
        end_page=1,
        chunk_type="text",
        chunk_index=1,
        token_count=35,
        text="Short paragraph one with some content.",
        prefixed_text="[Doc (2025) | 1. Intro]\nShort paragraph one with some content.",
    )
    c2 = Chunk(
        chunk_id="id2",
        doc_id="d1",
        title="Doc",
        year=2025,
        section="1. Intro",
        page=1,
        end_page=2,
        chunk_type="text",
        chunk_index=2,
        token_count=40,
        text="Short paragraph two continuing the same section.",
        prefixed_text="[Doc (2025) | 1. Intro]\nShort paragraph two continuing the same section.",
    )
    merged = _merge_tiny_chunks([c1, c2], tokenizer=bge_tokenizer, hard_max=420)
    assert len(merged) == 1
    assert merged[0].token_count <= 420
    assert merged[0].end_page == 2
    assert "Short paragraph one" in merged[0].text
    assert "Short paragraph two" in merged[0].text


def test_non_seed_tables_extracted_in_corpus(all_chunks: list[Chunk]) -> None:
    if load_settings().corpus.seed_only:
        pytest.skip("Single-document mode (corpus.seed_only=True)")
    non_seed_table_chunks = [
        c
        for c in all_chunks
        if c.chunk_type == "table" and c.doc_id != "gen_ai_as_a_general_purpose_technology"
    ]
    assert len(non_seed_table_chunks) > 0, "Expected non-seed table chunks to be extracted"


def test_junk_table_detector_catches_chart_labels() -> None:
    rows = [
        ["", "", "Portuga", "", "l %", "", ""],
        ["6", "20 %", "%", "", "", "11", "%"],
    ]
    is_junk, reason = _is_junk_table(rows, "Table (p.393)")
    assert is_junk is True
    assert reason


def test_perez_excludes_references_and_keeps_appendices(all_chunks: list[Chunk]) -> None:
    if load_settings().corpus.seed_only:
        pytest.skip("Single-document mode (corpus.seed_only=True)")
    perez = [c for c in all_chunks if c.doc_id == "perez_2022_ignore_previous_prompt"]
    assert perez, "Missing Perez 2022 chunks"
    assert all("Abubakar Abid, Maheen Farooqi" not in c.text for c in perez)
    assert all("References [1]" not in c.text for c in perez)
    # Appendices after References (pages > 8) must still be present.
    assert any(c.page >= 10 for c in perez)


def test_all_11_seed_tables_and_table_10_logistics_managers(all_chunks: list[Chunk]) -> None:
    seed_tables = {
        c.table_id
        for c in all_chunks
        if c.doc_id == "gen_ai_as_a_general_purpose_technology" and c.chunk_type == "table"
    }
    assert seed_tables == {f"table_{i}" for i in range(1, 12)}
    t10 = [
        c
        for c in all_chunks
        if c.doc_id == "gen_ai_as_a_general_purpose_technology" and c.table_id == "table_10"
    ]
    assert t10
    combined = "\n".join(c.text for c in t10)
    assert "Logistics managers" in combined and "0.77" in combined


def test_large_table_splits_by_rows_and_repeats_header(bge_tokenizer: Any) -> None:
    big_rows = [
        [f"Occupation_{i}", f"Description text about role {i} " * 4, "0.55"] for i in range(25)
    ]
    tbl = ExtractedTable(
        table_id="table_big",
        table_number=99,
        caption="Table 99. Synthetic large table.",
        page=1,
        headers=["Occupation", "Description", "Score"],
        rows=big_rows,
    )
    doc = ExtractedDocument(
        doc_id="synthetic_tbl",
        title="Synthetic Table Test",
        source_path="synthetic.pdf",
        source_filename="synthetic.pdf",
        sha256="abc",
        page_count=1,
        blocks=[
            TypedBlock(
                block_id="b1",
                block_type="table",
                section="1. Data",
                page=1,
                text=tbl.caption,
                table=tbl,
            )
        ],
        tables=[tbl],
    )
    chunks = chunk_document(doc, tokenizer=bge_tokenizer, config=ChunkingConfig(), year=2026)
    assert len(chunks) >= 2
    for idx, ch in enumerate(chunks, 1):
        assert ch.token_count <= 420
        assert "Table 99. Synthetic large table." in ch.text
        assert "| Occupation | Description | Score |" in ch.text
        assert ch.table_part == idx
        assert ch.table_total_parts == len(chunks)


def test_chunk_ids_deterministic_and_unverified_overrides_not_applied(
    bge_tokenizer: Any,
) -> None:
    settings = load_settings()
    seed_json = settings.paths.extracted_dir / "gen_ai_as_a_general_purpose_technology.json"
    seed_doc = ExtractedDocument.model_validate(json.loads(seed_json.read_text(encoding="utf-8")))
    overrides = json.loads(
        (settings.paths.extracted_dir / "manual_overrides.json").read_text(encoding="utf-8")
    )

    run1 = chunk_document(
        seed_doc,
        tokenizer=bge_tokenizer,
        config=settings.chunking,
        year=2026,
        manual_overrides=overrides,
    )
    run2 = chunk_document(
        seed_doc,
        tokenizer=bge_tokenizer,
        config=settings.chunking,
        year=2026,
        manual_overrides=overrides,
    )
    assert [c.chunk_id for c in run1] == [c.chunk_id for c in run2]
    # Because all manual overrides currently have verified_by_user=false, none may be applied.
    assert all(not c.manual_override_applied for c in run1)
    assert any(c.has_unverified_formula for c in run1)


def test_two_column_papers_detected_in_extraction_report() -> None:
    settings = load_settings()
    if settings.corpus.seed_only:
        pytest.skip("Single-document mode (corpus.seed_only=True)")
    rep_path = settings.paths.extracted_dir / "corpus_extraction_report.json"
    reps = json.loads(Path(rep_path).read_text(encoding="utf-8"))
    by_id = {r["doc_id"]: r for r in reps}
    # Lewis 2020 RAG & Karpukhin 2020 DPR / Goodfellow 2014 GANs are classic two-column papers.
    assert any(
        by_id.get(did, {}).get("two_column_pages", 0) > 0
        for did in ("lewis_2020_rag", "karpukhin_2020_dpr", "goodfellow_2014_gans")
    )


def test_single_doc_chunks_only_contain_seed_doc_id(all_chunks: list[Chunk]) -> None:
    settings = load_settings()
    if not settings.corpus.seed_only:
        pytest.skip("Full-corpus mode (corpus.seed_only=False)")
    assert len(all_chunks) > 0
    assert {c.doc_id for c in all_chunks} == {settings.corpus.seed_doc_id}
