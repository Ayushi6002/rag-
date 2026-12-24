"""Phase 4 runner: register manual PDFs, extract entire corpus, and run chunking."""

from __future__ import annotations

import json
import random
import statistics
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

from rag.chunking.chunker import chunk_document
from rag.chunking.schemas import Chunk, ChunkingReport
from rag.config import load_settings
from rag.corpus.downloader import compute_sha256, verify_pdf_file
from rag.corpus.schemas import CorpusDocument, CorpusManifest
from rag.extraction.general_extractor import extract_general_pdf
from rag.extraction.pdf_extractor import make_doc_id
from rag.extraction.schemas import ExtractedDocument
from rag.extraction.seed_audit import run_seed_extraction_and_audit
from rag.logging_utils import get_logger

logger = get_logger("chunking.pipeline")


def register_manual_pdfs(manifest: CorpusManifest, raw_dir: Path) -> list[CorpusDocument]:
    """Register any PDFs manually dropped into data/raw/ using the same checks."""
    known_filenames = {d.filename for d in manifest.documents}
    added: list[CorpusDocument] = []
    now_iso = datetime.now(UTC).isoformat()

    for pdf_path in sorted(raw_dir.glob("*.pdf")):
        if pdf_path.name in known_filenames:
            continue
        doc_id = make_doc_id(pdf_path)
        title_guess = pdf_path.stem.replace("_", " ").replace("-", " ")
        ok, pages, t_ok, a_ok, note = verify_pdf_file(pdf_path, title_guess, [])
        if not ok:
            logger.warning(
                "Manual PDF failed verification and was skipped: %s (%s)", pdf_path, note
            )
            continue
        entry = CorpusDocument(
            doc_id=doc_id,
            filename=pdf_path.name,
            local_path=str(pdf_path.resolve()),
            title=title_guess,
            authors=[],
            year=None,
            category="manual_added",
            source_url=f"local://data/raw/{pdf_path.name}",
            license="Not stated (manual addition)",
            sha256=compute_sha256(pdf_path),
            size_bytes=pdf_path.stat().st_size,
            page_count=pages,
            download_date=now_iso,
            is_seed=False,
            verified_pdf=ok,
            title_match=t_ok,
            author_match=a_ok,
            verification_notes=f"manual_registration; {note}",
        )
        manifest.documents.append(entry)
        added.append(entry)
        logger.info("Registered manual PDF: %s (%d pages)", doc_id, pages)

    if added:
        manifest.total_verified_pdfs = len(manifest.documents)
    return added


def run_phase4_pipeline() -> tuple[ChunkingReport, list[dict[str, object]], list[Chunk]]:
    """Extract all manifest documents and chunk them using the real BGE tokenizer."""
    settings = load_settings()
    manifest_path = settings.paths.corpus_manifest
    manifest = CorpusManifest.model_validate(json.loads(manifest_path.read_text(encoding="utf-8")))

    added = register_manual_pdfs(manifest, settings.paths.raw_dir)
    if added:
        manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    extracted_dir = settings.paths.extracted_dir
    extracted_dir.mkdir(parents=True, exist_ok=True)

    # Load manual overrides for seed (only applied where verified_by_user == true).
    overrides_path = extracted_dir / "manual_overrides.json"
    manual_overrides: dict[str, Any] | None = None
    if overrides_path.exists():
        manual_overrides = json.loads(overrides_path.read_text(encoding="utf-8"))

    # Load real embedding model tokenizer for exact <= 420-token counting.
    logger.info("Loading tokenizer: %s", settings.models.embedding_model)
    tokenizer = AutoTokenizer.from_pretrained(settings.models.embedding_model)

    extraction_reports: list[dict[str, object]] = []
    all_chunks: list[Chunk] = []
    chunks_per_doc: dict[str, int] = {}

    target_docs = (
        [d for d in manifest.documents if d.doc_id == settings.corpus.seed_doc_id]
        if settings.corpus.seed_only
        else manifest.documents
    )

    for doc_meta in target_docs:
        json_path = extracted_dir / f"{doc_meta.doc_id}.json"

        try:
            if doc_meta.is_seed:
                if not json_path.exists():
                    extracted, _, _ = run_seed_extraction_and_audit()
                else:
                    extracted = ExtractedDocument.model_validate(
                        json.loads(json_path.read_text(encoding="utf-8"))
                    )
                ext_stats: dict[str, object] = {
                    "doc_id": doc_meta.doc_id,
                    "page_count": extracted.page_count,
                    "block_count": len(extracted.blocks),
                    "table_count": len(extracted.tables),
                    "unreliable_table_count": 0,
                    "footnotes_count": len(extracted.footnotes),
                    "figure_label_noise_removed": 0,
                    "reference_blocks": len(extracted.references),
                    "two_column_pages": 0,
                    "empty_pages": [],
                    "scanned_or_image_heavy_pages": [],
                    "garbled_pages": sorted(
                        {
                            n.page
                            for n in extracted.audit_notes
                            if n.category == "equation_garbled" and n.page is not None
                        }
                    ),
                    "status": "ok (seed extractor)",
                }
                doc_overrides = manual_overrides
            else:
                extracted, ext_stats = extract_general_pdf(
                    pdf_path=Path(doc_meta.local_path),
                    doc_id=doc_meta.doc_id,
                    title=doc_meta.title,
                    authors=doc_meta.authors,
                )
                json_path.write_text(extracted.model_dump_json(indent=2), encoding="utf-8")
                doc_overrides = None

            extraction_reports.append(ext_stats)

            doc_chunks = chunk_document(
                extracted,
                tokenizer=tokenizer,
                config=settings.chunking,
                year=doc_meta.year,
                manual_overrides=doc_overrides,
            )
            chunks_per_doc[doc_meta.doc_id] = len(doc_chunks)
            all_chunks.extend(doc_chunks)
            logger.info("Chunked %s -> %d chunks", doc_meta.doc_id, len(doc_chunks))
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed extracting/chunking %s: %s", doc_meta.doc_id, exc)
            extraction_reports.append(
                {"doc_id": doc_meta.doc_id, "status": "error", "error": str(exc)}
            )

    # Write extraction report.
    ext_report_path = extracted_dir / "corpus_extraction_report.json"
    ext_report_path.write_text(
        json.dumps(extraction_reports, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Write chunks.jsonl.
    chunks_dir = settings.paths.chunks_dir
    chunks_dir.mkdir(parents=True, exist_ok=True)
    chunks_path = chunks_dir / "chunks.jsonl"
    with chunks_path.open("w", encoding="utf-8") as f:
        for ch in all_chunks:
            f.write(ch.model_dump_json() + "\n")

    token_counts = [c.token_count for c in all_chunks]
    oversized = sum(1 for c in all_chunks if c.token_count > settings.chunking.hard_max_tokens)
    ai_index_count = chunks_per_doc.get("stanford_ai_index_2025", 0)
    ai_index_share = (ai_index_count / len(all_chunks) * 100.0) if all_chunks else 0.0
    table_chunks = [c for c in all_chunks if c.chunk_type == "table"]
    split_tables = [c for c in table_chunks if (c.table_total_parts or 1) > 1]
    unverified_formula_chunks = [c for c in all_chunks if c.has_unverified_formula]

    report = ChunkingReport(
        total_chunks=len(all_chunks),
        total_documents=len(chunks_per_doc),
        tokenizer_model=settings.models.embedding_model,
        target_min_tokens=settings.chunking.target_min_tokens,
        target_max_tokens=settings.chunking.target_max_tokens,
        hard_max_tokens=settings.chunking.hard_max_tokens,
        overlap_ratio=settings.chunking.overlap_ratio,
        token_min=min(token_counts) if token_counts else 0,
        token_median=float(statistics.median(token_counts)) if token_counts else 0.0,
        token_max=max(token_counts) if token_counts else 0,
        oversized_count=oversized,
        chunks_per_document=chunks_per_doc,
        ai_index_chunk_count=ai_index_count,
        ai_index_share_pct=round(ai_index_share, 2),
        table_chunks_count=len(table_chunks),
        split_table_chunks_count=len(split_tables),
        unverified_formula_chunks_count=len(unverified_formula_chunks),
    )

    report_path = chunks_dir / "chunking_report.json"
    report_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return report, extraction_reports, all_chunks


if __name__ == "__main__":
    rep, ext_reps, chunks = run_phase4_pipeline()
    print("\n=== EXTRACTION QUALITY SUMMARY ===")
    for r in ext_reps:
        empty = r.get("empty_pages", [])
        scanned = r.get("scanned_or_image_heavy_pages", [])
        garbled = r.get("garbled_pages", [])
        two_col = r.get("two_column_pages", 0)
        tbl_cnt = r.get("table_count", 0)
        unrel_tbl = r.get("unreliable_table_count", 0)
        fn_cnt = r.get("footnotes_count", 0)
        fig_cnt = r.get("figure_label_noise_removed", 0)
        print(
            f"  {r['doc_id']}: pages={r.get('page_count')} 2col={two_col} "
            f"tables={tbl_cnt} (unrel={unrel_tbl}) fn={fn_cnt} fig_noise={fig_cnt} "
            f"empty={len(empty) if isinstance(empty, list) else 0} "
            f"scanned={len(scanned) if isinstance(scanned, list) else 0} "
            f"garbled={len(garbled) if isinstance(garbled, list) else 0}"
        )

    tiny_count = sum(1 for c in chunks if c.token_count < 80)
    print("\n=== CHUNKING REPORT ===")
    print(f"Total chunks: {rep.total_chunks} across {rep.total_documents} docs")
    print(
        f"Tokens (min / median / max): {rep.token_min} / {rep.token_median:.1f} / {rep.token_max}"
    )
    print(f"Oversized (> {rep.hard_max_tokens} tokens): {rep.oversized_count}")
    print(f"Tiny chunks (< 80 tokens, after merge): {tiny_count}")
    print(
        f"Stanford AI Index share: {rep.ai_index_chunk_count} / {rep.total_chunks} "
        f"({rep.ai_index_share_pct:.2f}%)"
    )
    print(
        f"Table chunks: {rep.table_chunks_count} (split: {rep.split_table_chunks_count}) | "
        f"Unverified-formula flagged: {rep.unverified_formula_chunks_count}"
    )
    print("\n=== CHUNKS PER DOCUMENT ===")
    for did, cnt in sorted(rep.chunks_per_document.items(), key=lambda x: -x[1]):
        print(f"  {did}: {cnt}")

    print("\n=== 10 RANDOM CHUNKS (3 AI INDEX, 2 TABLES, 5 OTHER DOCS) ===")
    rng = random.Random(2026)
    ai_chunks = [
        c for c in chunks if c.doc_id == "stanford_ai_index_2025" and c.chunk_type == "text"
    ]
    tbl_chunks = [c for c in chunks if c.chunk_type == "table"]
    other_by_doc: dict[str, list[Chunk]] = {}
    for ch in chunks:
        if ch.doc_id != "stanford_ai_index_2025" and ch.chunk_type == "text":
            other_by_doc.setdefault(ch.doc_id, []).append(ch)

    selected: list[tuple[str, Chunk]] = []
    for c in rng.sample(ai_chunks, k=min(3, len(ai_chunks))):
        selected.append(("AI_INDEX", c))
    for c in rng.sample(tbl_chunks, k=min(2, len(tbl_chunks))):
        selected.append(("TABLE", c))
    for did in rng.sample(sorted(other_by_doc.keys()), k=min(5, len(other_by_doc))):
        selected.append(("OTHER", rng.choice(other_by_doc[did])))

    for i, (tag, ch) in enumerate(selected, 1):
        print(
            f"\n--- [{tag}] Sample {i}: {ch.doc_id} | p.{ch.page} | "
            f"{ch.token_count} tok | {ch.chunk_type} ---"
        )
        print(f"Section: {ch.section}")
        print(f"chunk_id: {ch.chunk_id}")
        print(ch.text[:280].replace("\n", " "))
