"""Phase 3 tests for corpus manifest, PDF verification, manual overrides, and claim audit."""

from __future__ import annotations

import hashlib
import json

import pytest

from rag.config import load_settings, resolve_project_path
from rag.corpus.schemas import CorpusManifest


@pytest.fixture(scope="module")
def manifest() -> CorpusManifest:
    settings = load_settings()
    path = settings.paths.corpus_manifest
    assert path.exists(), f"Missing manifest at {path}"
    return CorpusManifest.model_validate(json.loads(path.read_text(encoding="utf-8")))


def test_corpus_has_at_least_20_verified_pdfs(manifest: CorpusManifest) -> None:
    assert manifest.total_verified_pdfs >= 20
    assert len(manifest.documents) == manifest.total_verified_pdfs
    assert any(d.is_seed for d in manifest.documents)


def test_every_manifest_pdf_is_real_and_matches_sha256(manifest: CorpusManifest) -> None:
    for doc in manifest.documents:
        path = resolve_project_path(doc.local_path)
        assert path.exists(), f"Missing PDF on disk: {path}"
        assert path.read_bytes()[:5] == b"%PDF-", f"Invalid PDF header: {path}"
        assert doc.page_count > 0
        assert doc.verified_pdf is True
        assert doc.title_match is True
        assert doc.author_match is True
        actual_sha = hashlib.sha256(path.read_bytes()).hexdigest()
        assert actual_sha == doc.sha256, f"SHA-256 mismatch for {doc.doc_id}"


def test_manual_overrides_marked_and_preserve_raw( ) -> None:
    settings = load_settings()
    overrides_path = settings.paths.extracted_dir / "manual_overrides.json"
    assert overrides_path.exists()
    data = json.loads(overrides_path.read_text(encoding="utf-8"))
    overrides = data["overrides"]
    assert len(overrides) == 10

    target_ids = {o["target_id"] for o in overrides}
    for eq_id in ("eq_3", "eq_5", "eq_6", "eq_8", "eq_10", "table_3"):
        assert eq_id in target_ids
    for entry in overrides:
        assert entry["source"] == "manual_transcription"
        assert entry["verified_by_user"] is False


def test_claim_audit_covers_refs_4_10_12_53(manifest: CorpusManifest) -> None:
    by_ref = {c.ref_number: c for c in manifest.claim_audit}
    assert {4, 10, 12, 31, 53}.issubset(by_ref.keys())
    for ref_num, entry in by_ref.items():
        assert entry.verdict in {"supported", "unsupported", "unverifiable"}
        assert entry.seed_claim_quote.strip()
        assert entry.seed_pages, f"Missing seed pages for ref [{ref_num}]"
        assert entry.evidence.strip()


def test_tracked_data_files_have_no_machine_specific_absolute_paths() -> None:
    import re
    import subprocess

    settings = load_settings()
    root = settings.paths.corpus_manifest.parent.parent
    out = subprocess.check_output(
        ["git", "ls-files", "data/"],
        cwd=root,
        text=True,
    )
    abs_pattern = re.compile(r'([A-Za-z]:\\\\[A-Za-z0-9_.-]{2,}\\\\|/(?:Users|home|root)/)')
    offenders: list[str] = []
    for rel in out.splitlines():
        p = root / rel
        exts = {".json", ".jsonl", ".yaml", ".yml", ".txt", ".md"}
        if not p.is_file() or p.suffix.lower() not in exts:
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        if abs_pattern.search(text):
            offenders.append(rel)
    assert not offenders, f"Tracked data files contain machine-specific absolute paths: {offenders}"
