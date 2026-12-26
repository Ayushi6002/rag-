"""Tests for the draft dev-question set (eval/dev_questions_20.jsonl).

The dev questions are a drafting aid for tuning and are NOT verified: every row
must carry ``verified: false`` and a source page plus a short passage that
appears verbatim (after whitespace/ligature normalisation) on that page of the
raw PDF. The frozen 48-question held-out set is never modified here.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pymupdf
import pytest

from rag.config import PROJECT_ROOT, load_settings
from rag.corpus.schemas import CorpusManifest

DEV_QUESTIONS_PATH = PROJECT_ROOT / "eval" / "dev_questions_20.jsonl"

_LIGATURES = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\ufb05": "ft",
    "\ufb06": "st",
}


def _norm(text: str) -> str:
    for lig, plain in _LIGATURES.items():
        text = text.replace(lig, plain)
    for dash in ("\u2010", "\u2011", "\u2012", "\u2013", "\u2014", "\u2212"):
        text = text.replace(dash, "-")
    return re.sub(r"\s+", " ", text).strip()


def _load_rows() -> list[dict]:
    assert DEV_QUESTIONS_PATH.exists(), f"Missing {DEV_QUESTIONS_PATH}"
    return [
        json.loads(line)
        for line in DEV_QUESTIONS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_dev_questions_shape_and_unverified_flag() -> None:
    rows = _load_rows()
    assert len(rows) == 20
    ids = [r["id"] for r in rows]
    assert len(set(ids)) == 20
    assert all(i.startswith("dev_") for i in ids)

    categories = {r["category"] for r in rows}
    # Must cover multi-document and ambiguous drafts in addition to simple lookups.
    assert {"multi_document", "multi_page", "ambiguous", "unanswerable"} <= categories
    assert sum(r["category"] == "multi_document" for r in rows) >= 2
    assert sum(r["category"] == "ambiguous" for r in rows) >= 2

    for row in rows:
        assert row["query"].strip()
        assert row["expected_answer"].strip()
        assert row["verified"] is False, f"{row['id']} must stay unverified until checked"
        assert isinstance(row["should_abstain"], bool)
        assert isinstance(row["accept_abstain_or_clarify"], bool)
        if row["should_abstain"]:
            assert row["expected_sources"] == []
        else:
            assert row["expected_sources"], f"{row['id']} needs expected_sources"
            assert row["pdf_page"] and row["supporting_passage"]
        for src in row["expected_sources"]:
            assert src["doc_id"] and src["pages"]
            assert all(isinstance(p, int) and p >= 1 for p in src["pages"])


def test_dev_questions_use_known_docs_and_avoid_frozen_ids() -> None:
    settings = load_settings()
    manifest = CorpusManifest.model_validate(
        json.loads(settings.paths.corpus_manifest.read_text(encoding="utf-8"))
    )
    known_doc_ids = {d.doc_id for d in manifest.documents}
    frozen = [
        json.loads(line)
        for line in (PROJECT_ROOT / "eval" / "phase9_questions_48.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    frozen_ids = {r["id"] for r in frozen}
    frozen_queries = {r["query"].strip().lower() for r in frozen}

    for row in _load_rows():
        assert row["id"] not in frozen_ids
        assert row["query"].strip().lower() not in frozen_queries
        for src in row["expected_sources"]:
            assert src["doc_id"] in known_doc_ids


def test_dev_question_passages_match_raw_pdf_pages() -> None:
    """Every evidence passage must occur on the stated page of the raw PDF."""
    path_to_doc = {
        d.doc_id: d
        for d in CorpusManifest.model_validate(
            json.loads(load_settings().paths.corpus_manifest.read_text(encoding="utf-8"))
        ).documents
    }
    cache: dict[str, pymupdf.Document] = {}
    checked = 0
    for row in _load_rows():
        for ev in row["evidence"]:
            local_path: Path = PROJECT_ROOT / path_to_doc[ev["doc_id"]].local_path
            if local_path.as_posix() not in cache:
                cache[local_path.as_posix()] = pymupdf.open(local_path)
            page_text = _norm(cache[local_path.as_posix()][ev["pdf_page"] - 1].get_text("text"))
            assert ev["passage"] in page_text, (
                f"{row['id']}: passage not found on {ev['doc_id']} p.{ev['pdf_page']}"
            )
            # Row-level summary fields must match the first evidence item.
            checked += 1
        if row["evidence"]:
            first = row["evidence"][0]
            assert row["pdf_page"] == first["pdf_page"]
            assert row["supporting_passage"] == first["passage"]
    assert checked >= 20
    for doc in cache.values():
        doc.close()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
