"""Tests for eval provenance metadata, resume invalidation and validation errors."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from rag.config import RetrievalConfig, Settings, load_settings
from rag.eval.run_phase9_eval import (
    build_provenance,
    code_sha256,
    config_version,
    provenance_fingerprint,
    run_phase9_eval,
)
from rag.llm.mock_provider import MockLLMProvider
from rag.llm.schemas import Claim, GeneratedAnswerSchema
from rag.retrieval.retriever import HybridRetriever
from rag.store.qdrant_store import ScoredChunk

_CHUNK = ScoredChunk(
    chunk_id="cid-1",
    doc_id="seed",
    title="Seed Paper",
    year=2026,
    section="S",
    page=11,
    end_page=11,
    chunk_type="text",
    token_count=30,
    text="Generative AI users saved 2.2 hours per week on average.",
    prefixed_text="[Seed Paper (2026) | S]\nGenerative AI users saved 2.2 hours per week.",
    score=0.9,
    rank=1,
    source="reranked",
)


class _BM25:
    def count(self) -> int:
        return 1

    def search(self, query: str, top_k: int = 30) -> list[ScoredChunk]:
        return [_CHUNK]


class _Qdrant:
    def search(self, qvec: np.ndarray, top_k: int = 30) -> list[ScoredChunk]:
        return [_CHUNK]


class _Emb:
    def embed_query(self, query: str) -> np.ndarray:
        return np.zeros((4,), dtype=np.float32)


class _Rerank:
    def rerank(self, query: str, cands: list[ScoredChunk], top_k: int = 5) -> list[ScoredChunk]:
        return cands[:top_k]


def _retriever() -> HybridRetriever:
    return HybridRetriever(
        bm25_store=_BM25(),  # type: ignore[arg-type]
        qdrant_store=_Qdrant(),  # type: ignore[arg-type]
        embedder=_Emb(),  # type: ignore[arg-type]
        retrieval_config=RetrievalConfig(
            bm25_top_k=5, vector_top_k=5, hybrid_top_k=5, rrf_k=60, rerank_top_k=5
        ),
        reranker=_Rerank(),  # type: ignore[arg-type]
    )


def _mini_files(tmp_path: Path) -> tuple[Path, Path]:
    q_file = tmp_path / "mini.jsonl"
    rows = [
        {
            "id": "m1",
            "category": "factual",
            "query": "How many hours saved?",
            "expected_answer": "2.2 hours per week.",
            "expected_sources": [{"doc_id": "seed", "pages": [11]}],
            "should_abstain": False,
        },
        {
            "id": "m2",
            "category": "factual",
            "query": "Hours saved again?",
            "expected_answer": "2.2 hours per week.",
            "expected_sources": [{"doc_id": "seed", "pages": [11]}],
            "should_abstain": False,
        },
    ]
    q_file.write_text("\n".join(json.dumps(x) for x in rows) + "\n", encoding="utf-8")
    sha_file = tmp_path / "mini.sha256"
    sha_file.write_text(
        f"{hashlib.sha256(q_file.read_bytes()).hexdigest()}  mini.jsonl\n", encoding="utf-8"
    )
    return q_file, sha_file


def _good() -> GeneratedAnswerSchema:
    return GeneratedAnswerSchema(
        answer="Users saved 2.2 hours per week.",
        claims=[Claim(text="Users saved 2.2 hours per week.", chunk_ids=["cid-1"])],
        confidence=0.95,
    )


def _ungrounded() -> GeneratedAnswerSchema:
    # 9.9 is not in the chunk, so the validator must reject this claim.
    return GeneratedAnswerSchema(
        answer="Users saved 9.9 hours per week.",
        claims=[Claim(text="Users saved 9.9 hours per week.", chunk_ids=["cid-1"])],
        confidence=0.9,
    )


def test_config_version_tracks_answer_config_and_ignores_secrets() -> None:
    base = load_settings()
    changed = base.model_copy(deep=True)
    changed.retrieval = base.retrieval.model_copy(update={"rrf_k": base.retrieval.rrf_k + 1})
    assert config_version(changed) != config_version(base)

    # Secrets and logging must never influence the fingerprint.
    with_secret = base.model_copy(deep=True)
    with_secret.env = base.env.model_copy(update={"gemini_api_key": "different-secret"})
    with_secret.logging = base.logging.model_copy(update={"level": "DEBUG"})
    assert config_version(with_secret) == config_version(base)

    # Delay only affects API pacing, not answers.
    delayed = base.model_copy(deep=True)
    delayed.llm = base.llm.model_copy(
        update={"request_delay_seconds": base.llm.request_delay_seconds + 1.0}
    )
    assert config_version(delayed) == config_version(base)


def test_provenance_records_all_required_fields_without_secrets() -> None:
    settings: Settings = load_settings()
    provider = MockLLMProvider()
    index_version = {
        "chunks_sha256": "abc",
        "chunks_count": 1,
        "embedding_model": settings.models.embedding_model,
        "reranker_model": settings.models.reranker_model,
    }
    prov = build_provenance(settings=settings, provider=provider, index_version=index_version)
    assert set(prov) >= {
        "commit",
        "dirty",
        "provider",
        "model",
        "config_version",
        "index_version",
        "scorer_version",
    }
    assert prov["provider"] == "mock"
    assert prov["model"] == provider.model_name
    dumped = json.dumps(prov)
    assert settings.env.gemini_api_key is None or settings.env.gemini_api_key not in dumped
    assert settings.env.ollama_api_key is None or settings.env.ollama_api_key not in dumped
    assert provenance_fingerprint(prov) == provenance_fingerprint(dict(prov))


def test_eval_persists_validation_errors_and_provenance(tmp_path: Path) -> None:
    q_file, sha_file = _mini_files(tmp_path)
    out_file = tmp_path / "out.json"
    provider = MockLLMProvider(responses=[_good(), _ungrounded(), _ungrounded()])
    res = run_phase9_eval(
        provider_override=provider,
        retriever_override=_retriever(),
        questions_path_override=q_file,
        sha_path_override=sha_file,
        out_path_override=out_file,
    )
    rows = {r["id"]: r for r in res["results"]}
    good_row, bad_row = rows["m1"], rows["m2"]
    assert good_row["validation"]["is_valid"] is True
    assert good_row["validation"]["errors"] == []
    assert bad_row["validation_rejected"] is True
    assert bad_row["validation_valid"] is False
    assert bad_row["validation"]["errors"], "validation errors must be persisted"
    assert any("9.9" in err for err in bad_row["validation"]["errors"])
    assert good_row["attempts"] == 1
    assert bad_row["attempts"] == 2  # one retry with feedback

    prov = res["provenance"]
    assert prov["scorer_version"] == "phase9-v1"
    assert prov["provider"] == "mock"
    assert "commit" in prov and "dirty" in prov
    assert good_row["provenance_fingerprint"] == res["provenance_fingerprint"]


def test_resume_recomputes_rows_with_stale_provenance(tmp_path: Path) -> None:
    q_file, sha_file = _mini_files(tmp_path)
    out_file = tmp_path / "out.json"
    first = MockLLMProvider(responses=[_good(), _good()])
    run_phase9_eval(
        provider_override=first,
        retriever_override=_retriever(),
        questions_path_override=q_file,
        sha_path_override=sha_file,
        out_path_override=out_file,
    )
    assert first.call_count == 2

    # Mark only m2 as coming from a different provenance fingerprint.
    saved = json.loads(out_file.read_text(encoding="utf-8"))
    for row in saved["results"]:
        if row["id"] == "m2":
            row["provenance_fingerprint"] = "stale-fingerprint"
    out_file.write_text(json.dumps(saved), encoding="utf-8")

    second = MockLLMProvider(responses=[_good()])
    res = run_phase9_eval(
        provider_override=second,
        retriever_override=_retriever(),
        questions_path_override=q_file,
        sha_path_override=sha_file,
        out_path_override=out_file,
        resume=True,
    )
    assert second.call_count == 1, "stale row must be recomputed, fresh row reused"
    assert res["reused_rows"] == 1
    assert res["stale_rows_recomputed"] == 1
    assert res["skipped_count"] == 1

    # A different provider/model changes provenance and must not reuse old rows.
    third_provider = MockLLMProvider()
    third_provider.model_name = "mock-deterministic-v2"
    third_provider.provider_name = "mock-v2"
    third = run_phase9_eval(
        provider_override=third_provider,
        retriever_override=_retriever(),
        questions_path_override=q_file,
        sha_path_override=sha_file,
        out_path_override=out_file,
        resume=True,
    )
    assert third["reused_rows"] == 0
    assert third["stale_rows_recomputed"] == 2
    assert third_provider.call_count == 2


def test_every_provenance_field_changes_the_fingerprint() -> None:
    settings = load_settings()
    provider = MockLLMProvider()
    index_version = {"chunks_sha256": "abc", "chunks_count": 1}
    base = build_provenance(settings=settings, provider=provider, index_version=index_version)
    variants = [
        {"commit": "different"},
        {"dirty": not base["dirty"]},
        {"code_sha256": "different-code"},
        {"model": "other-model"},
        {"config_version": "other-config"},
        {"index_version": {**index_version, "chunks_sha256": "def"}},
        {"scorer_version": "phase9-v2"},
    ]
    for change in variants:
        changed = {**base, **change}
        assert provenance_fingerprint(changed) != provenance_fingerprint(base), change


def test_code_sha256_changes_with_uncommitted_source_edits(tmp_path: Path) -> None:
    src = tmp_path / "src" / "rag"
    src.mkdir(parents=True)
    module = src / "answer.py"
    module.write_text("ANSWER = 1\n", encoding="utf-8")
    first = code_sha256(tmp_path)
    assert first is not None and len(first) == 64

    # Same commit, different uncommitted edit -> different hash.
    module.write_text("ANSWER = 2\n", encoding="utf-8")
    second = code_sha256(tmp_path)
    assert second != first

    # Non-Python files do not affect the code hash.
    (src / "notes.txt").write_text("ignored", encoding="utf-8")
    assert code_sha256(tmp_path) == second
    assert code_sha256(tmp_path / "missing") is None


def test_uncommitted_code_change_invalidates_resume(tmp_path: Path, monkeypatch) -> None:
    """Rows saved under a different uncommitted code state must not be reused."""
    q_file, sha_file = _mini_files(tmp_path)
    out_file = tmp_path / "out.json"
    first = MockLLMProvider(responses=[_good(), _good()])
    run_phase9_eval(
        provider_override=first,
        retriever_override=_retriever(),
        questions_path_override=q_file,
        sha_path_override=sha_file,
        out_path_override=out_file,
    )
    saved = json.loads(out_file.read_text(encoding="utf-8"))
    assert saved["provenance"]["code_sha256"]

    # Simulate a different working tree on the same commit: change only the source
    # hash that the next run computes.
    import rag.eval.run_phase9_eval as eval_mod

    monkeypatch.setattr(eval_mod, "code_sha256", lambda root=None: "edited-tree-hash")
    second = MockLLMProvider(responses=[_good(), _good()])
    res = run_phase9_eval(
        provider_override=second,
        retriever_override=_retriever(),
        questions_path_override=q_file,
        sha_path_override=sha_file,
        out_path_override=out_file,
        resume=True,
    )
    assert res["reused_rows"] == 0
    assert res["stale_rows_recomputed"] == 2
    assert second.call_count == 2
    assert res["provenance"]["code_sha256"] == "edited-tree-hash"
