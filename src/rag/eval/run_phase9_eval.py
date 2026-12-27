"""Resumable, quota-aware Phase 9 end-to-end evaluation runner.

Metrics computed (strictly excluding provider_error entries from all scores):
- correctness: keyword/number overlap with expected_answer (respects should_abstain &
  accept_abstain_or_clarify)
- faithfulness: fraction of completed answers passing ResponseValidator
- citation_accuracy: fraction of cited (doc_id, page) pairs matching expected_sources
- abstention_accuracy: fraction of questions with correct abstain / non-abstain decision

Records provider, model, questions SHA-256, index_version (chunks SHA-256, counts,
embedding & reranker models) and run provenance (commit, dirty flag, config version,
index version, scorer version). Validation errors are persisted per row. A resumed run
only reuses a row when its provenance fingerprint matches the current run; rows saved
by a different commit, config, model, index or scorer are recomputed. Supports
--mock, --cases, and --no-resume.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any

from rag.api.app import AppRuntime, _answer_question
from rag.config import PROJECT_ROOT, Settings, load_settings
from rag.eval.run_phase9_retrieval import verify_frozen_sha256
from rag.generation.generator import GenerationResult, RAGGenerator
from rag.llm.mock_provider import MockLLMProvider
from rag.llm.provider import LLMProvider, build_llm_provider
from rag.retrieval.reranker import CrossEncoderReranker
from rag.retrieval.retriever import HybridRetriever
from rag.store.bm25_store import PersistentBM25Store
from rag.store.embedder import BGEEmbedder
from rag.store.qdrant_store import LocalQdrantStore

EVAL_RUN_SCHEMA_VERSION = 2
SCORER_VERSION = "phase9-v1"

# Config sections that do not change answers and so do not invalidate resume.
_PROVENANCE_EXCLUDED_CONFIG = frozenset({"env", "paths", "logging"})
_PROVENANCE_EXCLUDED_LLM = frozenset({"request_delay_seconds"})

_NUM_RE = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")
_WORD_RE = re.compile(r"[a-z0-9]+")
_PAGE_CITE_RE = re.compile(r"\bpp?\.\s*\d+(?:\s*[-–]\s*\d+)?", re.IGNORECASE)
_CLARIFY_RE = re.compile(
    r"\b(?:clarif|specify|ambiguous|"
    r"which\s+(?:metric|score|model|study|source|occupation|task|one)|"
    r"(?:varies|different|differs|depends\s+on)\s+(?:across|between|by|depending\s+on)\s+"
    r"(?:different\s+)?(?:models?|tasks?|studies|experiments?|occupations?|sources?|metrics?))\b",
    re.IGNORECASE,
)


def _save_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _git_provenance() -> dict[str, Any]:
    """Return the current commit and whether tracked files differ from it."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}
    return {"commit": commit or None, "dirty": bool(status.strip())}


def code_sha256(root: Path | None = None) -> str | None:
    """Hash the working-tree source so uncommitted edits invalidate resume.

    The commit hash and dirty flag cannot tell two different uncommitted edits
    apart on the same commit, so the content of every source file is hashed.
    """
    base = root or PROJECT_ROOT
    src_dir = base / "src" / "rag"
    if not src_dir.exists():
        return None
    digest = hashlib.sha256()
    for path in sorted(src_dir.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        digest.update(path.relative_to(base).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def config_version(settings: Settings) -> str:
    """Hash of the answer-affecting config only (never includes secrets)."""
    data = settings.model_dump(mode="json")
    relevant: dict[str, Any] = {
        key: value for key, value in data.items() if key not in _PROVENANCE_EXCLUDED_CONFIG
    }
    relevant["llm"] = {
        key: value
        for key, value in relevant["llm"].items()
        if key not in _PROVENANCE_EXCLUDED_LLM
    }
    canonical = json.dumps(relevant, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def build_provenance(
    *,
    settings: Settings,
    provider: LLMProvider,
    index_version: dict[str, Any],
    code_hash: str | None = None,
) -> dict[str, Any]:
    """Describe everything whose change makes saved rows non-reusable."""
    git = _git_provenance()
    return {
        "schema_version": EVAL_RUN_SCHEMA_VERSION,
        "commit": git["commit"],
        "dirty": git["dirty"],
        "code_sha256": code_sha256() if code_hash is None else code_hash,
        "provider": provider.provider_name,
        "model": provider.model_name,
        "is_mock": provider.is_mock,
        "config_version": config_version(settings),
        "index_version": index_version,
        "scorer_version": SCORER_VERSION,
    }


def provenance_fingerprint(provenance: dict[str, Any]) -> str:
    """Stable hash of a provenance block, stored on every row for resume checks."""
    canonical = json.dumps(provenance, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _row_reusable(row: dict[str, Any], fingerprint: str) -> bool:
    return not row.get("provider_error") and row.get("provenance_fingerprint") == fingerprint


def _score_single(question: dict[str, Any], gen: GenerationResult) -> dict[str, Any]:
    """Compute per-question correctness, faithfulness, citation_accuracy, abstention."""
    should_abstain = bool(question.get("should_abstain", False))
    accept_clarify = bool(question.get("accept_abstain_or_clarify", False))
    acceptable_answers: list[str] = [str(a) for a in question.get("acceptable_answers", [])]
    expected_answer = str(question.get("expected_answer", ""))
    expected_sources: list[dict[str, Any]] = list(question.get("expected_sources", []))

    faithfulness = 1.0 if gen.validation.is_valid else 0.0

    # Abstention / acceptable-answer correctness.
    def _matches_acceptable() -> bool:
        if not acceptable_answers:
            return False
        ans_nums = {n.replace(",", "") for n in _NUM_RE.findall(gen.answer)}
        q_nums = {n.replace(",", "") for n in _NUM_RE.findall(str(question.get("query", "")))}
        acc_nums = {n.replace(",", "") for a in acceptable_answers for n in _NUM_RE.findall(a)}
        injected_nums = q_nums - acc_nums
        if ans_nums & injected_nums:
            return False
        return any(a.lower() in gen.answer.lower() for a in acceptable_answers)

    if should_abstain:
        abstention_ok = gen.abstained
    elif accept_clarify:
        abstention_ok = bool(gen.abstained or _CLARIFY_RE.search(gen.answer) or _matches_acceptable())
    else:
        abstention_ok = not gen.abstained and not gen.validation_rejected

    # Citation accuracy (for questions with expected_sources).
    citation_acc: float | None = None
    if expected_sources and not should_abstain:
        if not gen.citations:
            citation_acc = 0.0
        else:
            hits = 0
            for cit in gen.citations:
                for src in expected_sources:
                    pages = set(int(p) for p in src["pages"])
                    if cit.doc_id == src["doc_id"] and any(
                        p in pages for p in range(cit.page, cit.end_page + 1)
                    ):
                        hits += 1
                        break
            citation_acc = round(hits / len(gen.citations), 4)

    # Correctness heuristic.
    if should_abstain:
        correctness = 1.0 if gen.abstained else 0.0
    elif accept_clarify:
        correctness = (
            1.0 if (gen.abstained or _CLARIFY_RE.search(gen.answer) or _matches_acceptable()) else 0.0
        )
    elif gen.abstained or gen.validation_rejected:
        correctness = 0.0
    else:
        cleaned_exp = _PAGE_CITE_RE.sub("", expected_answer)
        exp_nums = {n.replace(",", "").rstrip("%") for n in _NUM_RE.findall(cleaned_exp)}
        ans_nums = {n.replace(",", "").rstrip("%") for n in _NUM_RE.findall(gen.answer)}
        if exp_nums:
            correctness = round(len(exp_nums & ans_nums) / len(exp_nums), 4)
        else:
            exp_toks = {w for w in _WORD_RE.findall(expected_answer.lower()) if len(w) >= 4}
            ans_toks = {w for w in _WORD_RE.findall(gen.answer.lower()) if len(w) >= 4}
            correctness = round(len(exp_toks & ans_toks) / len(exp_toks), 4) if exp_toks else 0.0

    return {
        "correctness": correctness,
        "faithfulness": faithfulness,
        "citation_accuracy": citation_acc,
        "abstention_correct": abstention_ok,
    }


def aggregate_scores(results: list[dict[str, Any]], total_questions: int) -> dict[str, Any]:
    """Aggregate scores strictly EXCLUDING provider_error rows."""
    provider_errors = [r for r in results if r.get("provider_error")]
    completed = [r for r in results if not r.get("provider_error")]

    if not completed:
        return {
            "total_questions": total_questions,
            "completed_count": 0,
            "provider_error_count": len(provider_errors),
            "correctness": None,
            "faithfulness": None,
            "citation_accuracy": None,
            "abstention_accuracy": None,
            "validation_rejected_count": 0,
        }

    cit_vals = [
        float(r["scores"]["citation_accuracy"])
        for r in completed
        if r.get("scores", {}).get("citation_accuracy") is not None
    ]
    return {
        "total_questions": total_questions,
        "completed_count": len(completed),
        "provider_error_count": len(provider_errors),
        "correctness": round(
            statistics.mean(float(r["scores"]["correctness"]) for r in completed), 4
        ),
        "faithfulness": round(
            statistics.mean(float(r["scores"]["faithfulness"]) for r in completed), 4
        ),
        "citation_accuracy": round(statistics.mean(cit_vals), 4) if cit_vals else None,
        "abstention_accuracy": round(
            statistics.mean(1.0 if r["scores"]["abstention_correct"] else 0.0 for r in completed),
            4,
        ),
        "validation_rejected_count": sum(1 for r in completed if r.get("validation_rejected")),
    }


def run_phase9_eval(
    *,
    use_mock: bool = False,
    resume: bool = True,
    only_cases: list[str] | None = None,
    provider_override: LLMProvider | None = None,
    retriever_override: Any | None = None,
    questions_path_override: Path | None = None,
    sha_path_override: Path | None = None,
    out_path_override: Path | None = None,
) -> dict[str, Any]:
    """Run resumable, quota-aware Phase 9 end-to-end evaluation."""
    settings = load_settings()
    root = settings.paths.raw_dir.parents[1]
    q_path = questions_path_override or (root / "eval" / "phase9_questions_48.jsonl")
    sha_path = sha_path_override or (root / "eval" / "phase9_questions_48.sha256")
    q_sha = verify_frozen_sha256(q_path, sha_path)

    questions = [
        json.loads(line)
        for line in q_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    if provider_override is not None:
        provider = provider_override
    elif use_mock:
        provider = MockLLMProvider()
    else:
        provider = build_llm_provider(settings)

    out_path = out_path_override or (
        root / "eval" / (
            "phase9_eval_mock.json" if provider.is_mock else "phase9_eval_real.json"
        )
    )

    chunks_path = settings.paths.chunks_dir / "chunks.jsonl"
    chunks_sha = (
        hashlib.sha256(chunks_path.read_bytes()).hexdigest() if chunks_path.exists() else ""
    )
    bm25_count = 0
    if retriever_override is not None:
        bm25_count = getattr(getattr(retriever_override, "bm25_store", None), "count", lambda: 0)()
    else:
        bm25_probe = PersistentBM25Store(settings.paths.bm25_index_path)
        bm25_probe.load()
        bm25_count = bm25_probe.count()

    index_version = {
        "chunks_sha256": chunks_sha,
        "chunks_count": bm25_count,
        "embedding_model": settings.models.embedding_model,
        "reranker_model": settings.models.reranker_model,
    }
    provenance = build_provenance(
        settings=settings, provider=provider, index_version=index_version
    )
    provenance_fp = provenance_fingerprint(provenance)

    existing_by_id: dict[str, dict[str, Any]] = {}
    if resume and out_path.exists():
        old = json.loads(out_path.read_text(encoding="utf-8"))
        existing_by_id = {str(r["id"]): r for r in old.get("results", []) if "id" in r}

    reused_rows = 0
    stale_rows = 0
    for qid, old_row in list(existing_by_id.items()):
        if _row_reusable(old_row, provenance_fp):
            continue
        existing_by_id.pop(qid)
        if old_row.get("provider_error"):
            continue  # failed rows are always retried and reported as skipped_count
        stale_rows += 1

    forced_set = set(only_cases) if only_cases else None
    ordered: dict[str, dict[str, Any]] = dict(existing_by_id)

    owns_qdrant = False
    qdrant: LocalQdrantStore | None = None
    if retriever_override is not None:
        retriever = retriever_override
    else:
        bm25 = PersistentBM25Store(settings.paths.bm25_index_path)
        bm25.load()
        bm25_count = bm25.count()
        qdrant = LocalQdrantStore(
            storage_dir=settings.paths.qdrant_dir,
            collection_name=settings.vector_store.collection_name,
            distance_metric=settings.vector_store.distance_metric,
        )
        owns_qdrant = True
        embedder = BGEEmbedder(settings.models)
        reranker = CrossEncoderReranker(settings.models)
        retriever = HybridRetriever(
            bm25_store=bm25,
            qdrant_store=qdrant,
            embedder=embedder,
            retrieval_config=settings.retrieval,
            reranker=reranker,
        )

    generator = RAGGenerator(
        provider=provider,
        generation_config=settings.generation,
        validation_config=settings.validation,
    )

    stopped_daily_quota = False
    skipped_count = 0
    delay_s = 0.0 if provider.is_mock else settings.llm.request_delay_seconds

    try:
        calls_made = 0
        for q in questions:
            qid = str(q["id"])
            if forced_set is not None and qid not in forced_set:
                continue
            prev: dict[str, Any] | None = ordered.get(qid)
            if (
                resume
                and prev is not None
                and _row_reusable(prev, provenance_fp)
                and (forced_set is None or qid not in forced_set)
            ):
                skipped_count += 1
                reused_rows += 1
                continue

            if calls_made > 0 and delay_s > 0:
                time.sleep(delay_s)

            runtime = AppRuntime(
                settings=settings,
                embedder=None,
                reranker=None,
                qdrant_store=None,  # type: ignore[arg-type]
                bm25_store=None,  # type: ignore[arg-type]
                retriever=retriever,
                generator=generator,
                models_loaded=False,
            )
            gen = _answer_question(runtime, q["query"], "hybrid_rerank", 5)
            ret_ms = 0.0  # not measured on this path
            calls_made += 1

            scores = None if gen.provider_error else _score_single(q, gen)
            ordered[qid] = {
                "id": qid,
                "category": q["category"],
                "provider": gen.provider,
                "model": gen.model,
                "is_mock": gen.is_mock,
                "retrieval_latency_ms": round(ret_ms, 1),
                "llm_latency_ms": gen.llm_latency_ms,
                "total_tokens": gen.total_tokens,
                "abstained": gen.abstained,
                "validation_rejected": gen.validation_rejected,
                "raw_rejected_answer": gen.raw_rejected_answer,
                "provider_error": gen.provider_error,
                "validation_valid": gen.validation.is_valid,
                "validation": gen.validation.model_dump(),
                "attempts": gen.attempts,
                "provenance_fingerprint": provenance_fp,
                "answer": gen.answer,
                "citations": [c.model_dump() for c in gen.citations],
                "scores": scores,
            }

            result_list = [ordered[x["id"]] for x in questions if x["id"] in ordered]
            snapshot = {
                "questions_file": q_path.name,
                "questions_sha256": q_sha,
                "provider": provider.provider_name,
                "model": provider.model_name,
                "is_mock": provider.is_mock,
                "index_version": index_version,
                "provenance": provenance,
                "provenance_fingerprint": provenance_fp,
                "stale_rows_recomputed": stale_rows,
                "reused_rows": reused_rows,
                "stopped_daily_quota": stopped_daily_quota,
                "skipped_count": skipped_count,
                "summary": aggregate_scores(result_list, len(questions)),
                "results": result_list,
            }
            _save_atomic(out_path, snapshot)

            if gen.provider_error and "DailyQuotaExhaustedError" in gen.provider_error:
                stopped_daily_quota = True
                snapshot["stopped_daily_quota"] = True
                _save_atomic(out_path, snapshot)
                break

        result_list = [ordered[x["id"]] for x in questions if x["id"] in ordered]
        final_payload = {
            "questions_file": q_path.name,
            "questions_sha256": q_sha,
            "provider": provider.provider_name,
            "model": provider.model_name,
            "is_mock": provider.is_mock,
            "index_version": index_version,
            "provenance": provenance,
            "provenance_fingerprint": provenance_fp,
            "stale_rows_recomputed": stale_rows,
            "reused_rows": reused_rows,
            "stopped_daily_quota": stopped_daily_quota,
            "skipped_count": skipped_count,
            "summary": aggregate_scores(result_list, len(questions)),
            "results": result_list,
        }
        _save_atomic(out_path, final_payload)
        return final_payload
    finally:
        if owns_qdrant and qdrant is not None:
            qdrant.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Phase 9 resumable evaluation suite.")
    parser.add_argument("--mock", action="store_true", help="Use offline MockLLMProvider.")
    parser.add_argument("--no-resume", action="store_true", help="Ignore prior saved results.")
    parser.add_argument("--cases", nargs="+", default=None, help="Specific question IDs to run.")
    args = parser.parse_args()
    out = run_phase9_eval(use_mock=args.mock, resume=not args.no_resume, only_cases=args.cases)
    print(json.dumps(out["summary"], indent=2))
