"""Phase 9 offline 4-mode retrieval benchmark on frozen eval/phase9_questions_48.jsonl."""

from __future__ import annotations

import hashlib
import json
import statistics
from pathlib import Path
from typing import Any

from rag.config import load_settings
from rag.retrieval.benchmark import compute_metrics_for_query
from rag.retrieval.multipart import retrieve_with_multipart
from rag.retrieval.reranker import CrossEncoderReranker
from rag.retrieval.retriever import HybridRetriever, RetrievalMode
from rag.store.bm25_store import PersistentBM25Store
from rag.store.embedder import BGEEmbedder
from rag.store.qdrant_store import LocalQdrantStore


def verify_frozen_sha256(questions_path: Path, sha_path: Path) -> str:
    """Verify the frozen questions file has not been edited since freezing."""
    actual = hashlib.sha256(questions_path.read_bytes()).hexdigest()
    expected = sha_path.read_text(encoding="utf-8").strip().split()[0]
    if actual != expected:
        raise RuntimeError(
            f"Frozen eval file SHA-256 mismatch! expected={expected} actual={actual}"
        )
    return actual


def run_phase9_retrieval_benchmark() -> dict[str, Any]:
    settings = load_settings()
    root = settings.paths.raw_dir.parents[1]
    q_path = root / "eval" / "phase9_questions_48.jsonl"
    sha_path = root / "eval" / "phase9_questions_48.sha256"
    q_sha = verify_frozen_sha256(q_path, sha_path)

    all_questions = [
        json.loads(line)
        for line in q_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    # Retrieval metrics apply only to questions with ground-truth expected_sources.
    scored_questions = [q for q in all_questions if q.get("expected_sources")]

    chunks_path = settings.paths.chunks_dir / "chunks.jsonl"
    chunks_sha = hashlib.sha256(chunks_path.read_bytes()).hexdigest()

    bm25 = PersistentBM25Store(settings.paths.bm25_index_path)
    bm25.load()
    qdrant = LocalQdrantStore(
        storage_dir=settings.paths.qdrant_dir,
        collection_name=settings.vector_store.collection_name,
        distance_metric=settings.vector_store.distance_metric,
    )
    try:
        embedder = BGEEmbedder(settings.models)
        reranker = CrossEncoderReranker(settings.models)
        retriever = HybridRetriever(
            bm25_store=bm25,
            qdrant_store=qdrant,
            embedder=embedder,
            retrieval_config=settings.retrieval,
            reranker=reranker,
        )

        modes: list[RetrievalMode] = ["bm25", "vector", "hybrid", "hybrid_rerank"]
        mode_results: dict[str, Any] = {}

        for mode in modes:
            recalls: list[float] = []
            mrrs: list[float] = []
            latencies: list[float] = []
            by_cat: dict[str, list[tuple[float, float]]] = {}
            failures: list[dict[str, Any]] = []

            for q in scored_questions:
                hits, lat_ms, _sub_qs = retrieve_with_multipart(
                    retriever, q["query"], mode=mode, top_k=5
                )
                r5, mrr, missing = compute_metrics_for_query(hits, q["expected_sources"])
                recalls.append(r5)
                mrrs.append(mrr)
                latencies.append(lat_ms)
                by_cat.setdefault(q["category"], []).append((r5, mrr))

                if missing:
                    failures.append(
                        {
                            "id": q["id"],
                            "category": q["category"],
                            "recall_at_5": r5,
                            "mrr": round(mrr, 4),
                            "missing": missing,
                            "got": [f"{h.doc_id}:p.{h.page}" for h in hits],
                        }
                    )

            sorted_lat = sorted(latencies)
            p95_idx = min(len(sorted_lat) - 1, int(round(0.95 * (len(sorted_lat) - 1))))
            per_category = {
                cat: {
                    "n": len(vals),
                    "recall_at_5": round(statistics.mean(v[0] for v in vals), 4),
                    "mrr": round(statistics.mean(v[1] for v in vals), 4),
                }
                for cat, vals in sorted(by_cat.items())
            }
            mode_results[mode] = {
                "recall_at_5": round(statistics.mean(recalls), 4),
                "mrr": round(statistics.mean(mrrs), 4),
                "full_hits": sum(1 for r in recalls if r == 1.0),
                "total_scored": len(scored_questions),
                "mean_latency_ms": round(statistics.mean(latencies), 1),
                "p95_latency_ms": round(sorted_lat[p95_idx], 1),
                "per_category": per_category,
                "failures": failures,
            }

        payload = {
            "questions_file": "eval/phase9_questions_48.jsonl",
            "questions_sha256": q_sha,
            "index_version": {
                "chunks_sha256": chunks_sha,
                "chunks_count": bm25.count(),
                "embedding_model": settings.models.embedding_model,
                "reranker_model": settings.models.reranker_model,
            },
            "total_questions": len(all_questions),
            "retrieval_scored_questions": len(scored_questions),
            "modes": mode_results,
        }

        out_path = root / "eval" / "phase9_retrieval_results.json"
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

        print(
            f"\n=== PHASE 9 OFFLINE RETRIEVAL ({len(scored_questions)}/{len(all_questions)} "
            f"source-labeled questions | SHA={q_sha[:12]}...) ==="
        )
        for mode in modes:
            m = mode_results[mode]
            print(
                f"  {mode:<14} | Recall@5={m['recall_at_5']:.4f} | MRR={m['mrr']:.4f} | "
                f"Full={m['full_hits']}/{m['total_scored']} | "
                f"Mean={m['mean_latency_ms']}ms p95={m['p95_latency_ms']}ms | "
                f"Incomplete={len(m['failures'])}"
            )
        return payload
    finally:
        qdrant.close()


if __name__ == "__main__":
    run_phase9_retrieval_benchmark()
