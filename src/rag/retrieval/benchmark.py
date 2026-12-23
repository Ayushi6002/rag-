"""Phase 6 retrieval benchmark: BM25 vs Vector vs Hybrid (RRF) vs Hybrid + Rerank."""

from __future__ import annotations

import json
import statistics
from typing import Any

from rag.config import load_settings
from rag.retrieval.reranker import CrossEncoderReranker
from rag.retrieval.retriever import HybridRetriever, RetrievalMode
from rag.store.bm25_store import PersistentBM25Store
from rag.store.embedder import BGEEmbedder
from rag.store.qdrant_store import LocalQdrantStore, ScoredChunk


def _matches_target(hit: ScoredChunk, target: dict[str, Any]) -> bool:
    if hit.doc_id != target["doc_id"]:
        return False
    allowed_pages = set(int(p) for p in target["pages"])
    return any(p in allowed_pages for p in range(hit.page, hit.end_page + 1))


def compute_metrics_for_query(
    hits: list[ScoredChunk],
    expected_targets: list[dict[str, Any]],
) -> tuple[float, float, list[str]]:
    """Compute Recall@5 (fraction of expected targets found) and MRR (first hit)."""
    found_targets = 0
    missing_desc: list[str] = []
    for tgt in expected_targets:
        if any(_matches_target(h, tgt) for h in hits):
            found_targets += 1
        else:
            missing_desc.append(f"{tgt['doc_id']} p.{tgt['pages']}")
    recall_at_5 = found_targets / len(expected_targets) if expected_targets else 0.0

    mrr = 0.0
    for rank_idx, h in enumerate(hits, 1):
        if any(_matches_target(h, tgt) for tgt in expected_targets):
            mrr = 1.0 / rank_idx
            break

    return recall_at_5, mrr, missing_desc


def run_benchmark() -> dict[str, Any]:
    settings = load_settings()
    eval_path = settings.paths.raw_dir.parents[1] / "eval" / "phase6_retrieval_15.jsonl"
    questions = [
        json.loads(line)
        for line in eval_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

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
        summary: dict[str, Any] = {}

        for mode in modes:
            recalls: list[float] = []
            mrrs: list[float] = []
            latencies: list[float] = []
            failures: list[dict[str, Any]] = []
            crowding_events = 0

            for q in questions:
                hits, latency_ms = retriever.retrieve(q["query"], mode=mode, top_k=5)
                r5, mrr, missing = compute_metrics_for_query(hits, q["expected"])
                recalls.append(r5)
                mrrs.append(mrr)
                latencies.append(latency_ms)

                ai_count = sum(1 for h in hits if h.doc_id == "stanford_ai_index_2025")
                if ai_count >= 4 and len(q["expected"]) > 1:
                    crowding_events += 1

                if missing:
                    failures.append(
                        {
                            "id": q["id"],
                            "category": q["category"],
                            "query": q["query"],
                            "recall_at_5": r5,
                            "mrr": round(mrr, 4),
                            "missing": missing,
                            "top5_docs": [f"{h.doc_id}:p.{h.page}" for h in hits],
                        }
                    )

            sorted_lat = sorted(latencies)
            p95_idx = min(len(sorted_lat) - 1, int(round(0.95 * (len(sorted_lat) - 1))))
            summary[mode] = {
                "recall_at_5": round(statistics.mean(recalls), 4),
                "mrr": round(statistics.mean(mrrs), 4),
                "mean_latency_ms": round(statistics.mean(latencies), 1),
                "p95_latency_ms": round(sorted_lat[p95_idx], 1),
                "full_hits": sum(1 for r in recalls if r == 1.0),
                "total_questions": len(questions),
                "crowding_events": crowding_events,
                "failures": failures,
            }

        out_path = settings.paths.raw_dir.parents[1] / "eval" / "phase6_retrieval_results.json"
        out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

        print("\n=== PHASE 6 RETRIEVAL BENCHMARK (15 FROZEN QUESTIONS) ===")
        for mode in modes:
            s = summary[mode]
            print(
                f"  {mode:<14} | Recall@5={s['recall_at_5']:.4f} | MRR={s['mrr']:.4f} | "
                f"Full={s['full_hits']}/{s['total_questions']} | "
                f"Latency mean={s['mean_latency_ms']}ms p95={s['p95_latency_ms']}ms | "
                f"Crowding={s['crowding_events']}"
            )
        print("\n=== FAILURES BY MODE ===")
        for mode in modes:
            fails = summary[mode]["failures"]
            print(f"\n[{mode}] ({len(fails)} incomplete/failed)")
            for f in fails:
                print(
                    f"  - {f['id']} ({f['category']}): R@5={f['recall_at_5']:.2f} "
                    f"MRR={f['mrr']:.2f} missing={f['missing']}"
                )
                print(f"    got: {f['top5_docs']}")
        return summary
    finally:
        qdrant.close()


if __name__ == "__main__":
    run_benchmark()
