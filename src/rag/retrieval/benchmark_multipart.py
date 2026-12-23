"""Compare single-pass vs multi-part balanced-slot retrieval on frozen 15 questions."""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

from rag.config import load_settings
from rag.retrieval.benchmark import compute_metrics_for_query
from rag.retrieval.multipart import retrieve_with_multipart
from rag.retrieval.reranker import CrossEncoderReranker
from rag.retrieval.retriever import HybridRetriever
from rag.store.bm25_store import PersistentBM25Store
from rag.store.embedder import BGEEmbedder
from rag.store.qdrant_store import LocalQdrantStore


def _write_v2_alternate_page_notes(chunks_path: Path, out_path: Path) -> list[dict[str, Any]]:
    """Record alternate pages that genuinely answer a question without editing v1 labels."""
    chunks = [
        json.loads(line)
        for line in chunks_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    notes: list[dict[str, Any]] = []
    # Check Brynjolfsson 2023 intro pages for the 14% productivity gain statement.
    for ch in chunks:
        if (
            ch["doc_id"] == "brynjolfsson_2023_genai_at_work_arxiv"
            and ch["page"] in {1, 2, 3}
            and "14" in ch["text"]
            and "percent" in ch["text"].lower()
        ):
            notes.append(
                {
                    "question_id": "q12",
                    "doc_id": ch["doc_id"],
                    "alternate_page": ch["page"],
                    "chunk_id": ch["chunk_id"],
                    "evidence_excerpt": ch["text"][:260].replace("\n", " "),
                    "reason": (
                        "Abstract/introduction also reports the ~14% average productivity gain "
                        "(v1 label only listed pp. 28-29; v1 file kept unchanged)."
                    ),
                }
            )
            break
    out_path.write_text(
        "\n".join(json.dumps(n, ensure_ascii=False) for n in notes) + ("\n" if notes else ""),
        encoding="utf-8",
    )
    return notes


def run_multipart_comparison() -> dict[str, Any]:
    settings = load_settings()
    root = settings.paths.raw_dir.parents[1]
    eval_path = root / "eval" / "phase6_retrieval_15.jsonl"
    questions = [
        json.loads(line)
        for line in eval_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    before_path = root / "eval" / "phase6_retrieval_results.json"
    before = json.loads(before_path.read_text(encoding="utf-8"))["hybrid_rerank"]

    v2_notes = _write_v2_alternate_page_notes(
        settings.paths.chunks_dir / "chunks.jsonl",
        root / "eval" / "phase6_retrieval_15_v2_notes.jsonl",
    )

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

        recalls: list[float] = []
        mrrs: list[float] = []
        latencies: list[float] = []
        failures: list[dict[str, Any]] = []
        split_details: list[dict[str, Any]] = []

        for q in questions:
            hits, lat_ms, sub_qs = retrieve_with_multipart(
                retriever, q["query"], mode="hybrid_rerank", top_k=5
            )
            r5, mrr, missing = compute_metrics_for_query(hits, q["expected"])
            recalls.append(r5)
            mrrs.append(mrr)
            latencies.append(lat_ms)
            if len(sub_qs) > 1:
                split_details.append(
                    {
                        "id": q["id"],
                        "sub_queries": sub_qs,
                        "recall_at_5": r5,
                        "mrr": round(mrr, 4),
                        "top5": [f"{h.doc_id}:p.{h.page}" for h in hits],
                    }
                )
            if missing:
                failures.append(
                    {
                        "id": q["id"],
                        "missing": missing,
                        "recall_at_5": r5,
                        "top5": [f"{h.doc_id}:p.{h.page}" for h in hits],
                    }
                )

        sorted_lat = sorted(latencies)
        p95_idx = min(len(sorted_lat) - 1, int(round(0.95 * (len(sorted_lat) - 1))))
        after = {
            "recall_at_5": round(statistics.mean(recalls), 4),
            "mrr": round(statistics.mean(mrrs), 4),
            "full_hits": sum(1 for r in recalls if r == 1.0),
            "total_questions": len(questions),
            "mean_latency_ms": round(statistics.mean(latencies), 1),
            "p95_latency_ms": round(sorted_lat[p95_idx], 1),
            "split_queries": split_details,
            "failures": failures,
            "v2_alternate_page_notes": v2_notes,
        }

        out_path = root / "eval" / "phase7_multipart_comparison.json"
        out_path.write_text(
            json.dumps({"before": before, "after": after}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        print("\n=== MULTIPART COMPARISON ON FROZEN 15 (hybrid_rerank) ===")
        print(
            f"  BEFORE (single-pass): Recall@5={before['recall_at_5']:.4f} | "
            f"MRR={before['mrr']:.4f} | Full={before['full_hits']}/15 | "
            f"Mean={before['mean_latency_ms']}ms"
        )
        print(
            f"  AFTER  (multipart):   Recall@5={after['recall_at_5']:.4f} | "
            f"MRR={after['mrr']:.4f} | Full={after['full_hits']}/15 | "
            f"Mean={after['mean_latency_ms']}ms"
        )
        for sd in split_details:
            print(
                f"  SPLIT {sd['id']}: {sd['sub_queries']} -> "
                f"R@5={sd['recall_at_5']:.2f} MRR={sd['mrr']:.2f} top5={sd['top5']}"
            )
        print(f"  v2 alternate-page notes saved: {len(v2_notes)} entry/entries")
        for vn in v2_notes:
            print(f"    {vn['question_id']}: {vn['doc_id']} p.{vn['alternate_page']}")
        return {"before": before, "after": after}
    finally:
        qdrant.close()


if __name__ == "__main__":
    run_multipart_comparison()
