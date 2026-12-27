"""FastAPI application with single-load lifespan, safe error handling, and /ingest lock."""

from __future__ import annotations

import hmac
import json
import threading
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.responses import HTMLResponse, JSONResponse

from rag.api.schemas import (
    HealthResponse,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)
from rag.chunking.schemas import Chunk
from rag.config import Settings, load_settings
from rag.generation.generator import RAGGenerator
from rag.llm.provider import build_llm_provider
from rag.logging_utils import get_logger, setup_logging
from rag.retrieval.multipart import (
    retrieve_with_multipart,
    split_multipart_query,
    subquery_requires_full_query,
)
from rag.retrieval.reranker import CrossEncoderReranker
from rag.retrieval.retriever import HybridRetriever
from rag.store.bm25_store import PersistentBM25Store
from rag.store.embedder import BGEEmbedder
from rag.store.embedding_cache import EmbeddingCache
from rag.store.qdrant_store import LocalQdrantStore

logger = get_logger("api")


@dataclass
class AppRuntime:
    """Long-lived shared runtime objects loaded once per server process."""

    settings: Settings
    embedder: Any
    reranker: Any
    qdrant_store: LocalQdrantStore
    bm25_store: PersistentBM25Store
    retriever: HybridRetriever
    generator: RAGGenerator
    ingest_lock: threading.Lock = field(default_factory=threading.Lock)
    models_loaded: bool = True

    def close(self) -> None:
        try:
            self.qdrant_store.close()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Error closing Qdrant client on shutdown: %s", type(exc).__name__)


def _classify_provider_error(error_text: str) -> tuple[int, str, str]:
    """Map raw provider error strings to (http_status, error_code, safe_public_message).

    Never returns API keys or raw upstream error payloads to API clients.
    """
    lower = error_text.lower()
    if (
        "429" in lower
        or "quota" in lower
        or "rate limit" in lower
        or "resource_exhausted" in lower
        or "dailyquotaexhaustederror" in lower
    ):
        return (
            status.HTTP_429_TOO_MANY_REQUESTS,
            "provider_quota_exceeded",
            "The LLM provider quota or rate limit was exceeded. Please try again later.",
        )
    return (
        status.HTTP_503_SERVICE_UNAVAILABLE,
        "provider_unavailable",
        "The LLM provider is temporarily unavailable. Please try again later.",
    )


def _load_chunks_file(chunks_path: Path) -> list[Chunk]:
    if not chunks_path.exists():
        raise FileNotFoundError(f"Chunks file not found: {chunks_path}")
    return [
        Chunk.model_validate(json.loads(line))
        for line in chunks_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _run_idempotent_ingest(runtime: AppRuntime, *, force_reembed: bool) -> IngestResponse:
    """Re-ingest chunks.jsonl reusing the process's open LocalQdrantStore (avoids lock clash)."""
    t0 = time.perf_counter()
    chunks_path = runtime.settings.paths.chunks_dir / "chunks.jsonl"
    chunks = _load_chunks_file(chunks_path)

    cache = EmbeddingCache(runtime.settings.paths.chunks_dir)
    if not force_reembed:
        cache.load()

    to_embed_indices: list[int] = []
    to_embed_texts: list[str] = []
    ordered_vecs: list[np.ndarray | None] = [None] * len(chunks)
    cache_hits = 0

    for idx, ch in enumerate(chunks):
        hit = None if force_reembed else cache.get(ch.prefixed_text)
        if hit is not None:
            ordered_vecs[idx] = hit
            cache_hits += 1
        else:
            to_embed_indices.append(idx)
            to_embed_texts.append(ch.prefixed_text)

    if to_embed_texts:
        new_vecs = runtime.embedder.embed_passages(to_embed_texts, batch_size=32)
        cache.put_many(to_embed_texts, new_vecs)
        for pos, orig_idx in enumerate(to_embed_indices):
            ordered_vecs[orig_idx] = new_vecs[pos]
        cache.save()

    embeddings = (
        np.vstack([v for v in ordered_vecs if v is not None]).astype(np.float32)
        if chunks
        else np.zeros((0, 0), dtype=np.float32)
    )

    sync_stats = runtime.qdrant_store.sync_chunks(chunks, embeddings)
    bm25_total = runtime.bm25_store.build_and_save(chunks)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return IngestResponse(
        status="completed",
        chunks_total=len(chunks),
        qdrant_upserted=sync_stats["upserted"],
        qdrant_deleted_stale=sync_stats["deleted_stale"],
        bm25_total=bm25_total,
        cache_hits=cache_hits,
        reembedded=len(to_embed_texts),
        latency_ms=latency_ms,
    )


def _build_default_runtime(settings: Settings) -> AppRuntime:
    """Load embedding model, reranker, Qdrant, BM25, and LLM provider once at startup."""
    bm25 = PersistentBM25Store(settings.paths.bm25_index_path)
    if settings.paths.bm25_index_path.exists():
        bm25.load()

    try:
        qdrant = LocalQdrantStore(
            storage_dir=settings.paths.qdrant_dir,
            collection_name=settings.vector_store.collection_name,
            distance_metric=settings.vector_store.distance_metric,
        )
    except RuntimeError as exc:
        if "already accessed by another instance" in str(exc).lower():
            raise RuntimeError(
                "Local Qdrant storage is locked by another process. "
                "Stop other server/CLI instances before starting the API."
            ) from exc
        raise

    embedder = BGEEmbedder(settings.models)
    reranker = CrossEncoderReranker(settings.models)
    retriever = HybridRetriever(
        bm25_store=bm25,
        qdrant_store=qdrant,
        embedder=embedder,
        retrieval_config=settings.retrieval,
        reranker=reranker,
    )
    provider = build_llm_provider(settings)
    generator = RAGGenerator(
        provider=provider,
        generation_config=settings.generation,
        validation_config=settings.validation,
    )
    return AppRuntime(
        settings=settings,
        embedder=embedder,
        reranker=reranker,
        qdrant_store=qdrant,
        bm25_store=bm25,
        retriever=retriever,
        generator=generator,
        models_loaded=True,
    )


_UI_HTML_PATH = Path(__file__).resolve().parent / "static" / "index.html"


def _load_ui_html() -> str:
    return _UI_HTML_PATH.read_text(encoding="utf-8")


def _answer_question(rt: AppRuntime, question: str, mode: Any, top_k: int) -> Any:
    """Answer each independent sub-question separately, then combine the results."""
    parts = split_multipart_query(question)
    if any(subquery_requires_full_query(p) for p in parts[1:]):
        parts = [question]  # A follow-up depends on earlier context, so keep it together.

    results = []
    for part in parts:
        hits, _, _ = retrieve_with_multipart(rt.retriever, part, mode=mode, top_k=top_k)
        result = rt.generator.generate_answer(part, hits)
        if result.provider_error:
            return result
        results.append(result)

    ok = [not (r.abstained or r.validation_rejected) for r in results]
    if len(results) == 1 or not any(ok):
        return results[0]

    answers: list[str] = []
    missing: list[str] = []
    claims: list[Any] = []
    citations: dict[str, Any] = {}
    for part, result, good in zip(parts, results, ok, strict=True):
        if not good:
            answers.append(f"I don't know based on the documents: {part}")
            missing.append(part)
            continue
        answers.append(result.answer)
        missing.extend(result.missing_info)
        claims.extend(result.claims)
        citations.update({c.chunk_id: c for c in result.citations})

    good_results = [r for r, good in zip(results, ok, strict=True) if good]
    return good_results[0].model_copy(
        update={
            "answer": " ".join(answers),
            "claims": claims,
            "citations": list(citations.values()),
            "missing_info": missing,
            "confidence": min(r.confidence for r in good_results),
        }
    )


def create_app(
    *,
    runtime: AppRuntime | None = None,
    runtime_factory: Callable[[Settings], AppRuntime] | None = None,
    ingest_fn: Callable[[AppRuntime, bool], IngestResponse] | None = None,
) -> FastAPI:
    """Create the FastAPI app with optional runtime injection for offline testing."""

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        owns_runtime = runtime is None
        if runtime is not None:
            app_instance.state.runtime = runtime
        else:
            settings = load_settings()
            setup_logging(
                level=settings.logging.level,
                log_file=settings.logging.log_file,
                json_format=settings.logging.json_format,
            )
            factory = runtime_factory or _build_default_runtime
            app_instance.state.runtime = factory(settings)
            logger.info("API runtime initialized (models loaded once at startup).")
        try:
            yield
        finally:
            if owns_runtime:
                rt: AppRuntime | None = getattr(app_instance.state, "runtime", None)
                if rt is not None:
                    rt.close()

    api = FastAPI(
        title="Cited & Validated RAG API",
        version="0.1.0",
        lifespan=lifespan,
    )

    def get_runtime(request: Request) -> AppRuntime:
        rt: AppRuntime | None = getattr(request.app.state, "runtime", None)
        if rt is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Service runtime is not initialized.",
            )
        return rt

    def verify_ingest_token(
        rt: AppRuntime = Depends(get_runtime),  # noqa: B008
        x_ingest_token: str | None = Header(default=None, alias="X-Ingest-Token"),
    ) -> None:
        expected = rt.settings.env.ingest_api_token
        if not expected:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Ingest endpoint is disabled (INGEST_API_TOKEN not configured).",
            )
        if not x_ingest_token or not hmac.compare_digest(x_ingest_token, expected):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing X-Ingest-Token header.",
            )

    @api.get("/", response_class=HTMLResponse, include_in_schema=False)
    def web_ui() -> HTMLResponse:
        return HTMLResponse(content=_load_ui_html())

    @api.get("/health", response_model=HealthResponse)
    def health(rt: AppRuntime = Depends(get_runtime)) -> HealthResponse:  # noqa: B008
        q_points = rt.qdrant_store.count()
        b_chunks = rt.bm25_store.count()
        is_ok = rt.models_loaded and q_points > 0 and b_chunks > 0 and q_points == b_chunks
        return HealthResponse(
            status="ok" if is_ok else "degraded",
            models_loaded=rt.models_loaded,
            qdrant_points=q_points,
            bm25_chunks=b_chunks,
            llm_provider=rt.generator.provider.provider_name,
            llm_model=rt.generator.provider.model_name,
            ingest_in_progress=rt.ingest_lock.locked(),
        )

    @api.post("/query", response_model=QueryResponse)
    def query_endpoint(
        payload: QueryRequest,
        rt: AppRuntime = Depends(get_runtime),  # noqa: B008
    ) -> QueryResponse | JSONResponse:
        t0 = time.perf_counter()
        try:
            gen = _answer_question(rt, payload.question, payload.mode, payload.top_k)
        except Exception:
            logger.exception("Unhandled error in /query")
            total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            err_body = QueryResponse(
                status="provider_error",
                answer="Internal retrieval or generation error.",
                citations=[],
                confidence=0.0,
                latency_ms=total_ms,
                mode=payload.mode,
                missing_info=[],
                error_code="internal_error",
            )
            return JSONResponse(status_code=500, content=err_body.model_dump())
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if gen.provider_error:
            http_status, err_code, safe_msg = _classify_provider_error(gen.provider_error)
            err_body = QueryResponse(
                status="provider_error",
                answer=safe_msg,
                citations=[],
                confidence=0.0,
                latency_ms=total_ms,
                mode=payload.mode,
                missing_info=[],
                error_code=err_code,
            )
            return JSONResponse(status_code=http_status, content=err_body.model_dump())

        if gen.validation_rejected:
            return QueryResponse(
                status="validation_rejected",
                answer=gen.answer,
                citations=[],
                confidence=0.0,
                latency_ms=total_ms,
                mode=payload.mode,
                missing_info=gen.missing_info,
                error_code="validation_rejected",
            )

        if gen.abstained:
            return QueryResponse(
                status="abstained",
                answer=gen.answer,
                citations=[],
                confidence=gen.confidence,
                latency_ms=total_ms,
                mode=payload.mode,
                missing_info=gen.missing_info,
            )

        return QueryResponse(
            status="answered",
            answer=gen.answer,
            citations=gen.citations,
            confidence=gen.confidence,
            latency_ms=total_ms,
            mode=payload.mode,
            missing_info=gen.missing_info,
        )

    @api.post(
        "/ingest",
        response_model=IngestResponse,
        dependencies=[Depends(verify_ingest_token)],
    )
    def ingest_endpoint(
        payload: IngestRequest | None = None,
        rt: AppRuntime = Depends(get_runtime),  # noqa: B008
    ) -> IngestResponse:
        if not rt.ingest_lock.acquire(blocking=False):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="An ingestion job is already running.",
            )
        try:
            req = payload or IngestRequest()
            runner = ingest_fn or (
                lambda runtime_obj, force: _run_idempotent_ingest(
                    runtime_obj, force_reembed=force
                )
            )
            return runner(rt, req.force_reembed)
        except RuntimeError as exc:
            if "already accessed by another instance" in str(exc).lower():
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Local Qdrant store is locked by another process.",
                ) from exc
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Ingestion failed.",
            ) from exc
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Required ingestion input file was not found.",
            ) from exc
        finally:
            rt.ingest_lock.release()

    return api


app = create_app()