"""Phase 8 FastAPI integration tests using MockLLMProvider (no live calls)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from fastapi.testclient import TestClient

from rag.api.app import AppRuntime, create_app
from rag.api.schemas import IngestResponse
from rag.config import (
    DEFAULT_CONFIG_PATH,
    PROJECT_ROOT,
    EnvSecrets,
    GenerationConfig,
    RetrievalConfig,
    ValidationConfig,
    load_settings,
)
from rag.generation.generator import RAGGenerator
from rag.llm.mock_provider import MockLLMProvider
from rag.llm.schemas import Claim, GeneratedAnswerSchema
from rag.retrieval.retriever import HybridRetriever
from rag.store.qdrant_store import ScoredChunk


def _sample_chunk() -> ScoredChunk:
    return ScoredChunk(
        chunk_id="cid-t10",
        doc_id="gen_ai_as_a_general_purpose_technology",
        title="Generative AI as a GPT",
        year=2026,
        section="5. Empirical Evaluation",
        page=19,
        end_page=19,
        chunk_type="table",
        token_count=80,
        text=(
            "Table 10. Projected generative AI disruption index by occupation (2030).\n"
            "| Occupation | Exposure E j (%) | Adoption A j,2030 (%) | DI j,2030 |\n"
            "| --- | --- | --- | --- |\n"
            "| Logistics managers | 95 | 60 | 0.77 |"
        ),
        prefixed_text=(
            "[Generative AI as a GPT (2026) | 5. Empirical Evaluation]\n"
            "Table 10. Projected generative AI disruption index by occupation (2030).\n"
            "| Occupation | Exposure E j (%) | Adoption A j,2030 (%) | DI j,2030 |\n"
            "| --- | --- | --- | --- |\n"
            "| Logistics managers | 95 | 60 | 0.77 |"
        ),
        score=0.95,
        rank=1,
        source="reranked",
    )


class _FakeBM25:
    def __init__(self, chunks: list[ScoredChunk]) -> None:
        self._chunks = chunks

    def count(self) -> int:
        return len(self._chunks)

    def search(self, query: str, top_k: int = 30) -> list[ScoredChunk]:
        return self._chunks[:top_k]


class _FakeQdrant:
    def __init__(self, chunks: list[ScoredChunk]) -> None:
        self._chunks = chunks
        self.closed = False

    def count(self) -> int:
        return len(self._chunks)

    def search(self, qvec: np.ndarray, top_k: int = 30) -> list[ScoredChunk]:
        return self._chunks[:top_k]

    def close(self) -> None:
        self.closed = True


class _FakeEmbedder:
    def embed_query(self, query: str) -> np.ndarray:
        return np.zeros((4,), dtype=np.float32)


class _FakeReranker:
    def rerank(
        self, query: str, candidates: list[ScoredChunk], top_k: int = 5
    ) -> list[ScoredChunk]:
        return candidates[:top_k]


def _make_runtime(
    provider: Any,
    *,
    ingest_token: str | None = "secret-ingest-token",
) -> AppRuntime:
    base = load_settings(config_path=DEFAULT_CONFIG_PATH, project_root=PROJECT_ROOT)
    settings = base.model_copy(
        update={
            "env": EnvSecrets(
                llm_provider="mock",
                ingest_api_token=ingest_token,
            )
        }
    )
    chunks = [_sample_chunk()]
    bm25 = _FakeBM25(chunks)
    qdrant = _FakeQdrant(chunks)
    retriever = HybridRetriever(
        bm25_store=bm25,  # type: ignore[arg-type]
        qdrant_store=qdrant,  # type: ignore[arg-type]
        embedder=_FakeEmbedder(),  # type: ignore[arg-type]
        retrieval_config=RetrievalConfig(
            bm25_top_k=5, vector_top_k=5, hybrid_top_k=5, rrf_k=60, rerank_top_k=5
        ),
        reranker=_FakeReranker(),  # type: ignore[arg-type]
    )
    generator = RAGGenerator(
        provider=provider,
        generation_config=GenerationConfig(),
        validation_config=ValidationConfig(),
    )
    return AppRuntime(
        settings=settings,
        embedder=_FakeEmbedder(),
        reranker=_FakeReranker(),
        qdrant_store=qdrant,  # type: ignore[arg-type]
        bm25_store=bm25,  # type: ignore[arg-type]
        retriever=retriever,
        generator=generator,
        models_loaded=True,
    )


def test_health_and_single_load_lifespan() -> None:
    factory_calls = 0

    def factory(_settings: Any) -> AppRuntime:
        nonlocal factory_calls
        factory_calls += 1
        return _make_runtime(MockLLMProvider())

    app = create_app(runtime_factory=factory)
    with TestClient(app) as client:
        r1 = client.get("/health")
        r2 = client.get("/health")
        assert r1.status_code == 200
        assert r2.status_code == 200
        body = r1.json()
        assert body["status"] == "ok"
        assert body["models_loaded"] is True
        assert body["qdrant_points"] == 1
        assert body["bm25_chunks"] == 1
        assert body["ingest_in_progress"] is False
    assert factory_calls == 1


def test_query_input_validation_limits_length_and_schema() -> None:
    app = create_app(runtime=_make_runtime(MockLLMProvider()))
    with TestClient(app) as client:
        assert client.post("/query", json={"question": "hi"}).status_code == 422
        assert client.post("/query", json={"question": "   "}).status_code == 422
        assert client.post("/query", json={"question": "x" * 1001}).status_code == 422
        assert (
            client.post("/query", json={"question": "valid?", "mode": "bad_mode"}).status_code
            == 422
        )
        assert (
            client.post("/query", json={"question": "valid?", "extra": 1}).status_code == 422
        )


def test_query_returns_safe_json_on_unexpected_exception() -> None:
    rt = _make_runtime(MockLLMProvider())

    def _boom(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("secret-internal-trace")

    rt.retriever.retrieve = _boom  # type: ignore[method-assign]
    app = create_app(runtime=rt)
    with TestClient(app) as client:
        resp = client.post("/query", json={"question": "What happened in 2024?"})
    assert resp.status_code == 500
    body = resp.json()
    assert body["status"] == "provider_error"
    assert body["error_code"] == "internal_error"
    assert "secret-internal-trace" not in resp.text


def test_query_returns_distinct_answered_abstained_and_validation_rejected() -> None:
    # 1. Answered
    good_provider = MockLLMProvider(
        responses=[
            GeneratedAnswerSchema(
                answer="Logistics managers have a projected 2030 Disruption Index of 0.77.",
                claims=[
                    Claim(
                        text="Logistics managers have a projected 2030 Disruption Index of 0.77.",
                        chunk_ids=["cid-t10"],
                    )
                ],
                confidence=0.94,
            )
        ]
    )
    with TestClient(create_app(runtime=_make_runtime(good_provider))) as client:
        resp = client.post("/query", json={"question": "What is logistics managers' 2030 DI?"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "answered"
        assert "0.77" in data["answer"]
        assert data["citations"][0]["page"] == 19
        assert "Logistics managers" in data["citations"][0]["snippet"]
        assert data["confidence"] == 0.94
        assert data["latency_ms"] >= 0.0

    # 2. Abstained
    abstain_provider = MockLLMProvider(
        responses=[
            GeneratedAnswerSchema(
                answer="I don't know based on the documents.",
                claims=[],
                abstained=True,
                missing_info=["Job losses in India are not in the corpus."],
                confidence=0.0,
            )
        ]
    )
    with TestClient(create_app(runtime=_make_runtime(abstain_provider))) as client:
        resp = client.post("/query", json={"question": "Job losses in India?"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "abstained"
        assert data["citations"] == []

    # 3. Validation rejected
    bad_ans = GeneratedAnswerSchema(
        answer="Logistics managers have a projected 2030 Disruption Index of 0.99.",
        claims=[
            Claim(
                text="Logistics managers have a projected 2030 Disruption Index of 0.99.",
                chunk_ids=["cid-t10"],
            )
        ],
        confidence=0.9,
    )
    with TestClient(
        create_app(runtime=_make_runtime(MockLLMProvider(responses=[bad_ans, bad_ans])))
    ) as client:
        resp = client.post("/query", json={"question": "What is logistics managers' 2030 DI?"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "validation_rejected"
        assert data["error_code"] == "validation_rejected"
        assert data["citations"] == []


def test_query_provider_errors_return_503_and_429_without_leaking_secrets() -> None:
    secret_key = "AIzaSySUPERSECRETKEY1234567890ABCDEF"

    class _UnavailableProvider:
        provider_name = "gemini"
        model_name = "gemini-3.6-flash"
        is_mock = False

        def generate(self, system_prompt: str, user_prompt: str) -> None:
            raise RuntimeError(f"503 UNAVAILABLE upstream key={secret_key}")

    class _QuotaProvider:
        provider_name = "gemini"
        model_name = "gemini-3.6-flash"
        is_mock = False

        def generate(self, system_prompt: str, user_prompt: str) -> None:
            raise RuntimeError(f"429 RESOURCE_EXHAUSTED daily quota key={secret_key}")

    with TestClient(create_app(runtime=_make_runtime(_UnavailableProvider()))) as client:
        r503 = client.post("/query", json={"question": "Any valid question?"})
        assert r503.status_code == 503
        body = r503.json()
        assert body["status"] == "provider_error"
        assert body["error_code"] == "provider_unavailable"
        assert secret_key not in r503.text
        assert "upstream" not in r503.text

    with TestClient(create_app(runtime=_make_runtime(_QuotaProvider()))) as client:
        r429 = client.post("/query", json={"question": "Any valid question?"})
        assert r429.status_code == 429
        body = r429.json()
        assert body["status"] == "provider_error"
        assert body["error_code"] == "provider_quota_exceeded"
        assert secret_key not in r429.text


def test_ingest_token_protection_and_concurrency_lock(tmp_path: Path) -> None:
    # Disabled when token not configured.
    no_tok_rt = _make_runtime(MockLLMProvider(), ingest_token=None)
    with TestClient(create_app(runtime=no_tok_rt)) as client:
        assert client.post("/ingest", json={}).status_code == 503

    # Protected by X-Ingest-Token + blocks concurrent runs with 409.
    rt = _make_runtime(MockLLMProvider(), ingest_token="top-secret-token")

    def fake_ingest(_rt: AppRuntime, _force: bool) -> IngestResponse:
        return IngestResponse(
            status="completed",
            chunks_total=10,
            qdrant_upserted=10,
            qdrant_deleted_stale=0,
            bm25_total=10,
            cache_hits=10,
            reembedded=0,
            latency_ms=12.5,
        )

    app = create_app(runtime=rt, ingest_fn=fake_ingest)
    with TestClient(app) as client:
        assert client.post("/ingest", json={}).status_code == 401
        assert (
            client.post("/ingest", json={}, headers={"X-Ingest-Token": "wrong"}).status_code == 401
        )

        # Simulate an active ingest holding the lock -> must return 409 Conflict.
        assert rt.ingest_lock.acquire(blocking=False)
        try:
            r409 = client.post(
                "/ingest", json={}, headers={"X-Ingest-Token": "top-secret-token"}
            )
            assert r409.status_code == 409
        finally:
            rt.ingest_lock.release()

        ok = client.post("/ingest", json={}, headers={"X-Ingest-Token": "top-secret-token"})
        assert ok.status_code == 200
        assert ok.json()["status"] == "completed"
        assert ok.json()["chunks_total"] == 10


def test_web_ui_served_at_root_and_meets_constraints() -> None:
    app = create_app(runtime=_make_runtime(MockLLMProvider()))
    with TestClient(app) as client:
        resp = client.get("/")
        assert resp.status_code == 200
        assert "text/html" in resp.headers["content-type"]
        html = resp.text

        # Required controls and defaults
        assert 'id="question"' in html
        assert 'id="ask-btn"' in html
        assert 'id="mode"' in html
        assert 'value="hybrid_rerank" selected' in html
        assert 'id="top-k"' in html
        assert '<meta name="color-scheme" content="light dark">' in html
        assert "light-dark(" in html

        # 5 example questions present
        assert "What percentage of organizations reported using AI in 2024?" in html
        assert "What is logistics managers' projected 2030 Disruption Index?" in html
        assert "What weights does the paper use in the index?" in html
        assert "How many hours per week did generative AI users save on average?" in html
        assert "What is the paper's estimate for job losses in India?" in html

        # Safety: textContent only (no innerHTML), no ingest controls or API keys
        assert "innerHTML" not in html
        assert "outerHTML" not in html
        assert "/ingest" not in html
        assert "X-Ingest-Token" not in html
        assert "GEMINI_API_KEY" not in html
