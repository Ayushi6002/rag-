"""Phase 1 tests for typed configuration loading and invariants."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from rag.config import (
    DEFAULT_CONFIG_PATH,
    PROJECT_ROOT,
    ChunkingConfig,
    ModelsConfig,
    load_settings,
)


def test_load_default_settings_resolves_seed_pdf_with_spaces() -> None:
    settings = load_settings(config_path=DEFAULT_CONFIG_PATH, project_root=PROJECT_ROOT)

    assert settings.paths.seed_pdf.name == "gen ai as a general purpose technology.pdf"
    assert settings.paths.seed_pdf.exists(), f"Seed PDF missing at {settings.paths.seed_pdf}"
    assert settings.paths.seed_pdf.stat().st_size > 0


def test_chunking_defaults_respect_512_token_model_limit() -> None:
    settings = load_settings(config_path=DEFAULT_CONFIG_PATH, project_root=PROJECT_ROOT)

    assert settings.chunking.target_min_tokens == 300
    assert settings.chunking.target_max_tokens == 400
    assert settings.chunking.hard_max_tokens == 420
    assert 0.10 <= settings.chunking.overlap_ratio <= 0.15
    assert settings.chunking.hard_max_tokens < settings.models.embedding_max_tokens
    assert settings.chunking.hard_max_tokens < settings.models.reranker_max_tokens


def test_chunking_rejects_oversized_hard_max() -> None:
    with pytest.raises(ValidationError):
        ChunkingConfig(target_min_tokens=300, target_max_tokens=400, hard_max_tokens=450)


def test_chunking_rejects_inverted_target_range() -> None:
    with pytest.raises(ValidationError):
        ChunkingConfig(target_min_tokens=410, target_max_tokens=350, hard_max_tokens=420)


def test_bge_query_instruction_applied_to_queries_only() -> None:
    models = ModelsConfig()
    formatted = models.format_query_for_embedding("What is the 2030 Disruption Index?")
    assert formatted.startswith("Represent this sentence for searching relevant passages: ")
    assert formatted.endswith("What is the 2030 Disruption Index?")

    non_bge = ModelsConfig(embedding_model="sentence-transformers/all-MiniLM-L6-v2")
    assert non_bge.format_query_for_embedding("hello world") == "hello world"


def test_env_overrides_provider_and_gemini_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "LLM_PROVIDER=mock\nGEMINI_API_KEY=test-key\nGEMINI_MODEL=gemini-3.8-flash\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)

    settings = load_settings(
        config_path=DEFAULT_CONFIG_PATH,
        env_path=env_file,
        project_root=PROJECT_ROOT,
    )
    assert settings.active_llm_provider == "mock"
    assert settings.env.gemini_api_key == "test-key"
    assert settings.env.gemini_model == "gemini-3.8-flash"


def test_server_env_overrides_dotenv_gemini_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "GEMINI_API_KEY=fake-offline-key\nGEMINI_MODEL=gemini-3.6-flash\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.8-flash")
    monkeypatch.delenv("LLM_PROVIDER", raising=False)

    settings = load_settings(
        config_path=DEFAULT_CONFIG_PATH,
        env_path=env_file,
        project_root=PROJECT_ROOT,
    )
    assert settings.env.gemini_model == "gemini-3.8-flash"


def test_gemini_provider_configures_http_timeout_in_milliseconds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    class FakeClient:
        def __init__(self, *, api_key: str, http_options: object = None) -> None:
            captured["has_key"] = bool(api_key)
            captured["http_options"] = http_options

    import rag.llm.gemini_provider as gp

    monkeypatch.setattr(gp.genai, "Client", FakeClient)
    provider = gp.GeminiProvider(
        api_key="fake-offline-key",
        model_name="gemini-3.6-flash",
        timeout_seconds=45,
    )
    assert provider.model_name == "gemini-3.6-flash"
    assert captured["has_key"] is True
    http_opts = captured["http_options"]
    assert getattr(http_opts, "timeout", None) == 45000


def test_single_doc_config_uses_separate_paths_and_seed_only() -> None:
    settings = load_settings(
        config_path=DEFAULT_CONFIG_PATH,
        env_path=PROJECT_ROOT / ".env",
        project_root=PROJECT_ROOT,
    )
    assert settings.corpus.seed_only is True
    assert settings.corpus.seed_doc_id == "gen_ai_as_a_general_purpose_technology"
    assert "single_doc" in str(settings.paths.chunks_dir)
    assert "single_doc" in str(settings.paths.qdrant_dir)
    assert "single_doc" in str(settings.paths.bm25_index_path)
