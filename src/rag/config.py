"""Typed configuration loader combining config.yaml and .env secrets."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, model_validator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"


def to_project_relative(path: Path | str, project_root: Path = PROJECT_ROOT) -> str:
    """Convert path to a POSIX string relative to project_root when possible."""
    resolved = Path(path).resolve()
    root_resolved = project_root.resolve()
    try:
        return resolved.relative_to(root_resolved).as_posix()
    except ValueError:
        return str(resolved)


def resolve_project_path(path: Path | str, project_root: Path = PROJECT_ROOT) -> Path:
    """Resolve a stored relative path against project_root (absolute paths kept as-is)."""
    p = Path(path)
    return p if p.is_absolute() else (project_root / p).resolve()


class PathsConfig(BaseModel):
    """Filesystem paths resolved with pathlib (spaces preserved verbatim)."""

    model_config = ConfigDict(extra="forbid")

    raw_dir: Path
    seed_pdf: Path
    extracted_dir: Path
    chunks_dir: Path
    qdrant_dir: Path
    bm25_index_path: Path
    corpus_manifest: Path
    log_dir: Path

    def resolve_from(self, root: Path) -> PathsConfig:
        """Return a copy with relative paths resolved against project root."""

        def _abs(p: Path) -> Path:
            return p if p.is_absolute() else (root / p).resolve()

        return PathsConfig(
            raw_dir=_abs(self.raw_dir),
            seed_pdf=_abs(self.seed_pdf),
            extracted_dir=_abs(self.extracted_dir),
            chunks_dir=_abs(self.chunks_dir),
            qdrant_dir=_abs(self.qdrant_dir),
            bm25_index_path=_abs(self.bm25_index_path),
            corpus_manifest=_abs(self.corpus_manifest),
            log_dir=_abs(self.log_dir),
        )


class ModelsConfig(BaseModel):
    """Embedding and reranker model configuration."""

    model_config = ConfigDict(extra="forbid")

    embedding_model: str = "BAAI/bge-base-en-v1.5"
    embedding_device: str = "cpu"
    embedding_max_tokens: int = Field(default=512, ge=1, le=8192)
    bge_query_instruction: str = "Represent this sentence for searching relevant passages: "
    normalize_embeddings: bool = True

    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker_device: str = "cpu"
    reranker_max_tokens: int = Field(default=512, ge=1, le=8192)

    def format_query_for_embedding(self, query: str) -> str:
        """Apply the BGE query instruction to queries only (never passages)."""
        stripped = query.strip()
        if "bge" in self.embedding_model.lower() and self.bge_query_instruction:
            return f"{self.bge_query_instruction}{stripped}"
        return stripped


class ChunkingConfig(BaseModel):
    """Token-bounded section-aware chunking settings."""

    model_config = ConfigDict(extra="forbid")

    target_min_tokens: int = Field(default=300, ge=50, le=420)
    target_max_tokens: int = Field(default=400, ge=50, le=420)
    hard_max_tokens: int = Field(default=420, ge=50, le=420)
    overlap_ratio: float = Field(default=0.12, ge=0.10, le=0.15)

    @model_validator(mode="after")
    def validate_token_bounds(self) -> ChunkingConfig:
        if self.target_min_tokens > self.target_max_tokens:
            raise ValueError("target_min_tokens must be <= target_max_tokens")
        if self.target_max_tokens > self.hard_max_tokens:
            raise ValueError("target_max_tokens must be <= hard_max_tokens")
        return self


class VectorStoreConfig(BaseModel):
    """Local Qdrant vector store settings."""

    model_config = ConfigDict(extra="forbid")

    collection_name: str = "rag_documents"
    distance_metric: Literal["Cosine", "Dot", "Euclid"] = "Cosine"


class RetrievalConfig(BaseModel):
    """BM25, vector, RRF hybrid, and reranker retrieval settings."""

    model_config = ConfigDict(extra="forbid")

    bm25_top_k: int = Field(default=30, ge=1)
    vector_top_k: int = Field(default=30, ge=1)
    hybrid_top_k: int = Field(default=30, ge=1)
    rrf_k: int = Field(default=60, ge=1)
    rerank_top_k: int = Field(default=5, ge=1)

    @model_validator(mode="after")
    def validate_top_k(self) -> RetrievalConfig:
        if self.rerank_top_k > self.hybrid_top_k:
            raise ValueError("rerank_top_k must be <= hybrid_top_k")
        return self


class LLMConfig(BaseModel):
    """Swappable LLM provider configuration (secrets loaded from .env)."""

    model_config = ConfigDict(extra="forbid")

    default_provider: Literal["gemini", "groq", "mock"] = "gemini"
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_output_tokens: int = Field(default=1024, ge=64, le=8192)
    timeout_seconds: int = Field(default=60, ge=5, le=300)
    request_delay_seconds: float = Field(default=2.0, ge=0.0, le=60.0)
    max_api_retries: int = Field(default=2, ge=0, le=5)


class GenerationConfig(BaseModel):
    """Answer generation and fallback rules."""

    model_config = ConfigDict(extra="forbid")

    fallback_answer: str = "I don't know based on the documents."
    max_retries: int = Field(default=1, ge=0, le=3)


class ValidationConfig(BaseModel):
    """Output validation thresholds."""

    model_config = ConfigDict(extra="forbid")

    enforce_citation_ids: bool = True
    enforce_numeric_grounding: bool = True
    min_claim_support_overlap: float = Field(default=0.25, ge=0.0, le=1.0)


class APIConfig(BaseModel):
    """FastAPI server settings."""

    model_config = ConfigDict(extra="forbid")

    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)


class LoggingConfig(BaseModel):
    """Logging configuration."""

    model_config = ConfigDict(extra="forbid")

    level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    json_format: bool = False
    log_file: Path = Path("logs/rag.log")


class EnvSecrets(BaseModel):
    """Runtime secrets and overrides loaded exclusively from environment / .env."""

    model_config = ConfigDict(extra="forbid")

    llm_provider: str | None = None
    gemini_api_key: str | None = None
    gemini_model: str | None = None
    ollama_api_key: str | None = None
    ollama_url: str | None = None
    groq_api_key: str | None = None
    groq_model: str | None = None
    ingest_api_token: str | None = None
    log_level: str | None = None


class Settings(BaseModel):
    """Complete typed settings object for the RAG system."""

    model_config = ConfigDict(extra="forbid")

    paths: PathsConfig
    models: ModelsConfig
    chunking: ChunkingConfig
    vector_store: VectorStoreConfig
    retrieval: RetrievalConfig
    llm: LLMConfig
    generation: GenerationConfig
    validation: ValidationConfig
    api: APIConfig
    logging: LoggingConfig
    env: EnvSecrets = Field(default_factory=EnvSecrets)

    @model_validator(mode="after")
    def validate_model_chunk_budget(self) -> Settings:
        if self.chunking.hard_max_tokens >= self.models.embedding_max_tokens:
            raise ValueError(
                f"chunking.hard_max_tokens ({self.chunking.hard_max_tokens}) must be < "
                f"models.embedding_max_tokens ({self.models.embedding_max_tokens}) to leave "
                "headroom for special tokens and prefixes."
            )
        if self.chunking.hard_max_tokens >= self.models.reranker_max_tokens:
            raise ValueError(
                f"chunking.hard_max_tokens ({self.chunking.hard_max_tokens}) must be < "
                f"models.reranker_max_tokens ({self.models.reranker_max_tokens}) to leave "
                "headroom for the query + chunk pair."
            )
        return self

    @property
    def active_llm_provider(self) -> str:
        """Return effective LLM provider from .env override or config.yaml default."""
        return (self.env.llm_provider or self.llm.default_provider).strip().lower()


def load_yaml_config(config_path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Read and parse config.yaml into a dictionary."""
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {config_path}, got {type(raw).__name__}")
    return raw


def load_settings(
    config_path: Path = DEFAULT_CONFIG_PATH,
    env_path: Path = DEFAULT_ENV_PATH,
    project_root: Path = PROJECT_ROOT,
) -> Settings:
    """Load config.yaml merged with .env secrets and validate invariants.

    Precedence for env keys (GEMINI_MODEL, GEMINI_API_KEY, GROQ_MODEL, GROQ_API_KEY,
    LLM_PROVIDER, INGEST_API_TOKEN, LOG_LEVEL):
    server process environment > .env file > config.yaml > hardcoded default.
    """
    if env_path.exists():
        # override=False ensures server/container environment variables take precedence.
        load_dotenv(dotenv_path=env_path, override=False)

    data = load_yaml_config(config_path)
    settings = Settings.model_validate(data)

    resolved_paths = settings.paths.resolve_from(project_root)
    log_file = settings.logging.log_file
    if not log_file.is_absolute():
        log_file = (project_root / log_file).resolve()

    env_secrets = EnvSecrets(
        llm_provider=os.getenv("LLM_PROVIDER") or None,
        gemini_api_key=os.getenv("GEMINI_API_KEY") or None,
        gemini_model=os.getenv("GEMINI_MODEL") or None,
        ollama_api_key=os.getenv("OLLAMA_API_KEY") or None,
        ollama_url=os.getenv("OLLAMA_URL") or None,
        groq_api_key=os.getenv("GROQ_API_KEY") or None,
        groq_model=os.getenv("GROQ_MODEL") or None,
        ingest_api_token=os.getenv("INGEST_API_TOKEN") or None,
        log_level=os.getenv("LOG_LEVEL") or None,
    )

    effective_level = (env_secrets.log_level or settings.logging.level).upper()
    updated_logging = settings.logging.model_copy(
        update={"log_file": log_file, "level": effective_level}
    )

    return settings.model_copy(
        update={
            "paths": resolved_paths,
            "logging": updated_logging,
            "env": env_secrets,
        }
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached singleton settings loader for runtime use."""
    return load_settings()
