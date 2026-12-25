"""LLMProvider protocol and config-driven factory."""

from __future__ import annotations

from typing import Protocol

from rag.config import Settings
from rag.llm.schemas import LLMResponse


class LLMProvider(Protocol):
    """Swappable interface implemented by GeminiProvider and MockLLMProvider."""

    provider_name: str
    model_name: str
    is_mock: bool

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        call_counter: object | None = None,
    ) -> LLMResponse:
        """Generate a structured, schema-validated answer."""
        ...


def build_llm_provider(settings: Settings) -> LLMProvider:
    """Instantiate the active LLMProvider from settings/.env (never logs secrets)."""
    from rag.llm.gemini_provider import GeminiProvider
    from rag.llm.mock_provider import MockLLMProvider

    provider = settings.active_llm_provider
    if provider == "mock":
        return MockLLMProvider()
    if provider == "gemini":
        api_key = settings.env.gemini_api_key
        model = settings.env.gemini_model or "gemini-3.8-flash"
        if not api_key or api_key == "your_gemini_api_key_here":
            raise RuntimeError(
                "GEMINI_API_KEY is not configured in .env. Set LLM_PROVIDER=mock for offline tests."
            )
        return GeminiProvider(
            api_key=api_key,
            model_name=model,
            temperature=settings.llm.temperature,
            max_output_tokens=settings.llm.max_output_tokens,
            timeout_seconds=settings.llm.timeout_seconds,
            max_api_retries=settings.llm.max_api_retries,
        )
    raise ValueError(f"Unsupported LLM_PROVIDER: {provider!r}")
