"""LLMProvider protocol and config-driven factory."""

from __future__ import annotations

from typing import Any, Protocol

from rag.config import Settings
from rag.llm.schemas import LLMResponse


class LLMProvider(Protocol):
    """Swappable interface implemented by Gemini, Groq, and Mock providers."""

    provider_name: str
    model_name: str
    is_mock: bool

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        call_counter: Any = None,
    ) -> LLMResponse:
        """Generate a structured, schema-validated answer.

        ``call_counter`` is provider-specific (each provider defines its own
        per-question call-budget type), so the protocol accepts ``Any`` here;
        providers narrow it to their own counter class.
        """
        ...


def build_llm_provider(settings: Settings) -> LLMProvider:
    """Instantiate the active LLMProvider from settings/.env (never logs secrets)."""
    from rag.llm.gemini_provider import GeminiProvider
    from rag.llm.groq_provider import GROQ_DEFAULT_MODEL, GroqProvider
    from rag.llm.mock_provider import MockLLMProvider

    provider = settings.active_llm_provider
    if provider == "mock":
        return MockLLMProvider()
    if provider == "groq":
        api_key = settings.env.groq_api_key
        model = settings.env.groq_model or GROQ_DEFAULT_MODEL
        if not api_key or api_key == "your_groq_api_key_here":
            raise RuntimeError(
                "GROQ_API_KEY is not configured in .env. Set LLM_PROVIDER=mock for offline tests."
            )
        return GroqProvider(
            api_key=api_key,
            model_name=model,
            temperature=settings.llm.temperature,
            max_output_tokens=settings.llm.max_output_tokens,
            timeout_seconds=settings.llm.timeout_seconds,
            max_api_retries=settings.llm.max_api_retries,
        )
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
    if provider == "ollama":
        from rag.llm.ollama_provider import OllamaProvider

        if not settings.env.ollama_api_key or not settings.env.ollama_url:
            raise RuntimeError("Set OLLAMA_API_KEY and OLLAMA_URL in .env.")
        return OllamaProvider(
            api_key=settings.env.ollama_api_key,
            url=settings.env.ollama_url,
            temperature=settings.llm.temperature,
            max_output_tokens=settings.llm.max_output_tokens,
            timeout_seconds=settings.llm.timeout_seconds,
        )
    raise ValueError(f"Unsupported LLM_PROVIDER: {provider!r}")
