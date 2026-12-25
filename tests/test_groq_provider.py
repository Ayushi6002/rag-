"""Offline tests for GroqProvider. No test in this module opens a socket."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import httpx
import pytest

import rag.llm.groq_provider as gq
from rag.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_settings
from rag.llm.gemini_provider import GeminiProvider
from rag.llm.provider import build_llm_provider
from rag.llm.schemas import LLMResponse

_ANSWER = {
    "answer": "ok",
    "claims": [],
    "abstained": False,
    "missing_info": [],
    "confidence": 0.5,
}


def _success_response() -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [{"message": {"role": "assistant", "content": json.dumps(_ANSWER)}}],
            "usage": {
                "prompt_tokens": 3,
                "completion_tokens": 4,
                "total_tokens": 7,
            },
        },
        request=httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions"),
    )


def _error_response(status_code: int, message: str, *, api_key: str = "") -> httpx.Response:
    body = {
        "error": {
            "message": message,
            "type": "rate_limit_error",
        }
    }
    if api_key:
        body["error"]["message"] = f"{message} key={api_key} Authorization: Bearer {api_key}"
    return httpx.Response(
        status_code,
        json=body,
        headers={"retry-after": "1", "set-cookie": "session=secret"},
        request=httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions"),
    )


class _FakeClient:
    def __init__(self, **kwargs: object) -> None:
        self.kwargs = kwargs
        self.posts: list[tuple[str, dict[str, object]]] = []
        self._responses: list[httpx.Response] = list(kwargs.get("scripted", []))  # type: ignore[arg-type]

    def post(self, url: str, json: dict[str, object] | None = None) -> httpx.Response:
        self.posts.append((url, dict(json or {})))
        if not self._responses:
            raise AssertionError("Fake Groq client received an unexpected request.")
        return self._responses.pop(0)


def _install_fake_client(
    monkeypatch: pytest.MonkeyPatch,
    responses: list[httpx.Response],
) -> list[_FakeClient]:
    created: list[_FakeClient] = []

    class ScriptedClient(_FakeClient):
        def __init__(self, **kwargs: object) -> None:
            super().__init__(scripted=list(responses), **kwargs)
            created.append(self)

    monkeypatch.setattr(gq.httpx, "Client", ScriptedClient)
    monkeypatch.setattr(gq.time, "sleep", lambda _seconds: None)
    return created


def _capture_logs() -> tuple[logging.Handler, list[str]]:
    messages: list[str] = []

    class ListHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            messages.append(record.getMessage())

    handler = ListHandler()
    logger = logging.getLogger("rag.llm.groq")
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return handler, messages


def test_successful_call_returns_llm_response(monkeypatch: pytest.MonkeyPatch) -> None:
    created = _install_fake_client(monkeypatch, [_success_response()])
    provider = gq.GroqProvider(api_key="gsk_fakeofflinekey123456", model_name="fake-groq-model")
    counter = provider.create_call_counter("what is rag")

    result = provider.generate("system", "user prompt", call_counter=counter)

    assert isinstance(result, LLMResponse)
    assert result.provider == "groq"
    assert result.model == "fake-groq-model"
    assert result.is_mock is False
    assert result.structured.answer == "ok"
    assert result.structured.confidence == 0.5
    assert result.prompt_tokens == 3
    assert result.completion_tokens == 4
    assert result.total_tokens == 7
    assert counter.calls == 1
    assert created[0].posts[0][0] == "/chat/completions"
    body = created[0].posts[0][1]
    assert body["model"] == "fake-groq-model"
    assert body["response_format"]["type"] == "json_schema"  # type: ignore[index]
    assert "gsk_fakeofflinekey123456" not in json.dumps(body)
    headers = created[0].kwargs["headers"]
    assert headers["Authorization"] == "Bearer gsk_fakeofflinekey123456"  # type: ignore[index]


def test_transient_429s_stop_at_three_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    responses = [_error_response(429, "temporary resource exhaustion") for _ in range(5)]
    created = _install_fake_client(monkeypatch, responses)
    provider = gq.GroqProvider(
        api_key="gsk_fakeofflinekey123456",
        model_name="fake-groq-model",
        max_api_retries=5,
    )
    counter = provider.create_call_counter("transient")

    with pytest.raises(RuntimeError, match="Groq API error") as exc_info:
        provider.generate("system", "prompt", call_counter=counter)

    assert len(created[0].posts) == 3
    assert counter.calls == 3
    assert not isinstance(exc_info.value, gq.GroqCallLimitExceeded)


def test_daily_quota_uses_exactly_one_call(monkeypatch: pytest.MonkeyPatch) -> None:
    created = _install_fake_client(
        monkeypatch,
        [_error_response(429, "requests per day quota exceeded"), _success_response()],
    )
    provider = gq.GroqProvider(
        api_key="gsk_fakeofflinekey123456",
        model_name="fake-groq-model",
        max_api_retries=2,
    )
    counter = provider.create_call_counter("daily")

    with pytest.raises(gq.DailyQuotaExhaustedError):
        provider.generate("system", "prompt", call_counter=counter)

    assert len(created[0].posts) == 1
    assert counter.calls == 1


def test_error_logs_and_exceptions_redact_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    api_key = "gsk_supersecretkeyvalue123456"
    created = _install_fake_client(
        monkeypatch,
        [_error_response(401, "invalid api key", api_key=api_key)],
    )
    handler, messages = _capture_logs()
    provider = gq.GroqProvider(api_key=api_key, model_name="fake-groq-model", max_api_retries=0)
    try:
        with pytest.raises(RuntimeError, match="Groq API error") as exc_info:
            provider.generate("system", "prompt")
    finally:
        logging.getLogger("rag.llm.groq").removeHandler(handler)

    assert api_key not in str(exc_info.value)
    assert "[REDACTED_API_KEY]" in str(exc_info.value)
    logged = "\n".join(messages)
    assert api_key not in logged
    assert "Bearer gsk_" not in logged
    assert "[REDACTED_API_KEY]" in logged
    assert "set-cookie" not in logged.lower()
    assert len(created[0].posts) == 1


def test_call_count_resets_between_questions(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_client(monkeypatch, [_success_response(), _success_response()])
    provider = gq.GroqProvider(
        api_key="gsk_fakeofflinekey123456",
        model_name="fake-groq-model",
        max_api_retries=0,
    )

    first = provider.create_call_counter("first")
    provider.generate("system", "prompt", call_counter=first)
    assert first.calls == 1

    second = provider.create_call_counter("second")
    assert second.calls == 0
    provider.generate("system", "prompt", call_counter=second)
    assert second.calls == 1
    assert first is not second


def test_build_groq_provider_reads_env_without_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "LLM_PROVIDER=groq\n"
        "GROQ_API_KEY=gsk_envkeyvalue1234567890\n"
        "GROQ_MODEL=llama-3.3-70b-versatile\n",
        encoding="utf-8",
    )
    for name in ("LLM_PROVIDER", "GROQ_API_KEY", "GROQ_MODEL", "GEMINI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    created = _install_fake_client(monkeypatch, [])

    settings = load_settings(
        config_path=DEFAULT_CONFIG_PATH,
        env_path=env_file,
        project_root=PROJECT_ROOT,
    )
    provider = build_llm_provider(settings)

    assert isinstance(provider, gq.GroqProvider)
    assert provider.provider_name == "groq"
    assert provider.model_name == "llama-3.3-70b-versatile"
    assert settings.env.groq_api_key == "gsk_envkeyvalue1234567890"
    assert settings.env.groq_model == "llama-3.3-70b-versatile"
    assert created[0].posts == []
    assert created[0].kwargs["base_url"] == gq.GROQ_OPENAI_BASE_URL


def test_missing_or_placeholder_groq_key_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "LLM_PROVIDER=groq\nGROQ_API_KEY=your_groq_api_key_here\n",
        encoding="utf-8",
    )
    for name in ("LLM_PROVIDER", "GROQ_API_KEY", "GROQ_MODEL"):
        monkeypatch.delenv(name, raising=False)
    settings = load_settings(
        config_path=DEFAULT_CONFIG_PATH,
        env_path=env_file,
        project_root=PROJECT_ROOT,
    )

    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        build_llm_provider(settings)


def test_gemini_provider_remains_selectable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "LLM_PROVIDER=gemini\nGEMINI_API_KEY=fake-offline-key\nGEMINI_MODEL=gemini-3.8-flash\n",
        encoding="utf-8",
    )
    for name in ("LLM_PROVIDER", "GEMINI_API_KEY", "GEMINI_MODEL"):
        monkeypatch.delenv(name, raising=False)

    import rag.llm.gemini_provider as gp

    class FakeGeminiClient:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs

    monkeypatch.setattr(gp.genai, "Client", FakeGeminiClient)
    settings = load_settings(
        config_path=DEFAULT_CONFIG_PATH,
        env_path=env_file,
        project_root=PROJECT_ROOT,
    )
    provider = build_llm_provider(settings)

    assert isinstance(provider, GeminiProvider)
    assert provider.provider_name == "gemini"
    assert provider.model_name == "gemini-3.8-flash"
