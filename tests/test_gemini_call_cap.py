from __future__ import annotations

import json
import threading
from types import SimpleNamespace

import pytest
from google.genai import errors as genai_errors

import rag.llm.gemini_provider as gp


def _success_response() -> SimpleNamespace:
    return SimpleNamespace(
        text=json.dumps(
            {
                "answer": "ok",
                "claims": [],
                "abstained": False,
                "missing_info": [],
                "confidence": 0.5,
            }
        ),
        usage_metadata=SimpleNamespace(
            prompt_token_count=1,
            candidates_token_count=1,
            total_token_count=2,
        ),
    )


def _api_error(message: str) -> genai_errors.APIError:
    return genai_errors.APIError(
        429,
        {"error": {"code": 429, "message": message, "status": "RESOURCE_EXHAUSTED"}},
    )


def test_transient_429s_stop_at_three_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    class FakeModels:
        def generate_content(self, **kwargs: object) -> object:
            nonlocal calls
            calls += 1
            raise _api_error("temporary resource exhaustion")

    class FakeClient:
        def __init__(self, **kwargs: object) -> None:
            self.models = FakeModels()

    monkeypatch.setattr(gp.genai, "Client", FakeClient)
    monkeypatch.setattr(gp.time, "sleep", lambda _seconds: None)
    provider = gp.GeminiProvider(
        api_key="fake-offline-key",
        model_name="fake-model",
        max_api_retries=2,
    )
    counter = provider.create_call_counter("transient")

    with pytest.raises(RuntimeError, match="Gemini API error") as exc_info:
        provider.generate("system", "prompt", call_counter=counter)

    assert calls == 3
    assert counter.calls == 3
    assert not isinstance(exc_info.value, gp.GeminiCallLimitExceeded)


def test_daily_quota_uses_exactly_one_call(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    class FakeModels:
        def generate_content(self, **kwargs: object) -> object:
            nonlocal calls
            calls += 1
            raise _api_error("requests per day quota exceeded")

    class FakeClient:
        def __init__(self, **kwargs: object) -> None:
            self.models = FakeModels()

    monkeypatch.setattr(gp.genai, "Client", FakeClient)
    provider = gp.GeminiProvider(
        api_key="fake-offline-key",
        model_name="fake-model",
        max_api_retries=2,
    )
    counter = provider.create_call_counter("daily")

    with pytest.raises(gp.DailyQuotaExhaustedError):
        provider.generate("system", "prompt", call_counter=counter)

    assert calls == 1
    assert counter.calls == 1


def test_call_count_resets_between_questions(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeModels:
        def generate_content(self, **kwargs: object) -> object:
            return _success_response()

    class FakeClient:
        def __init__(self, **kwargs: object) -> None:
            self.models = FakeModels()

    monkeypatch.setattr(gp.genai, "Client", FakeClient)
    provider = gp.GeminiProvider(
        api_key="fake-offline-key",
        model_name="fake-model",
        max_api_retries=0,
    )

    first = provider.create_call_counter("first")
    provider.generate("system", "prompt", call_counter=first)
    assert first.calls == 1

    second = provider.create_call_counter("second")
    assert second.calls == 0
    provider.generate("system", "prompt", call_counter=second)
    assert second.calls == 1


def test_overlapping_questions_have_separate_counters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    barrier = threading.Barrier(2)

    class FakeModels:
        def generate_content(self, **kwargs: object) -> object:
            barrier.wait(timeout=5)
            return _success_response()

    class FakeClient:
        def __init__(self, **kwargs: object) -> None:
            self.models = FakeModels()

    monkeypatch.setattr(gp.genai, "Client", FakeClient)
    provider = gp.GeminiProvider(
        api_key="fake-offline-key",
        model_name="fake-model",
        max_api_retries=0,
    )
    first = provider.create_call_counter("first overlapping question")
    second = provider.create_call_counter("second overlapping question")
    errors: list[BaseException] = []

    def run(counter: gp.GeminiCallCounter) -> None:
        try:
            provider.generate("system", "prompt", call_counter=counter)
        except BaseException as exc:
            errors.append(exc)

    threads = [
        threading.Thread(target=run, args=(first,)),
        threading.Thread(target=run, args=(second,)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert not errors
    assert first.calls == 1
    assert second.calls == 1
    assert first is not second
