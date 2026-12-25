"""Groq LLMProvider using the OpenAI-compatible chat completions API."""

from __future__ import annotations

import hashlib
import re
import time
from dataclasses import dataclass
from typing import Any

import httpx

from rag.llm.gemini_provider import (
    DailyQuotaExhaustedError,
    is_daily_quota_error,
    parse_retry_delay_seconds,
    redact_secrets,
    safe_json_loads,
)
from rag.llm.schemas import GeneratedAnswerSchema, LLMResponse
from rag.logging_utils import get_logger

logger = get_logger("llm.groq")

GROQ_OPENAI_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_DEFAULT_MODEL = "llama-3.3-70b-versatile"
_GROQ_KEY_PATTERN = re.compile(r"gsk_[A-Za-z0-9_\-]{10,}")
_BEARER_PATTERN = re.compile(r"Bearer\s+\S+", re.IGNORECASE)
_RATE_LIMIT_HEADERS = {
    "retry-after",
    "x-ratelimit-limit",
    "x-ratelimit-remaining",
    "x-ratelimit-reset",
    "x-ratelimit-limit-requests",
    "x-ratelimit-remaining-requests",
    "x-ratelimit-reset-requests",
    "x-ratelimit-limit-tokens",
    "x-ratelimit-remaining-tokens",
    "x-ratelimit-reset-tokens",
}


@dataclass
class GroqCallCounter:
    """Per-question Groq call budget shared by provider and validation retries."""

    cap: int = 3
    calls: int = 0
    validation_attempt: int = 1
    last_real_error: Exception | None = None
    question_fingerprint: str | None = None

    @property
    def reached_cap(self) -> bool:
        return self.calls >= self.cap

    def reset(self, *, cap: int = 3) -> None:
        self.cap = cap
        self.calls = 0
        self.validation_attempt = 1
        self.last_real_error = None

    def record_call(self, *, provider_attempt: int) -> None:
        if self.reached_cap:
            if self.last_real_error is not None:
                raise self.last_real_error
            raise GroqCallLimitExceeded(f"Groq call limit reached ({self.cap} calls per question).")
        self.calls += 1
        logger.info(
            "groq_call provider_attempt=%d validation_attempt=%d call=%d/%d",
            provider_attempt,
            self.validation_attempt,
            self.calls,
            self.cap,
        )


class GroqCallLimitExceeded(RuntimeError):
    """Raised only when no real provider error is available at the call cap."""


def redact_groq_secrets(message: str, api_key: str | None = None) -> str:
    """Redact Groq and bearer tokens before logging or returning an error."""
    safe = redact_secrets(message, api_key)
    safe = _GROQ_KEY_PATTERN.sub("[REDACTED_API_KEY]", safe)
    return _BEARER_PATTERN.sub("Bearer [REDACTED_API_KEY]", safe)


def build_groq_response_schema() -> dict[str, Any]:
    """Return the JSON schema Groq should follow for GeneratedAnswerSchema."""
    schema = GeneratedAnswerSchema.model_json_schema()
    if not isinstance(schema, dict):
        raise ValueError("Groq response schema must be a JSON object.")
    return schema


class GroqProvider:
    """Calls Groq's OpenAI-compatible API and validates the same answer schema."""

    provider_name = "groq"
    is_mock = False

    def __init__(
        self,
        *,
        api_key: str,
        model_name: str,
        temperature: float = 0.0,
        max_output_tokens: int = 1024,
        timeout_seconds: int = 60,
        max_api_retries: int = 2,
    ) -> None:
        if not api_key:
            raise ValueError("GroqProvider requires a non-empty api_key.")
        # Keep only for redaction in error strings; never log or serialize it.
        self._api_key_for_redaction = api_key
        self._client = httpx.Client(
            base_url=GROQ_OPENAI_BASE_URL,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            timeout=httpx.Timeout(timeout_seconds),
            follow_redirects=False,
        )
        self.model_name = model_name
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.timeout_seconds = timeout_seconds
        self.max_api_retries = max_api_retries
        self._response_schema = build_groq_response_schema()

    def create_call_counter(self, question: str) -> GroqCallCounter:
        counter = GroqCallCounter(cap=3)
        counter.question_fingerprint = hashlib.sha256(question.encode()).hexdigest()[:12]
        return counter

    def end_question(self, call_counter: GroqCallCounter) -> None:
        logger.info(
            "groq_call_summary question=%s total_calls=%d/%d",
            call_counter.question_fingerprint,
            call_counter.calls,
            call_counter.cap,
        )

    def _payload(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        return {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_output_tokens,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "generated_answer",
                    "strict": True,
                    "schema": self._response_schema,
                },
            },
        }

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        call_counter: GroqCallCounter | None = None,
    ) -> LLMResponse:
        counter = call_counter or GroqCallCounter(cap=3)
        if counter.reached_cap:
            if counter.last_real_error is not None:
                raise counter.last_real_error
            raise GroqCallLimitExceeded(
                f"Groq call limit reached ({counter.cap} calls per question)."
            )
        payload = self._payload(system_prompt, user_prompt)

        last_exc: Exception | None = None
        for attempt in range(self.max_api_retries + 1):
            t0 = time.perf_counter()
            try:
                counter.record_call(provider_attempt=attempt + 1)
                response = self._client.post("/chat/completions", json=payload)
                response.raise_for_status()
                latency_ms = (time.perf_counter() - t0) * 1000.0
                parsed_body = response.json()
                if not isinstance(parsed_body, dict):
                    raise RuntimeError("Groq response was not a JSON object.")
                raw_text = _message_content(parsed_body)
                parsed = GeneratedAnswerSchema.model_validate(safe_json_loads(raw_text))
                prompt_toks, comp_toks, total_toks = _usage_tokens(parsed_body)
                return LLMResponse(
                    structured=parsed,
                    provider=self.provider_name,
                    model=self.model_name,
                    is_mock=False,
                    latency_ms=round(latency_ms, 1),
                    prompt_tokens=prompt_toks,
                    completion_tokens=comp_toks,
                    total_tokens=total_toks,
                )
            except httpx.HTTPStatusError as exc:
                last_exc = exc
                code = exc.response.status_code
                safe_msg = redact_groq_secrets(
                    exc.response.text or str(exc),
                    self._api_key_for_redaction,
                )
                headers = _safe_rate_limit_headers(exc.response)
                logger.error(
                    "Groq API response provider=groq model=%s status_code=%s "
                    "error_body=%s retry_after=%s rate_limit_headers=%s",
                    self.model_name,
                    code,
                    safe_msg[:1000],
                    headers.get("retry-after"),
                    headers,
                )
                is_transient = code in {429, 500, 502, 503, 504}
                if code == 429 and is_daily_quota_error(safe_msg):
                    daily_error = DailyQuotaExhaustedError(
                        f"Groq daily quota exhausted (http=429): {safe_msg[:300]}"
                    )
                    counter.last_real_error = daily_error
                    logger.error("Groq daily quota exhausted: %s", safe_msg[:400])
                    raise daily_error from exc
                real_error = RuntimeError(f"Groq API error (http={code}): {safe_msg[:300]}")
                counter.last_real_error = real_error
                if is_transient and attempt < self.max_api_retries:
                    if counter.reached_cap:
                        raise real_error from exc
                    default_backoff = 2.0 ** (attempt + 1)
                    backoff = (
                        parse_retry_delay_seconds(safe_msg, default_seconds=default_backoff)
                        if code == 429
                        else default_backoff
                    )
                    logger.warning(
                        "Groq transient API error (http=%s): %s | retrying in %.1fs (%d/%d)",
                        code,
                        safe_msg[:300],
                        backoff,
                        attempt + 1,
                        self.max_api_retries,
                    )
                    time.sleep(backoff)
                    continue
                logger.error("Groq API error (http=%s): %s", code, safe_msg[:500])
                raise real_error from exc
            except httpx.TimeoutException as exc:
                last_exc = exc
                safe_msg = redact_groq_secrets(str(exc), self._api_key_for_redaction)
                timeout_error = RuntimeError(f"Groq request timeout: {safe_msg[:300]}")
                counter.last_real_error = timeout_error
                if attempt < self.max_api_retries:
                    if counter.reached_cap:
                        raise timeout_error from exc
                    backoff = 1.5 * (attempt + 1)
                    logger.warning(
                        "Groq request timeout: %s | retrying in %.1fs (%d/%d)",
                        safe_msg[:200],
                        backoff,
                        attempt + 1,
                        self.max_api_retries,
                    )
                    time.sleep(backoff)
                    continue
                logger.error("Groq request timeout exhausted: %s", safe_msg[:300])
                raise timeout_error from exc

        if last_exc is not None:
            safe_msg = redact_groq_secrets(str(last_exc), self._api_key_for_redaction)
            raise RuntimeError(f"Groq generation failed: {safe_msg[:300]}") from last_exc
        raise RuntimeError("Groq generation failed unexpectedly.")


def _message_content(body: dict[str, Any]) -> str:
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices:
        raise RuntimeError("Groq response missing choices.")
    message = choices[0].get("message") if isinstance(choices[0], dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError("Groq response missing message content.")
    return content


def _usage_tokens(body: dict[str, Any]) -> tuple[int, int, int]:
    usage = body.get("usage")
    if not isinstance(usage, dict):
        return 0, 0, 0
    prompt_toks = int(usage.get("prompt_tokens") or 0)
    comp_toks = int(usage.get("completion_tokens") or 0)
    total_toks = int(usage.get("total_tokens") or (prompt_toks + comp_toks))
    return prompt_toks, comp_toks, total_toks


def _safe_rate_limit_headers(response: httpx.Response) -> dict[str, str]:
    return {
        str(key): str(value)
        for key, value in response.headers.items()
        if str(key).lower() in _RATE_LIMIT_HEADERS
    }
