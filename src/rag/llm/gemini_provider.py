"""Google Gemini LLMProvider using google-genai with structured output & retry handling."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from rag.llm.schemas import GeneratedAnswerSchema, LLMResponse
from rag.logging_utils import get_logger

logger = get_logger("llm.gemini")


@dataclass
class GeminiCallCounter:
    """Per-question Gemini call budget shared by provider and validation retries."""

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
            raise GeminiCallLimitExceeded(
                f"Gemini call limit reached ({self.cap} calls per question)."
            )
        self.calls += 1
        logger.info(
            "gemini_call provider_attempt=%d validation_attempt=%d call=%d/%d",
            provider_attempt,
            self.validation_attempt,
            self.calls,
            self.cap,
        )


class GeminiCallLimitExceeded(RuntimeError):
    """Raised only when no real provider error is available at the call cap."""


_GOOGLE_KEY_PATTERN = re.compile(r"AIza[0-9A-Za-z_\-]{20,}")
_RETRY_DELAY_RE = re.compile(
    r"(?:retryDelay['\"]?\s*[:=]\s*['\"]?|retry\s+(?:in|after)\s+)(\d+(?:\.\d+)?)\s*s",
    re.IGNORECASE,
)


_LATEX_ESCAPE_RE = re.compile(
    r"(\\+)(?="
    r"(?:frac|forall|fbox|times|text|theta|tau|tilde|triangle|beta|binom|bar|bmod|big)\b"
    r'|(?!["\\/bfnrtu]|u[0-9a-fA-F]{4}))'
)


def safe_json_loads(raw_text: str) -> Any:
    """Parse JSON, escaping stray LaTeX backslashes (including \\frac/\\times) safely."""
    sanitized = _LATEX_ESCAPE_RE.sub(
        lambda m: m.group(1) + "\\" if len(m.group(1)) % 2 == 1 else m.group(1),
        raw_text,
    )
    return json.loads(sanitized)


class DailyQuotaExhaustedError(RuntimeError):
    """Raised when the provider signals daily quota exhaustion (no further retries)."""


def is_daily_quota_error(message: str) -> bool:
    """Detect daily quota exhaustion in a 429 error payload."""
    lower = message.lower()
    return (
        "perday" in lower
        or "per day" in lower
        or "daily quota" in lower
        or "requests per day" in lower
        or "generaterequestsperday" in lower
    )


def parse_retry_delay_seconds(
    message: str,
    *,
    default_seconds: float,
    max_seconds: float = 60.0,
) -> float:
    """Extract server-suggested retry delay from a 429 error message, capped safely."""
    m = _RETRY_DELAY_RE.search(message)
    if not m:
        return min(default_seconds, max_seconds)
    try:
        parsed = float(m.group(1))
        return max(0.5, min(parsed, max_seconds))
    except ValueError:
        return min(default_seconds, max_seconds)


def redact_secrets(message: str, api_key: str | None = None) -> str:
    """Redact API keys from error messages before logging or returning."""
    safe = message
    if api_key and len(api_key) >= 6:
        safe = safe.replace(api_key, "[REDACTED_API_KEY]")
    return _GOOGLE_KEY_PATTERN.sub("[REDACTED_API_KEY]", safe)


def sanitize_schema_for_gemini(schema: Any) -> Any:
    """Recursively strip 'additionalProperties' so Gemini response_schema accepts it.

    Local Pydantic validation still uses ConfigDict(extra='forbid') strictly.
    """
    if isinstance(schema, dict):
        return {
            k: sanitize_schema_for_gemini(v)
            for k, v in schema.items()
            if k != "additionalProperties"
        }
    if isinstance(schema, list):
        return [sanitize_schema_for_gemini(item) for item in schema]
    return schema


def build_gemini_response_schema() -> dict[str, Any]:
    """Return Gemini-compatible JSON schema for GeneratedAnswerSchema."""
    raw_schema = GeneratedAnswerSchema.model_json_schema()
    sanitized = sanitize_schema_for_gemini(raw_schema)
    if not isinstance(sanitized, dict):
        raise ValueError("Sanitized schema must be a JSON object.")
    return sanitized


class GeminiProvider:
    """Calls Gemini with Pydantic structured JSON output, timeouts, and rate-limit backoff."""

    provider_name = "gemini"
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
            raise ValueError("GeminiProvider requires a non-empty api_key.")
        # Keep only for redaction in error strings; never log or serialize it.
        self._api_key_for_redaction = api_key
        self._client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=int(timeout_seconds * 1000)),
        )
        self.model_name = model_name
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.timeout_seconds = timeout_seconds
        self.max_api_retries = max_api_retries
        self._response_schema = build_gemini_response_schema()

    def create_call_counter(self, question: str) -> GeminiCallCounter:
        import hashlib

        counter = GeminiCallCounter(cap=3)
        counter.question_fingerprint = hashlib.sha256(question.encode()).hexdigest()[:12]
        return counter

    def end_question(self, call_counter: GeminiCallCounter) -> None:
        logger.info(
            "gemini_call_summary question=%s total_calls=%d/%d",
            call_counter.question_fingerprint,
            call_counter.calls,
            call_counter.cap,
        )

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        call_counter: GeminiCallCounter | None = None,
    ) -> LLMResponse:
        counter = call_counter or GeminiCallCounter(cap=3)
        if counter.reached_cap:
            if counter.last_real_error is not None:
                raise counter.last_real_error
            raise GeminiCallLimitExceeded(
                f"Gemini call limit reached ({counter.cap} calls per question)."
            )
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=self.temperature,
            max_output_tokens=self.max_output_tokens,
            response_mime_type="application/json",
            response_json_schema=self._response_schema,
            thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW),
        )

        last_exc: Exception | None = None
        for attempt in range(self.max_api_retries + 1):
            t0 = time.perf_counter()
            try:
                counter.record_call(provider_attempt=attempt + 1)
                response = self._client.models.generate_content(
                    model=self.model_name,
                    contents=user_prompt,
                    config=config,
                )
                latency_ms = (time.perf_counter() - t0) * 1000.0
                raw_text = response.text or "{}"
                parsed = GeneratedAnswerSchema.model_validate(safe_json_loads(raw_text))

                usage = getattr(response, "usage_metadata", None)
                prompt_toks = int(getattr(usage, "prompt_token_count", 0) or 0)
                comp_toks = int(getattr(usage, "candidates_token_count", 0) or 0)
                total_toks = int(getattr(usage, "total_token_count", prompt_toks + comp_toks) or 0)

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
            except genai_errors.APIError as exc:
                last_exc = exc
                code = getattr(exc, "code", None)
                status = getattr(exc, "status", None)
                safe_msg = redact_secrets(str(exc), self._api_key_for_redaction)
                error_response = getattr(exc, "response", None)
                response_headers = getattr(error_response, "headers", None)
                headers = (
                    {
                        str(k): str(v)
                        for k, v in response_headers.items()
                        if str(k).lower()
                        in {
                            "retry-after",
                            "x-ratelimit-limit",
                            "x-ratelimit-remaining",
                            "x-ratelimit-reset",
                            "ratelimit-limit",
                            "ratelimit-remaining",
                            "ratelimit-reset",
                        }
                    }
                    if response_headers is not None
                    else {}
                )
                logger.error(
                    "Gemini API response provider=google model=%s status_code=%s "
                    "status=%s error_body=%s retry_after=%s rate_limit_headers=%s",
                    self.model_name,
                    code,
                    status,
                    safe_msg[:1000],
                    headers.get("retry-after")
                    or headers.get("Retry-After")
                    or getattr(response_headers, "get", lambda _key: None)("retry-after"),
                    headers,
                )
                is_transient = code in {429, 500, 502, 503, 504}
                if code == 429 and is_daily_quota_error(safe_msg):
                    daily_error = DailyQuotaExhaustedError(
                        f"Gemini daily quota exhausted (http=429): {safe_msg[:300]}"
                    )
                    counter.last_real_error = daily_error
                    logger.error("Gemini daily quota exhausted: %s", safe_msg[:400])
                    raise daily_error from exc
                real_error = RuntimeError(
                    f"Gemini API error (http={code}, status={status}): {safe_msg[:300]}"
                )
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
                        "Gemini transient API error (http=%s status=%s): %s | "
                        "retrying in %.1fs (%d/%d)",
                        code,
                        status,
                        safe_msg[:300],
                        backoff,
                        attempt + 1,
                        self.max_api_retries,
                    )
                    time.sleep(backoff)
                    continue
                logger.error(
                    "Gemini API error (http=%s status=%s): %s",
                    code,
                    status,
                    safe_msg[:500],
                )
                raise real_error from exc
            except TimeoutError as exc:
                last_exc = exc
                safe_msg = redact_secrets(str(exc), self._api_key_for_redaction)
                timeout_error = RuntimeError(f"Gemini request timeout: {safe_msg[:300]}")
                counter.last_real_error = timeout_error
                if attempt < self.max_api_retries:
                    if counter.reached_cap:
                        raise timeout_error from exc
                    backoff = 1.5 * (attempt + 1)
                    logger.warning(
                        "Gemini request timeout: %s | retrying in %.1fs (%d/%d)",
                        safe_msg[:200],
                        backoff,
                        attempt + 1,
                        self.max_api_retries,
                    )
                    time.sleep(backoff)
                    continue
                logger.error("Gemini request timeout exhausted: %s", safe_msg[:300])
                raise timeout_error from exc

        if last_exc is not None:
            safe_msg = redact_secrets(str(last_exc), self._api_key_for_redaction)
            raise RuntimeError(f"Gemini generation failed: {safe_msg[:300]}") from last_exc
        raise RuntimeError("Gemini generation failed unexpectedly.")
