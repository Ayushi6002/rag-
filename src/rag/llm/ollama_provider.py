"""LLMProvider for the Ollama wrapper API (POST {prompt, ...} with an `apikey` header)."""

from __future__ import annotations

import json
import re
import socket
import ssl
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

import truststore

from rag.llm.gemini_provider import safe_json_loads
from rag.llm.schemas import GeneratedAnswerSchema, LLMResponse
from rag.logging_utils import get_logger

logger = get_logger("llm.ollama")

_JSON_INSTRUCTIONS = """
Reply with ONE JSON object only. No markdown and no extra text. Use exactly this shape:
{"answer": "...",
 "claims": [{"text": "...", "chunk_ids": ["..."], "is_calculation": false,
             "calculation_note": null}],
 "abstained": false,
 "missing_info": [],
 "confidence": 0.5}
Copy chunk_ids exactly from the context. For a calculated value set is_calculation to true
and put the formula in calculation_note, for example
 "(0.2 + 0.4) / 2 = 0.3".
Converting a decimal to a percentage is a calculation: set is_calculation to true
and use calculation_note like "0.25 * 100 = 25".
""".strip()


@dataclass
class OllamaCallCounter:
    """Per-question call budget shared by API retries and validation retries."""

    cap: int = 3
    calls: int = 0
    validation_attempt: int = 1

    @property
    def reached_cap(self) -> bool:
        return self.calls >= self.cap


def _extract_text(body: Any) -> str:
    """Find the generated text in the server response."""
    if isinstance(body, dict):
        for key in ("response", "text", "generated_text", "output", "content"):
            value = body.get(key)
            if isinstance(value, str) and value.strip():
                return value
        for key in ("data", "result", "message"):
            if isinstance(body.get(key), dict):
                return _extract_text(body[key])
        choices = body.get("choices")
        if isinstance(choices, list) and choices:
            return _extract_text(choices[0])
    keys = list(body) if isinstance(body, dict) else type(body).__name__
    raise RuntimeError(f"Ollama API: unknown response format, fields received: {keys}")


def _parse_answer(text: str) -> GeneratedAnswerSchema:
    """Parse the JSON object, ignoring <think> blocks and surrounding text."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object in model output")
    return GeneratedAnswerSchema.model_validate(safe_json_loads(cleaned[start : end + 1]))


def _classify_network_error(exc: Exception) -> str:
    """Return a safe failure reason (DNS, SSL, timeout, connection) without URLs or keys."""
    reason = getattr(exc, "reason", exc)
    if isinstance(reason, socket.gaierror):
        return "dns_error"
    if isinstance(reason, ssl.SSLError):
        return "ssl_error"
    if isinstance(reason, (TimeoutError, socket.timeout)) or isinstance(exc, TimeoutError):
        return "timeout"
    return f"connection_error ({type(reason).__name__})"


class OllamaProvider:
    provider_name = "ollama"
    is_mock = False

    def __init__(
        self,
        *,
        api_key: str,
        url: str,
        temperature: float = 0.0,
        max_output_tokens: int = 4096,
        timeout_seconds: int = 120,
    ) -> None:
        if not url.lower().startswith("https://"):
            raise ValueError("OLLAMA_URL must start with https://")
        self._api_key = api_key
        self._url = url
        self.model_name = "ollama-wrapper"
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.timeout_seconds = timeout_seconds
        self._ssl_context = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)

    def create_call_counter(self, question: str) -> OllamaCallCounter:
        return OllamaCallCounter()

    def _post(self, prompt: str) -> Any:
        payload = {
            "prompt": prompt,
            "temperature": self.temperature,
            "max_tokens": self.max_output_tokens,
            "stream": False,
        }
        request = urllib.request.Request(
            self._url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "apikey": self._api_key},
            method="POST",
        )
        with urllib.request.urlopen(
            request, timeout=self.timeout_seconds, context=self._ssl_context
        ) as response:
            return json.loads(response.read().decode("utf-8"))

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        call_counter: OllamaCallCounter | None = None,
    ) -> LLMResponse:
        counter = call_counter or OllamaCallCounter()
        # Llama 3.1 chat format: the endpoint is raw text completion.
        prompt = (
            "<|start_header_id|>system<|end_header_id|>\n\n"
            f"{system_prompt}\n\n{_JSON_INSTRUCTIONS}<|eot_id|>"
            "<|start_header_id|>user<|end_header_id|>\n\n"
            f"{user_prompt}<|eot_id|>"
            "<|start_header_id|>assistant<|end_header_id|>\n\n"
        )
        error = "call limit reached"

        while not counter.reached_cap:
            counter.calls += 1
            logger.info("ollama_call call=%d/%d", counter.calls, counter.cap)
            started = time.perf_counter()
            try:
                structured = _parse_answer(_extract_text(self._post(prompt)))
            except urllib.error.HTTPError as exc:
                error = f"http={exc.code}"
                logger.error("Ollama API error %s", error)
                if exc.code not in {429, 500, 502, 503, 504}:
                    break
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                error = _classify_network_error(exc)
                logger.error("Ollama API %s", error)
            except ValueError as exc:
                error = f"invalid model output ({type(exc).__name__})"
                logger.warning("Ollama %s", error)
                continue
            else:
                return LLMResponse(
                    structured=structured,
                    provider=self.provider_name,
                    model=self.model_name,
                    latency_ms=round((time.perf_counter() - started) * 1000.0, 1),
                )
            if not counter.reached_cap:
                time.sleep(2.0)

        raise RuntimeError(f"Ollama API error: {error}")