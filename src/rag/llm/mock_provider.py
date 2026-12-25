"""Deterministic offline MockLLMProvider for keyless tests and scripted scenarios."""

from __future__ import annotations

import re
import time
from collections.abc import Callable

from rag.llm.schemas import Claim, GeneratedAnswerSchema, LLMResponse

MockHandler = Callable[[str, str], GeneratedAnswerSchema]


class MockLLMProvider:
    """Offline LLMProvider test double requiring no API key or network access."""

    provider_name = "mock"
    model_name = "mock-deterministic-v1"
    is_mock = True

    def __init__(
        self,
        *,
        handler: MockHandler | None = None,
        responses: list[GeneratedAnswerSchema] | None = None,
    ) -> None:
        self._handler = handler
        self._queue = list(responses) if responses else []
        self.call_count = 0
        self.last_system_prompt = ""
        self.last_user_prompt = ""

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        call_counter: object | None = None,
    ) -> LLMResponse:
        t0 = time.perf_counter()
        self.call_count += 1
        self.last_system_prompt = system_prompt
        self.last_user_prompt = user_prompt

        if self._queue:
            structured = self._queue.pop(0)
        elif self._handler is not None:
            structured = self._handler(system_prompt, user_prompt)
        else:
            # Default safe behavior: cite first chunk if present, else abstain.
            m = re.search(
                r'<context_chunk\s+id="([^"]+)"[^>]*>(.*?)</context_chunk>',
                user_prompt,
                re.S,
            )
            if m:
                cid = m.group(1)
                snippet = re.sub(r"\s+", " ", m.group(2)).strip()[:180]
                structured = GeneratedAnswerSchema(
                    answer=snippet,
                    claims=[Claim(text=snippet, chunk_ids=[cid])],
                    abstained=False,
                    confidence=0.5,
                )
            else:
                structured = GeneratedAnswerSchema(
                    answer="I don't know based on the documents.",
                    claims=[],
                    abstained=True,
                    missing_info=["No supporting context chunks provided."],
                    confidence=0.0,
                )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        est_prompt = max(1, (len(system_prompt) + len(user_prompt)) // 4)
        est_comp = max(1, len(structured.model_dump_json()) // 4)
        return LLMResponse(
            structured=structured,
            provider=self.provider_name,
            model=self.model_name,
            is_mock=True,
            latency_ms=round(latency_ms, 2),
            prompt_tokens=est_prompt,
            completion_tokens=est_comp,
            total_tokens=est_prompt + est_comp,
        )
