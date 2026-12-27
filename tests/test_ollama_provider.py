"""Offline tests for OllamaProvider safe error reporting and timeout config."""

from __future__ import annotations

import io
import socket
import ssl
import urllib.error

import pytest

from rag.config import load_settings
from rag.llm.ollama_provider import OllamaProvider
from rag.llm.provider import build_llm_provider


@pytest.mark.parametrize(
    ("exc", "expected_substr"),
    [
        (urllib.error.URLError(socket.gaierror(-2, "Name not known")), "dns_error"),
        (urllib.error.URLError(ssl.SSLError("CERTIFICATE_VERIFY_FAILED")), "ssl_error"),
        (TimeoutError("timed out"), "timeout"),
        (
            urllib.error.HTTPError(
                "https://secret.example.com/api", 502, "Bad Gateway", None, io.BytesIO(b"")  # type: ignore[arg-type]
            ),
            "http=502",
        ),
    ],
)
def test_ollama_provider_reports_safe_failure_reason(
    monkeypatch: pytest.MonkeyPatch, exc: Exception, expected_substr: str
) -> None:
    provider = OllamaProvider(
        api_key="super-secret-key",
        url="https://secret-host.example.com/generate",
        timeout_seconds=15,
    )

    def _boom(_prompt: str) -> object:
        raise exc

    monkeypatch.setattr(provider, "_post", _boom)
    monkeypatch.setattr("rag.llm.ollama_provider.time.sleep", lambda _s: None)

    with pytest.raises(RuntimeError) as err_info:
        provider.generate("sys", "user")

    msg = str(err_info.value)
    assert expected_substr in msg
    assert "super-secret-key" not in msg
    assert "secret-host.example.com" not in msg


def test_build_ollama_provider_uses_config_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_URL", "https://example.com/api")
    monkeypatch.setenv("OLLAMA_API_KEY", "dummy-key")
    settings = load_settings()
    provider = build_llm_provider(settings)
    assert isinstance(provider, OllamaProvider)
    assert provider.timeout_seconds == settings.llm.timeout_seconds


def test_ollama_provider_uses_truststore_ssl_context(monkeypatch: pytest.MonkeyPatch) -> None:
    import ssl

    import truststore

    provider = OllamaProvider(
        api_key="dummy-key",
        url="https://example.com/api",
    )
    assert isinstance(provider._ssl_context, truststore.SSLContext)
    assert provider._ssl_context.check_hostname is True
    assert provider._ssl_context.verify_mode == ssl.CERT_REQUIRED

    captured: dict[str, object] = {}

    class _FakeResp:
        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def read(self) -> bytes:
            return b'{"response": "ok"}'

    def _fake_urlopen(req: object, timeout: int = 0, context: object = None) -> _FakeResp:
        captured["context"] = context
        return _FakeResp()

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)
    out = provider._post("hello")
    assert out == {"response": "ok"}
    assert captured["context"] is provider._ssl_context
