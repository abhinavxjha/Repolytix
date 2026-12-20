from __future__ import annotations

import json
import urllib.error
from io import BytesIO
from unittest.mock import patch

import pytest

from app.rag import (
    GeminiLLMProvider,
    LLMMessage,
    LLMProviderError,
    MessageRole,
    OllamaLLMProvider,
    OpenAICompatibleLLMProvider,
    create_llm_provider,
)


class _FakeHTTPResponse:
    def __init__(self, payload: dict) -> None:
        self._buf = BytesIO(json.dumps(payload).encode("utf-8"))

    def read(self) -> bytes:
        return self._buf.read()

    def __enter__(self):
        return self

    def __exit__(self, _exc_type, _exc, _tb):
        return None


def test_openai_compatible_provider_contract_and_errors():
    provider = OpenAICompatibleLLMProvider(
        model_name="gpt-test",
        base_url="https://api.example.com/v1/",
        api_key="sk-secret",
    )
    captured = {}

    def fake_urlopen(request, timeout=0):
        captured["url"] = request.full_url
        captured["auth"] = request.get_header("Authorization")
        captured["body"] = json.loads(request.data.decode("utf-8"))
        return _FakeHTTPResponse(
            {
                "model": "gpt-test",
                "choices": [
                    {
                        "message": {"content": "Answer [app/a.py:1-2]."},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 12, "completion_tokens": 6},
            }
        )

    messages = [LLMMessage(role=MessageRole.USER, content="Hi")]
    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        resp = provider.generate(messages, temperature=0.2, max_tokens=200)

    assert captured["url"] == "https://api.example.com/v1/chat/completions"
    assert captured["auth"] == "Bearer sk-secret"
    assert captured["body"]["model"] == "gpt-test"
    assert resp.content == "Answer [app/a.py:1-2]."
    assert resp.prompt_tokens == 12
    assert resp.completion_tokens == 6
    assert resp.finish_reason == "stop"

    with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("down")):
        with pytest.raises(LLMProviderError, match="unreachable"):
            provider.generate(messages)

    with pytest.raises(ValueError, match="http/https"):
        OpenAICompatibleLLMProvider(model_name="x", base_url="file:///etc/passwd")


def test_ollama_provider_contract_and_validation():
    provider = OllamaLLMProvider(model_name="qwen2.5-coder:7b")
    captured = {}

    def fake_urlopen(request, timeout=0):
        captured["url"] = request.full_url
        captured["body"] = json.loads(request.data.decode("utf-8"))
        return _FakeHTTPResponse(
            {
                "model": "qwen2.5-coder:7b",
                "message": {"content": "Local answer."},
                "prompt_eval_count": 20,
                "eval_count": 5,
                "done_reason": "stop",
            }
        )

    messages = [LLMMessage(role=MessageRole.USER, content="Explain")]
    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        resp = provider.generate(messages, temperature=0.0, max_tokens=100)

    assert captured["url"] == "http://localhost:11434/api/chat"
    assert captured["body"]["stream"] is False
    assert captured["body"]["options"] == {"temperature": 0.0, "num_predict": 100}
    assert resp.provider_name == "ollama"
    assert resp.content == "Local answer."
    assert resp.prompt_tokens == 20
    assert resp.completion_tokens == 5

    with pytest.raises(LLMProviderError):
        provider.generate([])


def test_gemini_provider_contract_env_key_and_errors(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        GeminiLLMProvider(model_name="gemini-2.5-flash")

    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    provider = GeminiLLMProvider(model_name="models/gemini-2.5-flash")
    assert provider.model_name == "gemini-2.5-flash"

    captured = {}

    def fake_urlopen(request, timeout=0):
        captured["url"] = request.full_url
        captured["api_key_header"] = request.get_header("X-goog-api-key")
        captured["body"] = json.loads(request.data.decode("utf-8"))
        return _FakeHTTPResponse(
            {
                "modelVersion": "gemini-2.5-flash",
                "candidates": [
                    {
                        "content": {
                            "parts": [{"text": "Grounded answer [app/auth.py:1-5]."}],
                            "role": "model",
                        },
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 42,
                    "candidatesTokenCount": 11,
                },
            }
        )

    messages = [
        LLMMessage(role=MessageRole.SYSTEM, content="Be grounded."),
        LLMMessage(role=MessageRole.USER, content="What does auth do?"),
        LLMMessage(role=MessageRole.ASSISTANT, content="Checks tokens."),
        LLMMessage(role=MessageRole.USER, content="Where?"),
    ]
    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        resp = provider.generate(messages, temperature=0.2, max_tokens=250)

    assert captured["url"] == (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "gemini-2.5-flash:generateContent"
    )
    assert "test-gemini-key" not in captured["url"]
    assert captured["api_key_header"] == "test-gemini-key"
    assert captured["body"]["systemInstruction"] == {
        "parts": [{"text": "Be grounded."}]
    }
    assert [c["role"] for c in captured["body"]["contents"]] == [
        "user",
        "model",
        "user",
    ]
    assert captured["body"]["generationConfig"] == {
        "temperature": 0.2,
        "maxOutputTokens": 250,
    }
    assert resp.provider_name == "gemini"
    assert resp.content == "Grounded answer [app/auth.py:1-5]."
    assert resp.prompt_tokens == 42
    assert resp.completion_tokens == 11
    assert resp.finish_reason == "STOP"

    err_body = BytesIO(
        json.dumps(
            {"error": {"message": "API key not valid (echoed test-gemini-key)"}}
        ).encode("utf-8")
    )
    with patch("urllib.request.urlopen", side_effect=urllib.error.HTTPError(
        url=captured["url"], code=403, msg="Forbidden", hdrs=None, fp=err_body
    )):
        with pytest.raises(LLMProviderError) as exc_info:
            provider.generate([LLMMessage(role=MessageRole.USER, content="Hi")])
    assert "test-gemini-key" not in str(exc_info.value)
    assert "API key not valid" in str(exc_info.value)

    with pytest.raises(LLMProviderError):
        provider.generate([LLMMessage(role=MessageRole.SYSTEM, content="Only system")])

    with patch("urllib.request.urlopen", return_value=_FakeHTTPResponse(
        {"promptFeedback": {"blockReason": "SAFETY"}}
    )):
        with pytest.raises(LLMProviderError, match="SAFETY"):
            provider.generate([LLMMessage(role=MessageRole.USER, content="Hi")])


def test_create_llm_provider_easy_switching(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("REPOLYTIX_LLM_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "g-key")
    monkeypatch.setenv("GROQ_API_KEY", "gr-key")
    monkeypatch.setenv("OPENAI_API_KEY", "o-key")

    gem = create_llm_provider("gemini")
    assert gem.provider_name == "gemini"
    assert gem.model_name == "gemini-2.5-flash"

    groq = create_llm_provider("groq", model_name="llama-3.3-70b-versatile")
    assert groq.provider_name == "groq"
    assert groq.model_name == "llama-3.3-70b-versatile"

    oai = create_llm_provider("openai")
    assert oai.provider_name == "openai"

    oll = create_llm_provider("ollama")
    assert oll.provider_name == "ollama"

    with pytest.raises(ValueError, match="Unsupported LLM provider"):
        create_llm_provider("unknown-provider")

