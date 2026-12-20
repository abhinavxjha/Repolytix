from __future__ import annotations

import json
import urllib.error
from io import BytesIO
from unittest.mock import patch

import pytest

from app.rag import (
    LLMMessage,
    LLMProviderError,
    MessageRole,
    OllamaLLMProvider,
    OpenAICompatibleLLMProvider,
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

