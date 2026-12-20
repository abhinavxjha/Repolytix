from __future__ import annotations

import json
import urllib.error
from io import BytesIO
from unittest.mock import patch

import pytest

from app.rag import (
    AnthropicLLMProvider,
    GeminiLLMProvider,
    LLMMessage,
    LLMProviderError,
    MessageRole,
    OllamaLLMProvider,
    OpenAICompatibleLLMProvider,
    create_llm_provider,
    detect_llm_provider,
    get_default_model_for_provider,
    get_provider_rag_profile,
    list_supported_providers,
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

    groq = create_llm_provider("groq", model_name="openai/gpt-oss-120b")
    assert groq.provider_name == "groq"
    assert groq.model_name == "openai/gpt-oss-120b"

    oai = create_llm_provider("openai")
    assert oai.provider_name == "openai"

    oll = create_llm_provider("ollama")
    assert oll.provider_name == "ollama"

    auto_gem = create_llm_provider("auto", api_key="AIzaTestKey123")
    assert auto_gem.provider_name == "gemini"

    auto_groq = create_llm_provider("auto", api_key="gsk_test_123")
    assert auto_groq.provider_name == "groq"
    assert auto_groq.model_name == "openai/gpt-oss-120b"

    auto_or = create_llm_provider("auto", api_key="sk-or-v1-test")
    assert auto_or.provider_name == "openrouter"
    assert auto_or.model_name == "openrouter/free"

    auto_ant = create_llm_provider("auto", api_key="sk-ant-api03-test")
    assert auto_ant.provider_name == "anthropic"

    with pytest.raises(ValueError, match="auto-detect"):
        create_llm_provider("auto", api_key="unknown-prefix-key")

    with pytest.raises(ValueError, match="Unsupported LLM provider"):
        create_llm_provider("unknown-provider")


def test_anthropic_provider_contract_and_error_redaction():
    provider = AnthropicLLMProvider(
        model_name="claude-3-5-haiku-latest",
        api_key="sk-ant-secret",
    )
    captured = {}

    def fake_urlopen(request, timeout=0):
        captured["url"] = request.full_url
        captured["api_key"] = request.get_header("X-api-key")
        captured["version"] = request.get_header("Anthropic-version")
        captured["body"] = json.loads(request.data.decode("utf-8"))
        return _FakeHTTPResponse(
            {
                "model": "claude-3-5-haiku-latest",
                "content": [{"type": "text", "text": "Cited [app/main.py:1-2]."}],
                "usage": {"input_tokens": 30, "output_tokens": 9},
                "stop_reason": "end_turn",
            }
        )

    messages = [
        LLMMessage(role=MessageRole.SYSTEM, content="Be strict."),
        LLMMessage(role=MessageRole.USER, content="Hi"),
    ]
    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        resp = provider.generate(messages, temperature=0.1, max_tokens=200)

    assert captured["url"] == "https://api.anthropic.com/v1/messages"
    assert captured["api_key"] == "sk-ant-secret"
    assert captured["version"] == "2023-06-01"
    assert captured["body"]["system"] == "Be strict."
    assert resp.content == "Cited [app/main.py:1-2]."
    assert resp.prompt_tokens == 30
    assert resp.completion_tokens == 9
    assert resp.finish_reason == "end_turn"

    err_body = BytesIO(
        json.dumps({"error": {"message": "bad key sk-ant-secret"}}).encode("utf-8")
    )
    with patch(
        "urllib.request.urlopen",
        side_effect=urllib.error.HTTPError(
            url=captured["url"], code=401, msg="Unauthorized", hdrs=None, fp=err_body
        ),
    ):
        with pytest.raises(LLMProviderError) as exc_info:
            provider.generate([LLMMessage(role=MessageRole.USER, content="Hi")])
    assert "sk-ant-secret" not in str(exc_info.value)


def test_provider_detection_rag_profiles_and_ssrf_guards():
    assert detect_llm_provider("AIzaABC") == "gemini"
    assert detect_llm_provider("gsk_ABC") == "groq"
    assert detect_llm_provider("sk-or-v1-ABC") == "openrouter"
    assert detect_llm_provider("sk-ant-ABC") == "anthropic"
    assert detect_llm_provider("xai-ABC") == "xai"
    assert detect_llm_provider("sk-proj-ABC") == "openai"
    assert detect_llm_provider("sk-ABC") == "openai"
    assert detect_llm_provider("custom-token") is None

    assert get_default_model_for_provider("openrouter") == "openrouter/free"
    assert (
        get_provider_rag_profile("gemini")["max_context_tokens"]
        > get_provider_rag_profile("groq")["max_context_tokens"]
    )
    catalog_ids = {p["id"] for p in list_supported_providers()}
    assert {"gemini", "groq", "openrouter", "openai", "anthropic"}.issubset(catalog_ids)

    with pytest.raises(ValueError, match="https"):
        create_llm_provider(
            "openai-compatible",
            api_key="tok",
            base_url="http://api.example.com/v1",
            allow_private_base_url=False,
        )
    with pytest.raises(ValueError, match="public HTTPS"):
        create_llm_provider(
            "openai-compatible",
            api_key="tok",
            base_url="https://localhost/v1",
            allow_private_base_url=False,
        )
    with pytest.raises(ValueError, match="private or loopback"):
        create_llm_provider(
            "openai-compatible",
            api_key="tok",
            base_url="https://169.254.169.254/latest/meta-data",
            allow_private_base_url=False,
        )
    with pytest.raises(ValueError, match="server default"):
        create_llm_provider("ollama", allow_private_base_url=False)

