from io import BytesIO
import json
from unittest.mock import patch

import pytest

from app.rag.models import LLMMessage, LLMProviderError, MessageRole
from app.rag.providers import (
    AnthropicLLMProvider, GeminiLLMProvider, OllamaLLMProvider,
    OpenAICompatibleLLMProvider,
)
from app.rag.streaming import read_completion


@pytest.mark.parametrize("provider,events", [
    (OpenAICompatibleLLMProvider("test"), [
        {"choices": [{"delta": {"role": "assistant"}}]},
        {"choices": [{"delta": {"content": "first"}}]},
        {"choices": [{"delta": {"content": " second"}, "finish_reason": "stop"}]},
    ]),
    (GeminiLLMProvider(api_key="dummy"), [
        {"candidates": [{"content": {"parts": [{"thought": True, "text": "hidden"}, {"text": "first"}]}}]},
        {"candidates": [{"content": {"parts": [{"text": " second"}]}, "finishReason": "STOP"}]},
    ]),
    (AnthropicLLMProvider(api_key="dummy"), [
        {"type": "content_block_delta", "delta": {"type": "thinking_delta", "thinking": "hidden"}},
        {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "first"}},
        {"type": "content_block_delta", "delta": {"type": "text_delta", "text": " second"}},
        {"type": "message_stop"},
    ]),
    (OllamaLLMProvider("test"), [
        {"message": {"content": "first"}},
        {"message": {"content": " second"}, "done": True},
    ]),
])
def test_provider_streaming(provider, events):
    ollama = provider.provider_name == "ollama"
    lines = "".join(
        json.dumps(e) + "\n" if ollama else ": ping\r\ndata: " + json.dumps(e) + "\r\n\r\n"
        for e in events
    )
    chunks = []
    with patch("urllib.request.urlopen", return_value=BytesIO(lines.encode())) as post:
        answer = provider.generate([LLMMessage(MessageRole.USER, "test")], on_token=chunks.append)
    request = post.call_args.args[0]
    if provider.provider_name == "gemini":
        assert request.full_url.endswith(":streamGenerateContent?alt=sse")
    else:
        assert json.loads(request.data)["stream"] is True
    assert chunks == ["first", " second"]
    assert answer.content == "".join(chunks)


def test_delivers_before_next_event_and_rejects_truncated_stream():
    chunks = []

    def lines():
        yield b'data: {"choices":[{"delta":{"content":"first"}}]}\n'
        yield b'\n'
        assert chunks == ["first"]

    with pytest.raises(LLMProviderError, match="complete answer"):
        read_completion(lines(), "openai", "test", "model", chunks.append)


@pytest.mark.parametrize("bad", [b"not-json", b'{"error":"private details"}'])
def test_stream_error_is_sanitized(bad):
    with pytest.raises(LLMProviderError) as error:
        read_completion([bad], "ollama", "test", "model", lambda _: None)
    assert "private details" not in str(error.value)
