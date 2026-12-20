from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Protocol, Sequence, runtime_checkable
from urllib.parse import urlsplit

from app.rag.models import LLMMessage, LLMProviderError, LLMResponse


def _validate_base_url(base_url: str) -> str:
    if not isinstance(base_url, str) or not base_url.strip():
        raise ValueError("base_url must be a non-empty string.")
    cleaned = base_url.strip().rstrip("/")
    parsed = urlsplit(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(
            f"Unsupported LLM endpoint URL (expected http/https): {base_url!r}"
        )
    return cleaned


def _post_json(
    url: str,
    payload: dict[str, object],
    headers: dict[str, str],
    timeout_seconds: float,
    provider_name: str,
) -> dict:
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url=url,
        data=body,
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            raw = response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        raise LLMProviderError(
            f"{provider_name} request failed with HTTP {exc.code}."
        ) from exc
    except urllib.error.URLError as exc:
        raise LLMProviderError(
            f"{provider_name} endpoint unreachable: {exc.reason}"
        ) from exc
    except TimeoutError as exc:
        raise LLMProviderError(
            f"{provider_name} request timed out after {timeout_seconds}s."
        ) from exc
    except OSError as exc:
        raise LLMProviderError(
            f"{provider_name} network error: {exc}"
        ) from exc

    try:
        decoded = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise LLMProviderError(
            f"{provider_name} returned invalid JSON response."
        ) from exc

    if not isinstance(decoded, dict):
        raise LLMProviderError(
            f"{provider_name} returned unexpected JSON payload type."
        )
    return decoded


@runtime_checkable
class LLMProvider(Protocol):
    """Swappable LLM provider interface supporting local and remote models."""

    @property
    def provider_name(self) -> str: ...

    @property
    def model_name(self) -> str: ...

    def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        temperature: float = 0.1,
        max_tokens: int = 800,
    ) -> LLMResponse: ...


class OpenAICompatibleLLMProvider:
    """
    Zero-dependency client for OpenAI-compatible chat completion APIs.

    Works with remote providers (OpenAI, Groq, Together, OpenRouter) as well as
    local servers (vLLM, LM Studio, llama.cpp server) using stdlib HTTP.
    """

    def __init__(
        self,
        model_name: str,
        base_url: str = "https://api.openai.com/v1",
        api_key: str | None = None,
        timeout_seconds: float = 60.0,
        provider_name: str = "openai-compatible",
    ) -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string.")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive.")

        self._model_name = model_name.strip()
        self._base_url = _validate_base_url(base_url)
        self._api_key = api_key
        self._timeout_seconds = timeout_seconds
        self._provider_name = provider_name

    @property
    def provider_name(self) -> str:
        return self._provider_name

    @property
    def model_name(self) -> str:
        return self._model_name

    def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        temperature: float = 0.1,
        max_tokens: int = 800,
    ) -> LLMResponse:
        if not messages:
            raise LLMProviderError("Cannot call LLM with empty message list.")

        url = f"{self._base_url}/chat/completions"
        headers: dict[str, str] = {}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        payload: dict[str, object] = {
            "model": self._model_name,
            "messages": [
                {"role": msg.role.value, "content": msg.content}
                for msg in messages
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        data = _post_json(
            url=url,
            payload=payload,
            headers=headers,
            timeout_seconds=self._timeout_seconds,
            provider_name=self._provider_name,
        )

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise LLMProviderError(
                f"{self._provider_name} returned no completion choices."
            )

        first = choices[0]
        message = first.get("message") if isinstance(first, dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            raise LLMProviderError(
                f"{self._provider_name} returned missing message content."
            )

        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        return LLMResponse(
            content=content,
            model_name=str(data.get("model") or self._model_name),
            provider_name=self._provider_name,
            prompt_tokens=(
                int(usage["prompt_tokens"])
                if isinstance(usage.get("prompt_tokens"), int)
                else None
            ),
            completion_tokens=(
                int(usage["completion_tokens"])
                if isinstance(usage.get("completion_tokens"), int)
                else None
            ),
            finish_reason=(
                str(first["finish_reason"])
                if isinstance(first, dict) and first.get("finish_reason") is not None
                else None
            ),
        )


class OllamaLLMProvider:
    """
    Zero-dependency client for local Ollama chat models (`/api/chat`).
    """

    def __init__(
        self,
        model_name: str,
        base_url: str = "http://localhost:11434",
        timeout_seconds: float = 120.0,
    ) -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string.")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive.")

        self._model_name = model_name.strip()
        self._base_url = _validate_base_url(base_url)
        self._timeout_seconds = timeout_seconds

    @property
    def provider_name(self) -> str:
        return "ollama"

    @property
    def model_name(self) -> str:
        return self._model_name

    def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        temperature: float = 0.1,
        max_tokens: int = 800,
    ) -> LLMResponse:
        if not messages:
            raise LLMProviderError("Cannot call Ollama with empty message list.")

        url = f"{self._base_url}/api/chat"
        payload: dict[str, object] = {
            "model": self._model_name,
            "messages": [
                {"role": msg.role.value, "content": msg.content}
                for msg in messages
            ],
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }

        data = _post_json(
            url=url,
            payload=payload,
            headers={},
            timeout_seconds=self._timeout_seconds,
            provider_name="ollama",
        )

        message = data.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            raise LLMProviderError("ollama returned missing message content.")

        return LLMResponse(
            content=content,
            model_name=str(data.get("model") or self._model_name),
            provider_name="ollama",
            prompt_tokens=(
                int(data["prompt_eval_count"])
                if isinstance(data.get("prompt_eval_count"), int)
                else None
            ),
            completion_tokens=(
                int(data["eval_count"])
                if isinstance(data.get("eval_count"), int)
                else None
            ),
            finish_reason=(
                str(data["done_reason"])
                if data.get("done_reason") is not None
                else None
            ),
        )

