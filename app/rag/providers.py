from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Protocol, Sequence, runtime_checkable
from urllib.parse import urlsplit

from app.rag.models import LLMMessage, LLMProviderError, LLMResponse, MessageRole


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


def _extract_http_error_detail(
    exc: urllib.error.HTTPError,
    headers: dict[str, str],
) -> str:
    """Extract a safe, concise error message from an HTTP error response body."""
    try:
        raw_body = exc.read().decode("utf-8", errors="replace").strip()
    except Exception:
        return ""
    if not raw_body:
        return ""

    detail = raw_body
    try:
        parsed = json.loads(raw_body)
        if isinstance(parsed, dict):
            err_obj = parsed.get("error")
            if isinstance(err_obj, dict) and isinstance(err_obj.get("message"), str):
                detail = err_obj["message"]
            elif isinstance(err_obj, str):
                detail = err_obj
            elif isinstance(parsed.get("message"), str):
                detail = parsed["message"]
    except json.JSONDecodeError:
        pass

    # Scrub any sensitive header values if the server ever echoed them back.
    for header_name, header_val in headers.items():
        if header_name.lower() in {"authorization", "x-goog-api-key"} and header_val:
            secret = header_val.removeprefix("Bearer ").strip()
            if secret:
                detail = detail.replace(secret, "[REDACTED]")

    detail = " ".join(detail.split())
    if len(detail) > 260:
        detail = detail[:260] + "..."
    return detail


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
        detail = _extract_http_error_detail(exc, headers)
        suffix = f": {detail}" if detail else "."
        raise LLMProviderError(
            f"{provider_name} request failed with HTTP {exc.code}{suffix}"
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


class GeminiLLMProvider:
    """
    Zero-dependency client for Google Gemini's native REST API (`generateContent`).

    Sends the API key via the `x-goog-api-key` header (never in the URL query
    string) and reads `GEMINI_API_KEY` from the environment if not passed directly.
    """

    def __init__(
        self,
        model_name: str = "gemini-2.5-flash",
        api_key: str | None = None,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        timeout_seconds: float = 60.0,
    ) -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string.")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive.")

        resolved_key = api_key if api_key is not None else os.environ.get("GEMINI_API_KEY")
        if not resolved_key or not resolved_key.strip():
            raise ValueError(
                "Gemini API key is required. Set the GEMINI_API_KEY environment "
                "variable or pass api_key explicitly."
            )

        self._model_name = model_name.strip().removeprefix("models/")
        self._api_key = resolved_key.strip()
        self._base_url = _validate_base_url(base_url)
        self._timeout_seconds = timeout_seconds

    @property
    def provider_name(self) -> str:
        return "gemini"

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
            raise LLMProviderError("Cannot call Gemini with empty message list.")

        system_parts: list[str] = []
        contents: list[dict[str, object]] = []

        for msg in messages:
            if msg.role == MessageRole.SYSTEM:
                system_parts.append(msg.content)
            elif msg.role == MessageRole.ASSISTANT:
                contents.append({"role": "model", "parts": [{"text": msg.content}]})
            else:
                contents.append({"role": "user", "parts": [{"text": msg.content}]})

        if not contents:
            raise LLMProviderError("Gemini request requires at least one user message.")

        payload: dict[str, object] = {
            "contents": contents,
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
            },
        }
        if system_parts:
            payload["systemInstruction"] = {
                "parts": [{"text": "\n\n".join(system_parts)}]
            }

        url = f"{self._base_url}/models/{self._model_name}:generateContent"
        data = _post_json(
            url=url,
            payload=payload,
            headers={"x-goog-api-key": self._api_key},
            timeout_seconds=self._timeout_seconds,
            provider_name="gemini",
        )

        candidates = data.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            feedback = data.get("promptFeedback")
            block_reason = (
                feedback.get("blockReason")
                if isinstance(feedback, dict)
                else None
            )
            if block_reason:
                raise LLMProviderError(
                    f"gemini blocked the request (blockReason={block_reason})."
                )
            raise LLMProviderError("gemini returned no completion candidates.")

        first = candidates[0] if isinstance(candidates[0], dict) else {}
        content_obj = first.get("content") if isinstance(first.get("content"), dict) else {}
        parts = content_obj.get("parts")
        if not isinstance(parts, list) or not parts:
            raise LLMProviderError("gemini returned missing content parts.")

        text_chunks = [
            part["text"]
            for part in parts
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        ]
        if not text_chunks:
            raise LLMProviderError("gemini returned no text content.")

        usage = data.get("usageMetadata") if isinstance(data.get("usageMetadata"), dict) else {}
        return LLMResponse(
            content="".join(text_chunks),
            model_name=str(data.get("modelVersion") or self._model_name),
            provider_name="gemini",
            prompt_tokens=(
                int(usage["promptTokenCount"])
                if isinstance(usage.get("promptTokenCount"), int)
                else None
            ),
            completion_tokens=(
                int(usage["candidatesTokenCount"])
                if isinstance(usage.get("candidatesTokenCount"), int)
                else None
            ),
            finish_reason=(
                str(first["finishReason"])
                if first.get("finishReason") is not None
                else None
            ),
        )


# Provider presets so swapping LLM providers requires only changing env vars.
_OPENAI_COMPATIBLE_PRESETS: dict[str, tuple[str, str]] = {
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "openai-compatible": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
}


def create_llm_provider(
    provider: str,
    *,
    model_name: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    timeout_seconds: float = 60.0,
) -> LLMProvider:
    """
    Build an `LLMProvider` from a short provider name and optional overrides.

    API key lookup order: explicit `api_key` -> `REPOLYTIX_LLM_API_KEY` ->
    provider-specific standard env var (`GEMINI_API_KEY`, `OPENAI_API_KEY`,
    `GROQ_API_KEY`, `OPENROUTER_API_KEY`).
    """
    key = provider.strip().lower()
    resolved_key = api_key if api_key is not None else os.environ.get("REPOLYTIX_LLM_API_KEY")

    if key == "gemini":
        return GeminiLLMProvider(
            model_name=model_name or "gemini-2.5-flash",
            api_key=resolved_key or os.environ.get("GEMINI_API_KEY"),
            base_url=base_url or "https://generativelanguage.googleapis.com/v1beta",
            timeout_seconds=timeout_seconds,
        )

    if key == "ollama":
        return OllamaLLMProvider(
            model_name=model_name or "qwen2.5-coder:7b",
            base_url=base_url or "http://localhost:11434",
            timeout_seconds=max(timeout_seconds, 120.0),
        )

    if key in _OPENAI_COMPATIBLE_PRESETS:
        default_url, key_env = _OPENAI_COMPATIBLE_PRESETS[key]
        final_key = resolved_key or os.environ.get(key_env)
        if not final_key or not final_key.strip():
            raise ValueError(
                f"API key required for provider '{key}'. Set REPOLYTIX_LLM_API_KEY "
                f"or {key_env}."
            )
        return OpenAICompatibleLLMProvider(
            model_name=model_name or "gpt-4o-mini",
            base_url=base_url or default_url,
            api_key=final_key.strip(),
            timeout_seconds=timeout_seconds,
            provider_name=key,
        )

    supported = "gemini, openai, groq, openrouter, openai-compatible, ollama"
    raise ValueError(f"Unsupported LLM provider {provider!r}. Choose one of: {supported}.")

