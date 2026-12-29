from __future__ import annotations

from contextlib import contextmanager
from collections.abc import Callable
import ipaddress
import json
import os
import socket
import urllib.error
import urllib.request
from typing import Protocol, Sequence, runtime_checkable
from urllib.parse import urlsplit

from app.rag.streaming import read_completion
from app.rag.models import LLMMessage, LLMProviderError, LLMResponse, MessageRole


def _validate_base_url(base_url: str, *, allow_private: bool = True) -> str:
    if not isinstance(base_url, str) or not base_url.strip():
        raise ValueError("base_url must be a non-empty string.")
    cleaned = base_url.strip().rstrip("/")
    parsed = urlsplit(cleaned)
    allowed_schemes = {"http", "https"} if allow_private else {"https"}
    if parsed.scheme not in allowed_schemes or not parsed.netloc:
        expected = "http/https" if allow_private else "https"
        raise ValueError(
            f"Unsupported LLM endpoint URL (expected {expected}): {base_url!r}"
        )

    if not allow_private:
        hostname = (parsed.hostname or "").strip().lower().rstrip(".")
        if not hostname:
            raise ValueError(f"Invalid LLM endpoint URL: {base_url!r}")
        if hostname == "localhost" or hostname.endswith((".local", ".internal")):
            raise ValueError(
                "Custom LLM base_url must point to a public HTTPS host."
            )
        try:
            literal_ip = ipaddress.ip_address(hostname)
        except ValueError:
            literal_ip = None
        if literal_ip is not None and not literal_ip.is_global:
            raise ValueError(
                "Custom LLM base_url must not target private or loopback addresses."
            )
        if literal_ip is None:
            try:
                infos = socket.getaddrinfo(hostname, parsed.port or 443, type=socket.SOCK_STREAM)
            except socket.gaierror:
                infos = []
            for info in infos:
                addr = info[4][0]
                try:
                    resolved_ip = ipaddress.ip_address(addr)
                except ValueError:
                    continue
                if not resolved_ip.is_global:
                    raise ValueError(
                        "Custom LLM base_url resolves to a non-public address."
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
        if header_name.lower() in {"authorization", "x-goog-api-key", "x-api-key"} and header_val:
            secret = header_val.removeprefix("Bearer ").strip()
            if secret:
                detail = detail.replace(secret, "[REDACTED]")

    detail = " ".join(detail.split())
    if len(detail) > 260:
        detail = detail[:260] + "..."
    return detail


@contextmanager
def _open_response(
    url: str,
    payload: dict[str, object],
    headers: dict[str, str],
    timeout_seconds: float,
    provider_name: str,
):
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url=url,
        data=body,
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            yield response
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


def _post_json(
    url: str,
    payload: dict[str, object],
    headers: dict[str, str],
    timeout_seconds: float,
    provider_name: str,
) -> dict:
    with _open_response(url, payload, headers, timeout_seconds, provider_name) as response:
        raw = response.read().decode("utf-8", errors="replace")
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

    supports_streaming = True

    def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        temperature: float = 0.1,
        max_tokens: int = 800,
        on_token: Callable[[str], None] | None = None,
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

        if on_token is not None:
            payload["stream"] = True
            with _open_response(url, payload, headers, self._timeout_seconds, self.provider_name) as response:
                return read_completion(response, "openai", self.provider_name, self.model_name, on_token)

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
            model_name=str(first.get("model") if isinstance(first, dict) and first.get("model") else data.get("model") or self._model_name),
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

    supports_streaming = True

    def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        temperature: float = 0.1,
        max_tokens: int = 800,
        on_token: Callable[[str], None] | None = None,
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

        headers = {}
        if on_token is not None:
            payload["stream"] = True
            with _open_response(url, payload, headers, self._timeout_seconds, self.provider_name) as response:
                return read_completion(response, "ollama", self.provider_name, self.model_name, on_token)

        data = _post_json(
            url=url,
            payload=payload,
            headers=headers,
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

    supports_streaming = True

    def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        temperature: float = 0.1,
        max_tokens: int = 800,
        on_token: Callable[[str], None] | None = None,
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
        headers = {"x-goog-api-key": self._api_key}
        if on_token is not None:
            url = f"{self._base_url}/models/{self._model_name}:streamGenerateContent?alt=sse"
            with _open_response(url, payload, headers, self._timeout_seconds, self.provider_name) as response:
                return read_completion(response, "gemini", self.provider_name, self.model_name, on_token)

        data = _post_json(
            url=url,
            payload=payload,
            headers=headers,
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


class AnthropicLLMProvider:
    """
    Zero-dependency client for Anthropic's Messages API (`/v1/messages`).

    Sends the API key via the `x-api-key` header and reads `ANTHROPIC_API_KEY`
    from the environment if not passed directly.
    """

    def __init__(
        self,
        model_name: str = "claude-3-5-haiku-latest",
        api_key: str | None = None,
        base_url: str = "https://api.anthropic.com/v1",
        timeout_seconds: float = 60.0,
    ) -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string.")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive.")

        resolved_key = api_key if api_key is not None else os.environ.get("ANTHROPIC_API_KEY")
        if not resolved_key or not resolved_key.strip():
            raise ValueError(
                "Anthropic API key is required. Set the ANTHROPIC_API_KEY environment "
                "variable or pass api_key explicitly."
            )

        self._model_name = model_name.strip()
        self._api_key = resolved_key.strip()
        self._base_url = _validate_base_url(base_url)
        self._timeout_seconds = timeout_seconds

    @property
    def provider_name(self) -> str:
        return "anthropic"

    @property
    def model_name(self) -> str:
        return self._model_name

    supports_streaming = True

    def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        temperature: float = 0.1,
        max_tokens: int = 800,
        on_token: Callable[[str], None] | None = None,
    ) -> LLMResponse:
        if not messages:
            raise LLMProviderError("Cannot call Anthropic with empty message list.")

        system_parts: list[str] = []
        chat_messages: list[dict[str, str]] = []
        for msg in messages:
            if msg.role == MessageRole.SYSTEM:
                system_parts.append(msg.content)
            else:
                chat_messages.append({"role": msg.role.value, "content": msg.content})

        if not chat_messages:
            raise LLMProviderError("Anthropic request requires at least one user message.")

        payload: dict[str, object] = {
            "model": self._model_name,
            "messages": chat_messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)

        url = f"{self._base_url}/messages"
        headers = {
            "x-api-key": self._api_key,
            "anthropic-version": "2023-06-01",
        }
        if on_token is not None:
            payload["stream"] = True
            with _open_response(url, payload, headers, self._timeout_seconds, self.provider_name) as response:
                return read_completion(response, "anthropic", self.provider_name, self.model_name, on_token)

        data = _post_json(
            url=url,
            payload=payload,
            headers=headers,
            timeout_seconds=self._timeout_seconds,
            provider_name="anthropic",
        )

        blocks = data.get("content")
        text_parts = [
            block["text"]
            for block in (blocks if isinstance(blocks, list) else ())
            if isinstance(block, dict)
            and block.get("type") == "text"
            and isinstance(block.get("text"), str)
        ]
        if not text_parts:
            raise LLMProviderError("anthropic returned missing text content.")

        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        return LLMResponse(
            content="\n".join(text_parts),
            model_name=str(data.get("model") or self._model_name),
            provider_name="anthropic",
            prompt_tokens=(
                int(usage["input_tokens"])
                if isinstance(usage.get("input_tokens"), int)
                else None
            ),
            completion_tokens=(
                int(usage["output_tokens"])
                if isinstance(usage.get("output_tokens"), int)
                else None
            ),
            finish_reason=(
                str(data["stop_reason"])
                if data.get("stop_reason") is not None
                else None
            ),
        )


# Provider presets: (base_url, env_var_name, default_model)
_OPENAI_COMPATIBLE_PRESETS: dict[str, tuple[str, str, str]] = {
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY", "gpt-4o-mini"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "openai/gpt-oss-120b"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", "openrouter/free"),
    "deepseek": ("https://api.deepseek.com/v1", "DEEPSEEK_API_KEY", "deepseek-chat"),
    "mistral": ("https://api.mistral.ai/v1", "MISTRAL_API_KEY", "mistral-small-latest"),
    "together": (
        "https://api.together.xyz/v1",
        "TOGETHER_API_KEY",
        "meta-llama/Llama-3.3-70B-Instruct-Turbo",
    ),
    "xai": ("https://api.x.ai/v1", "XAI_API_KEY", "grok-2-latest"),
    "openai-compatible": ("https://api.openai.com/v1", "OPENAI_API_KEY", "gpt-4o-mini"),
}

# Adaptive token budgets tuned to each provider's context capacity and free-tier TPM limits.
_PROVIDER_RAG_PROFILES: dict[str, dict[str, int]] = {
    "gemini": {
        "max_context_tokens": 8000,
        "max_snippet_tokens": 1500,
        "max_history_tokens": 1200,
        "max_output_tokens": 1500,
    },
    "anthropic": {
        "max_context_tokens": 6000,
        "max_snippet_tokens": 1200,
        "max_history_tokens": 1000,
        "max_output_tokens": 1200,
    },
    "openai": {
        "max_context_tokens": 4500,
        "max_snippet_tokens": 1000,
        "max_history_tokens": 800,
        "max_output_tokens": 1000,
    },
    "deepseek": {
        "max_context_tokens": 4500,
        "max_snippet_tokens": 1000,
        "max_history_tokens": 800,
        "max_output_tokens": 1000,
    },
    "mistral": {
        "max_context_tokens": 4000,
        "max_snippet_tokens": 900,
        "max_history_tokens": 700,
        "max_output_tokens": 900,
    },
    "together": {
        "max_context_tokens": 3500,
        "max_snippet_tokens": 900,
        "max_history_tokens": 600,
        "max_output_tokens": 900,
    },
    "xai": {
        "max_context_tokens": 4500,
        "max_snippet_tokens": 1000,
        "max_history_tokens": 800,
        "max_output_tokens": 1000,
    },
    "groq": {
        "max_context_tokens": 2200,
        "max_snippet_tokens": 650,
        "max_history_tokens": 400,
        "max_output_tokens": 700,
    },
    "openrouter": {
        "max_context_tokens": 3000,
        "max_snippet_tokens": 800,
        "max_history_tokens": 500,
        "max_output_tokens": 800,
    },
    "ollama": {
        "max_context_tokens": 3500,
        "max_snippet_tokens": 900,
        "max_history_tokens": 600,
        "max_output_tokens": 900,
    },
    "openai-compatible": {
        "max_context_tokens": 3500,
        "max_snippet_tokens": 900,
        "max_history_tokens": 600,
        "max_output_tokens": 900,
    },
}

_PROVIDER_CATALOG: tuple[dict[str, object], ...] = (
    {
        "id": "gemini",
        "label": "Google Gemini",
        "default_model": "gemini-2.5-flash",
        "key_prefix_hint": "AIza...",
        "supports_custom_base_url": False,
        "free_tier": True,
    },
    {
        "id": "groq",
        "label": "Groq",
        "default_model": "openai/gpt-oss-120b",
        "key_prefix_hint": "gsk_...",
        "supports_custom_base_url": False,
        "free_tier": True,
    },
    {
        "id": "openrouter",
        "label": "OpenRouter",
        "default_model": "openrouter/free",
        "key_prefix_hint": "sk-or-...",
        "supports_custom_base_url": False,
        "free_tier": True,
    },
    {
        "id": "openai",
        "label": "OpenAI",
        "default_model": "gpt-4o-mini",
        "key_prefix_hint": "sk-proj-... / sk-...",
        "supports_custom_base_url": True,
        "free_tier": False,
    },
    {
        "id": "anthropic",
        "label": "Anthropic (Claude)",
        "default_model": "claude-3-5-haiku-latest",
        "key_prefix_hint": "sk-ant-...",
        "supports_custom_base_url": False,
        "free_tier": False,
    },
    {
        "id": "deepseek",
        "label": "DeepSeek",
        "default_model": "deepseek-chat",
        "key_prefix_hint": "sk-...",
        "supports_custom_base_url": False,
        "free_tier": False,
    },
    {
        "id": "mistral",
        "label": "Mistral AI",
        "default_model": "mistral-small-latest",
        "key_prefix_hint": "",
        "supports_custom_base_url": False,
        "free_tier": False,
    },
    {
        "id": "together",
        "label": "Together AI",
        "default_model": "meta-llama/Llama-3.3-70B-Instruct-Turbo",
        "key_prefix_hint": "",
        "supports_custom_base_url": False,
        "free_tier": False,
    },
    {
        "id": "xai",
        "label": "xAI (Grok)",
        "default_model": "grok-2-latest",
        "key_prefix_hint": "xai-...",
        "supports_custom_base_url": False,
        "free_tier": False,
    },
    {
        "id": "openai-compatible",
        "label": "Custom OpenAI-Compatible",
        "default_model": "gpt-4o-mini",
        "key_prefix_hint": "",
        "supports_custom_base_url": True,
        "free_tier": False,
    },
)


def detect_llm_provider(api_key: str) -> str | None:
    """
    Infer the LLM provider from well-known API key prefixes.

    Checks specific prefixes (`sk-or-`, `sk-ant-`, `sk-proj-`) before the
    generic `sk-` prefix used by OpenAI and several compatible providers.
    Returns `None` when the prefix is unrecognized.
    """
    cleaned = api_key.strip()
    if not cleaned:
        return None
    if cleaned.startswith("AIza"):
        return "gemini"
    if cleaned.startswith("gsk_"):
        return "groq"
    if cleaned.startswith("sk-or-"):
        return "openrouter"
    if cleaned.startswith("sk-ant-"):
        return "anthropic"
    if cleaned.startswith("xai-"):
        return "xai"
    if cleaned.startswith(("sk-proj-", "sk-svcacct-", "sk-")):
        return "openai"
    return None


def get_default_model_for_provider(provider: str) -> str:
    """Return the default model ID for a supported LLM provider."""
    key = provider.strip().lower()
    if key == "gemini":
        return "gemini-2.5-flash"
    if key == "anthropic":
        return "claude-3-5-haiku-latest"
    if key == "ollama":
        return "qwen2.5-coder:7b"
    if key in _OPENAI_COMPATIBLE_PRESETS:
        return _OPENAI_COMPATIBLE_PRESETS[key][2]
    raise ValueError(f"Unsupported LLM provider {provider!r}.")


def get_provider_rag_profile(provider: str) -> dict[str, int]:
    """Return adaptive RAG token budgets tuned for the given LLM provider."""
    key = provider.strip().lower()
    profile = _PROVIDER_RAG_PROFILES.get(key) or _PROVIDER_RAG_PROFILES["openai-compatible"]
    return dict(profile)


def list_supported_providers() -> list[dict[str, object]]:
    """Return public metadata for supported BYOK LLM providers (no secrets)."""
    items: list[dict[str, object]] = []
    for entry in _PROVIDER_CATALOG:
        pid = str(entry["id"])
        profile = get_provider_rag_profile(pid)
        items.append({**entry, "rag_context_tokens": profile["max_context_tokens"]})
    return items


def create_llm_provider(
    provider: str,
    *,
    model_name: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    timeout_seconds: float = 60.0,
    allow_private_base_url: bool = True,
) -> LLMProvider:
    """
    Build an `LLMProvider` from a short provider name (or `"auto"`) and overrides.

    API key lookup order: explicit `api_key` -> `REPOLYTIX_LLM_API_KEY` ->
    provider-specific standard env var (`GEMINI_API_KEY`, `ANTHROPIC_API_KEY`,
    `OPENAI_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY`, `DEEPSEEK_API_KEY`,
    `MISTRAL_API_KEY`, `TOGETHER_API_KEY`, `XAI_API_KEY`).
    """
    key = (provider or "auto").strip().lower()
    explicit_key = api_key.strip() if isinstance(api_key, str) and api_key.strip() else None
    resolved_key = explicit_key or os.environ.get("REPOLYTIX_LLM_API_KEY")
    clean_model = model_name.strip() if isinstance(model_name, str) and model_name.strip() else None
    clean_base_url = base_url.strip() if isinstance(base_url, str) and base_url.strip() else None

    if key == "auto":
        if explicit_key is None and resolved_key is None:
            raise ValueError("API key is required for automatic provider detection.")
        detected = detect_llm_provider(explicit_key or resolved_key or "")
        if detected is not None:
            key = detected
        elif clean_base_url:
            key = "openai-compatible"
        else:
            raise ValueError(
                "Could not auto-detect LLM provider from that API key. "
                "Please select the provider manually (and supply a base URL for custom providers)."
            )

    if clean_base_url and not allow_private_base_url:
        clean_base_url = _validate_base_url(clean_base_url, allow_private=False)

    if key == "gemini":
        return GeminiLLMProvider(
            model_name=clean_model or "gemini-2.5-flash",
            api_key=explicit_key or resolved_key or os.environ.get("GEMINI_API_KEY"),
            base_url=clean_base_url or "https://generativelanguage.googleapis.com/v1beta",
            timeout_seconds=timeout_seconds,
        )

    if key == "anthropic":
        return AnthropicLLMProvider(
            model_name=clean_model or "claude-3-5-haiku-latest",
            api_key=explicit_key or resolved_key or os.environ.get("ANTHROPIC_API_KEY"),
            base_url=clean_base_url or "https://api.anthropic.com/v1",
            timeout_seconds=timeout_seconds,
        )

    if key == "ollama":
        if not allow_private_base_url:
            raise ValueError("Local Ollama endpoints are only available as a server default.")
        return OllamaLLMProvider(
            model_name=clean_model or "qwen2.5-coder:7b",
            base_url=clean_base_url or "http://localhost:11434",
            timeout_seconds=max(timeout_seconds, 120.0),
        )

    if key in _OPENAI_COMPATIBLE_PRESETS:
        default_url, key_env, default_model = _OPENAI_COMPATIBLE_PRESETS[key]
        final_key = explicit_key or resolved_key or os.environ.get(key_env)
        if not final_key or not final_key.strip():
            raise ValueError(
                f"API key required for provider '{key}'. Set REPOLYTIX_LLM_API_KEY "
                f"or {key_env}."
            )
        return OpenAICompatibleLLMProvider(
            model_name=clean_model or default_model,
            base_url=clean_base_url or default_url,
            api_key=final_key.strip(),
            timeout_seconds=timeout_seconds,
            provider_name=key,
        )

    supported = ", ".join(
        ["auto", "gemini", "anthropic", *_OPENAI_COMPATIBLE_PRESETS.keys(), "ollama"]
    )
    raise ValueError(f"Unsupported LLM provider {provider!r}. Choose one of: {supported}.")

