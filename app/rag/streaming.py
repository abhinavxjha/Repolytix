"""Decode incremental provider output without exposing reasoning or transport metadata."""
from collections.abc import Callable, Iterable, Iterator
import json

from app.rag.models import LLMProviderError, LLMResponse


def _events(lines: Iterable[bytes], ndjson: bool) -> Iterator[dict]:
    fields = []
    for raw in lines:
        line = raw.decode("utf-8").rstrip("\r\n")
        if ndjson:
            if not line.strip():
                continue
            data = line
        elif line.startswith("data:"):
            fields.append(line[5:].lstrip(" "))
            continue
        elif not line and fields:
            data = "\n".join(fields)
            fields.clear()
        else:
            continue  # SSE comments, event names and keep-alives
        if data.strip() == "[DONE]":
            return
        event = json.loads(data)
        if not isinstance(event, dict):
            raise ValueError("Expected a JSON object")
        yield event


def read_completion(
    lines: Iterable[bytes], protocol: str, provider: str, model: str,
    on_token: Callable[[str], None],
) -> LLMResponse:
    chunks = []
    finish = None
    usage = {}
    try:
        for event in _events(lines, protocol == "ollama"):
            if event.get("error") or event.get("type") == "error":
                raise LLMProviderError(f"{provider} interrupted generation. Please retry.")
            text = ""
            if protocol == "gemini":
                if event.get("promptFeedback", {}).get("blockReason"):
                    raise LLMProviderError("Gemini blocked the request.")
                candidate = (event.get("candidates") or [{}])[0]
                finish = candidate.get("finishReason") or finish
                if finish and finish not in ("STOP", "MAX_TOKENS"):
                    raise LLMProviderError("Gemini could not complete this response.")
                model = event.get("modelVersion") or model
                parts = candidate.get("content", {}).get("parts", [])
                text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
                usage.update(event.get("usageMetadata") or {})
            elif protocol == "anthropic":
                kind = event.get("type")
                if kind == "message_start":
                    message = event["message"]
                    model = message.get("model") or model
                    usage.update(message.get("usage") or {})
                elif kind == "content_block_start" and event["content_block"]["type"] == "text":
                    text = event["content_block"].get("text", "")
                elif kind == "content_block_delta" and event["delta"]["type"] == "text_delta":
                    text = event["delta"]["text"]
                elif kind == "message_delta":
                    finish = event["delta"].get("stop_reason")
                    usage.update(event.get("usage") or {})
                elif kind == "message_stop":
                    finish = finish or "stop"
                    break
            elif protocol == "ollama":
                model = event.get("model") or model
                text = event.get("message", {}).get("content", "")
                if event.get("done"):
                    finish = event.get("done_reason") or "stop"
                    usage = event
            else:
                choice = (event.get("choices") or [{}])[0]
                model = event.get("model") or model
                text = (choice.get("delta") or {}).get("content") or ""
                finish = choice.get("finish_reason") or finish
                usage.update(event.get("usage") or {})
            if text:
                if not isinstance(text, str):
                    raise ValueError("Invalid text delta")
                on_token(text)
                chunks.append(text)
    except (ValueError, KeyError, TypeError, AttributeError, IndexError) as exc:
        raise LLMProviderError(f"{provider} returned an invalid stream.") from exc

    if not finish or not chunks:
        raise LLMProviderError(f"{provider} ended the stream without a complete answer. Please retry.")

    keys = {
        "gemini": ("promptTokenCount", "candidatesTokenCount"),
        "anthropic": ("input_tokens", "output_tokens"),
        "ollama": ("prompt_eval_count", "eval_count"),
    }
    prompt, completion = keys.get(protocol, ("prompt_tokens", "completion_tokens"))
    return LLMResponse(
        content="".join(chunks), model_name=model, provider_name=provider,
        prompt_tokens=usage.get(prompt), completion_tokens=usage.get(completion),
        finish_reason=finish,
    )
