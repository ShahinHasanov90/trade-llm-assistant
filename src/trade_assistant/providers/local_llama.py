"""Local Llama provider targeting an OpenAI-compatible llama.cpp server."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from trade_assistant.http_client import RetryingClient, UpstreamError
from trade_assistant.providers.base import (
    LlmResponse,
    Message,
    ToolCall,
    ToolSpec,
    Usage,
)


def parse_chat_completion(data: Mapping[str, Any]) -> LlmResponse:
    """Parse an OpenAI-compatible ``/v1/chat/completions`` JSON body."""
    try:
        choice = data["choices"][0]
        msg = choice["message"]
    except (KeyError, IndexError, TypeError) as exc:
        raise UpstreamError(f"Malformed chat completion response: {exc!r}") from exc
    text = msg.get("content") or ""
    tool_calls: list[ToolCall] = []
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function", {})
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except json.JSONDecodeError:
            args = {}
        tool_calls.append(ToolCall(id=tc.get("id", ""), name=fn.get("name", ""), arguments=args))
    usage_data = data.get("usage", {}) or {}
    usage = Usage(
        prompt_tokens=usage_data.get("prompt_tokens", 0),
        completion_tokens=usage_data.get("completion_tokens", 0),
        total_tokens=usage_data.get("total_tokens", 0),
    )
    return LlmResponse(
        text=text,
        tool_calls=tool_calls,
        usage=usage,
        finish_reason=choice.get("finish_reason", "stop") or "stop",
    )


class LocalLlamaProvider:
    name = "llama"

    def __init__(
        self,
        http: RetryingClient,
        base_url: str = "http://localhost:8080",
        model: str = "llama-3.1-8b-instruct",
        temperature: float = 0.1,
    ) -> None:
        self.http = http
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature

    async def complete(
        self,
        system: str,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
    ) -> LlmResponse:
        payload_messages: list[dict[str, Any]] = [{"role": "system", "content": system}]
        for m in messages:
            payload_messages.append({"role": m.role, "content": m.content})

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": payload_messages,
            "temperature": self.temperature,
            "stream": False,
        }
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    },
                }
                for t in tools
            ]

        url = f"{self.base_url}/v1/chat/completions"
        data = await self.http.post_json(url, payload)
        if not isinstance(data, Mapping):
            raise UpstreamError(f"Unexpected response type from {url}: {type(data).__name__}")
        return parse_chat_completion(data)

    async def aclose(self) -> None:
        # The shared RetryingClient is owned by the application lifespan.
        return None
