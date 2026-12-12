"""Anthropic Messages API provider."""

from __future__ import annotations

import os
from typing import Any

from trade_assistant.providers.base import (
    LlmResponse,
    Message,
    ToolCall,
    ToolSpec,
    Usage,
)


class AnthropicProvider:
    name = "anthropic"

    def __init__(
        self,
        model: str = "claude-3-5-sonnet-latest",
        api_key: str | None = None,
        max_tokens: int = 16000,
        temperature: float | None = None,
        timeout: float = 120.0,
        max_retries: int = 3,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        self.max_tokens = max_tokens
        # Current Claude models reject sampling parameters, so temperature is
        # only sent when explicitly configured (e.g. for an older model).
        self.temperature = temperature
        self.timeout = timeout
        self.max_retries = max_retries
        self._client: Any = None

    def _ensure_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self.api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        try:
            from anthropic import AsyncAnthropic
        except ImportError as exc:
            raise RuntimeError(
                "anthropic package is not installed. "
                "Install with pip install 'trade-assistant[anthropic]'"
            ) from exc
        # The SDK owns its own async connection pool and retry/backoff policy
        # (429/5xx/timeouts), configured here once per process.
        self._client = AsyncAnthropic(
            api_key=self.api_key, timeout=self.timeout, max_retries=self.max_retries
        )
        return self._client

    async def complete(
        self,
        system: str,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
    ) -> LlmResponse:
        client = self._ensure_client()
        anthropic_messages: list[dict[str, Any]] = []
        for m in messages:
            if m.role == "system":
                continue
            role = "user" if m.role in ("user", "tool") else "assistant"
            anthropic_messages.append({"role": role, "content": m.content})

        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": system,
            "messages": anthropic_messages,
        }
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if tools:
            kwargs["tools"] = [
                {
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.parameters,
                }
                for t in tools
            ]

        response = await client.messages.create(**kwargs)
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for block in response.content:
            btype = getattr(block, "type", None)
            if btype == "text":
                text_parts.append(getattr(block, "text", ""))
            elif btype == "tool_use":
                tool_calls.append(
                    ToolCall(
                        id=getattr(block, "id", ""),
                        name=getattr(block, "name", ""),
                        arguments=dict(getattr(block, "input", {}) or {}),
                    )
                )
        usage_obj = getattr(response, "usage", None)
        input_t = getattr(usage_obj, "input_tokens", 0) or 0
        output_t = getattr(usage_obj, "output_tokens", 0) or 0
        usage = Usage(
            prompt_tokens=input_t,
            completion_tokens=output_t,
            total_tokens=input_t + output_t,
        )
        return LlmResponse(
            text="".join(text_parts),
            tool_calls=tool_calls,
            usage=usage,
            finish_reason=getattr(response, "stop_reason", "stop") or "stop",
        )

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.close()
            self._client = None
