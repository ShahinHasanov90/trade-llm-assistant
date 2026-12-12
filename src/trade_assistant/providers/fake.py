"""FakeLlmProvider for deterministic tests."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from trade_assistant.providers.base import (
    LlmResponse,
    Message,
    ToolSpec,
    Usage,
)


class FakeLlmProvider:
    name = "fake"

    def __init__(self, responses: Iterable[LlmResponse]) -> None:
        self._responses: list[LlmResponse] = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def complete(
        self,
        system: str,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
    ) -> LlmResponse:
        self.calls.append(
            {
                "system": system,
                "messages": [m.model_dump() for m in messages],
                "tools": [t.model_dump() for t in (tools or [])],
            }
        )
        if not self._responses:
            return LlmResponse(
                text="(no scripted response)",
                tool_calls=[],
                usage=Usage(),
                finish_reason="stop",
            )
        return self._responses.pop(0)

    async def aclose(self) -> None:
        return None

    @property
    def remaining(self) -> int:
        return len(self._responses)
