"""Tool registry binding tool specs to callable implementations."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from trade_assistant.providers.base import ToolSpec
from trade_assistant.tools.duty_lookup import duty_rate_lookup
from trade_assistant.tools.hs_lookup import hs_lookup
from trade_assistant.tools.sanctions_check import sanctions_check

ToolFn = Callable[..., dict[str, Any]]


@dataclass
class RegisteredTool:
    spec: ToolSpec
    fn: ToolFn


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, RegisteredTool] = {}

    def register(self, spec: ToolSpec, fn: ToolFn) -> None:
        self._tools[spec.name] = RegisteredTool(spec=spec, fn=fn)

    def specs(self) -> list[ToolSpec]:
        return [t.spec for t in self._tools.values()]

    def names(self) -> list[str]:
        return list(self._tools.keys())

    def has(self, name: str) -> bool:
        return name in self._tools

    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name not in self._tools:
            return {"status": "unknown_tool", "name": name}
        try:
            return self._tools[name].fn(**arguments)
        except TypeError as exc:
            return {"status": "bad_arguments", "name": name, "error": str(exc)}


def default_registry() -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(
        ToolSpec(
            name="hs_lookup",
            description="Look up an HS code description and chapter.",
            parameters={
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "HS code, 2-10 digits"},
                },
                "required": ["code"],
            },
        ),
        hs_lookup,
    )
    reg.register(
        ToolSpec(
            name="duty_rate_lookup",
            description="Look up MFN and preferential duty rates for an HS code and route.",
            parameters={
                "type": "object",
                "properties": {
                    "hs": {"type": "string", "description": "HS code"},
                    "origin": {"type": "string", "description": "ISO-2 origin country"},
                    "destination": {
                        "type": "string",
                        "description": "ISO-2 destination country",
                    },
                },
                "required": ["hs", "origin", "destination"],
            },
        ),
        duty_rate_lookup,
    )
    reg.register(
        ToolSpec(
            name="sanctions_check",
            description="Screen an entity name against the local sanctions list.",
            parameters={
                "type": "object",
                "properties": {
                    "entity": {"type": "string", "description": "Entity or person name"},
                },
                "required": ["entity"],
            },
        ),
        sanctions_check,
    )
    return reg
