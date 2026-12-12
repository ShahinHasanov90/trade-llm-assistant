"""RAG orchestration: retrieve, prompt, handle tool calls, build answer."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Protocol

from pydantic import BaseModel, Field

from trade_assistant.concurrency import gather_bounded
from trade_assistant.providers.base import (
    LlmProvider,
    LlmResponse,
    Message,
    ToolCall,
)
from trade_assistant.retrieval.searcher import SearchHit, merge_hits
from trade_assistant.tools.registry import ToolRegistry, default_registry

SYSTEM_PROMPT = (
    "You are a trade compliance assistant for customs brokers and importers. "
    "Answer HS classification, duty estimation, and sanctions questions using ONLY "
    "the provided context and tool outputs. If the context does not support an "
    "answer, say so clearly and ask for the missing detail. Cite sources as "
    "[source_name#chunk_id] and tool results as [tool:name]. Never invent tariff "
    "rates or HS codes."
)


class Retriever(Protocol):
    """What the pipeline needs from retrieval (``Searcher`` implements it)."""

    async def search(self, query: str, k: int = 5) -> list[SearchHit]: ...

    async def search_many(self, queries: Sequence[str], k: int = 5) -> list[list[SearchHit]]: ...


class Citation(BaseModel):
    kind: str
    source: str
    chunk_id: int | None = None
    score: float | None = None
    snippet: str | None = None
    tool_name: str | None = None
    tool_arguments: dict[str, Any] | None = None


class AskResult(BaseModel):
    question: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    retrieved: list[dict[str, Any]] = Field(default_factory=list)


@dataclass
class RagPipeline:
    provider: LlmProvider
    searcher: Retriever | None
    registry: ToolRegistry = field(default_factory=default_registry)
    top_k: int = 5
    max_context_chars: int = 8000
    max_tool_rounds: int = 3
    system_prompt: str = SYSTEM_PROMPT
    max_concurrency: int = 4

    async def retrieve(
        self, question: str, extra_queries: Sequence[str] | None = None
    ) -> list[SearchHit]:
        """Retrieve for the question plus optional alternative phrasings.

        Extra queries run concurrently; results are deduplicated by chunk and
        re-ranked by best score.
        """
        if self.searcher is None:
            return []
        queries = [question, *(q for q in (extra_queries or []) if q.strip())]
        if len(queries) == 1:
            return await self.searcher.search(question, k=self.top_k)
        per_query = await self.searcher.search_many(queries, k=self.top_k)
        return merge_hits(per_query, self.top_k)

    def _format_context(self, hits: list[SearchHit]) -> str:
        lines: list[str] = []
        total = 0
        for h in hits:
            header = f"[{h.source}#{h.chunk_id}]"
            if h.heading:
                header += f" ({h.heading})"
            block = f"{header}\n{h.text}\n"
            if total + len(block) > self.max_context_chars:
                break
            lines.append(block)
            total += len(block)
        return "\n".join(lines)

    async def _resolve_tool_calls(
        self,
        tool_calls: list[ToolCall],
    ) -> tuple[list[Message], list[dict[str, Any]]]:
        """Execute one round of tool calls concurrently, preserving order.

        Tools are sync functions, so each runs in a worker thread; the
        semaphore in ``gather_bounded`` caps how many run at once.
        """
        results = await gather_bounded(
            [
                partial(asyncio.to_thread, self.registry.call, tc.name, tc.arguments)
                for tc in tool_calls
            ],
            self.max_concurrency,
        )
        tool_messages: list[Message] = []
        records: list[dict[str, Any]] = []
        for tc, result in zip(tool_calls, results, strict=True):
            records.append(
                {
                    "id": tc.id,
                    "name": tc.name,
                    "arguments": tc.arguments,
                    "result": result,
                }
            )
            tool_messages.append(
                Message(
                    role="tool",
                    name=tc.name,
                    tool_call_id=tc.id,
                    content=json.dumps(result, ensure_ascii=False),
                )
            )
        return tool_messages, records

    async def ask(
        self, question: str, extra_queries: Sequence[str] | None = None
    ) -> AskResult:
        hits = await self.retrieve(question, extra_queries)
        context = self._format_context(hits)

        user_content = (
            f"Question: {question}\n\n"
            f"Context:\n{context if context else '(no retrieved context)'}\n\n"
            "Instructions: Use the tools if you need structured lookups. "
            "Cite context chunks as [source#chunk_id] and tool results as [tool:name]."
        )
        messages: list[Message] = [Message(role="user", content=user_content)]
        tools = self.registry.specs()

        final_response: LlmResponse | None = None
        all_tool_records: list[dict[str, Any]] = []
        for _ in range(self.max_tool_rounds + 1):
            response = await self.provider.complete(
                system=self.system_prompt,
                messages=messages,
                tools=tools,
            )
            if response.tool_calls:
                messages.append(
                    Message(
                        role="assistant",
                        content=response.text or "(calling tools)",
                    )
                )
                tool_messages, records = await self._resolve_tool_calls(response.tool_calls)
                all_tool_records.extend(records)
                messages.extend(tool_messages)
                continue
            final_response = response
            break

        if final_response is None:
            final_response = LlmResponse(
                text="Unable to produce an answer within the tool-call budget.",
                tool_calls=[],
            )

        citations: list[Citation] = [
            Citation(
                kind="corpus",
                source=h.source,
                chunk_id=h.chunk_id,
                score=h.score,
                snippet=h.text[:240],
            )
            for h in hits
        ]
        for rec in all_tool_records:
            citations.append(
                Citation(
                    kind="tool",
                    source=f"tool:{rec['name']}",
                    tool_name=rec["name"],
                    tool_arguments=rec["arguments"],
                    snippet=json.dumps(rec["result"], ensure_ascii=False)[:240],
                )
            )

        return AskResult(
            question=question,
            answer=final_response.text,
            citations=citations,
            tool_calls=all_tool_records,
            retrieved=[
                {
                    "source": h.source,
                    "chunk_id": h.chunk_id,
                    "heading": h.heading,
                    "score": h.score,
                }
                for h in hits
            ],
        )
