"""Pipeline tests using FakeLlmProvider."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import pytest

from trade_assistant.pipeline import RagPipeline
from trade_assistant.providers.base import LlmResponse, ToolCall, ToolSpec, Usage
from trade_assistant.providers.fake import FakeLlmProvider
from trade_assistant.retrieval.searcher import SearchHit
from trade_assistant.tools.registry import ToolRegistry, default_registry


@dataclass
class StubSearcher:
    hits: list[SearchHit]

    async def search(self, query: str, k: int = 5) -> list[SearchHit]:
        return self.hits[:k]

    async def search_many(self, queries: Sequence[str], k: int = 5) -> list[list[SearchHit]]:
        return [self.hits[:k] for _ in queries]


def _hit(source: str, chunk_id: int, text: str, score: float) -> SearchHit:
    return SearchHit(source=source, chunk_id=chunk_id, text=text, heading=None, score=score)


async def test_pipeline_returns_answer_with_citations() -> None:
    searcher = StubSearcher(
        hits=[
            _hit("fta_rules.md", 0, "Origin principles and proof of origin.", 0.9),
            _hit("hs.md", 2, "Chapter 64 footwear notes.", 0.8),
        ]
    )
    fake = FakeLlmProvider(
        responses=[
            LlmResponse(
                text="Leather boots from Vietnam to the EU are 0% under EVFTA [fta_rules.md#0].",
                tool_calls=[],
                usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            )
        ]
    )
    pipeline = RagPipeline(provider=fake, searcher=searcher, top_k=2)
    result = await pipeline.ask("Duty for 6403.91 from VN to EU?")

    assert result.question.startswith("Duty for")
    assert "EVFTA" in result.answer
    assert len(result.citations) == 2
    assert result.citations[0].kind == "corpus"
    assert result.citations[0].source == "fta_rules.md"
    assert len(fake.calls) == 1


async def test_pipeline_resolves_tool_calls() -> None:
    searcher = StubSearcher(hits=[_hit("fta_rules.md", 0, "Rules of origin.", 0.7)])
    fake = FakeLlmProvider(
        responses=[
            LlmResponse(
                text="Calling duty lookup.",
                tool_calls=[
                    ToolCall(
                        id="call-1",
                        name="duty_rate_lookup",
                        arguments={"hs": "640391", "origin": "VN", "destination": "EU"},
                    )
                ],
            ),
            LlmResponse(
                text="Applicable rate is 0% under EVFTA [tool:duty_rate_lookup].",
                tool_calls=[],
            ),
        ]
    )
    pipeline = RagPipeline(
        provider=fake,
        searcher=searcher,
        registry=default_registry(),
        top_k=1,
    )
    result = await pipeline.ask("What duty applies to 640391 from VN to EU?")

    assert len(result.tool_calls) == 1
    assert result.tool_calls[0]["name"] == "duty_rate_lookup"
    assert result.tool_calls[0]["result"]["applicable_rate_pct"] == 0.0
    tool_cites = [c for c in result.citations if c.kind == "tool"]
    assert len(tool_cites) == 1
    assert tool_cites[0].tool_name == "duty_rate_lookup"
    assert len(fake.calls) == 2


async def test_pipeline_works_without_searcher() -> None:
    fake = FakeLlmProvider(
        responses=[LlmResponse(text="I cannot answer without context.", tool_calls=[])]
    )
    pipeline = RagPipeline(provider=fake, searcher=None, top_k=3)
    result = await pipeline.ask("anything")

    assert result.answer == "I cannot answer without context."
    assert result.citations == []
    assert result.retrieved == []
    assert fake.calls[0]["messages"][0]["content"].count("no retrieved context") == 1


async def test_pipeline_stops_at_tool_round_budget() -> None:
    searcher = StubSearcher(hits=[])
    looping_response = LlmResponse(
        text="calling again",
        tool_calls=[
            ToolCall(id="x", name="hs_lookup", arguments={"code": "640391"}),
        ],
    )
    fake = FakeLlmProvider(responses=[looping_response] * 10)
    pipeline = RagPipeline(
        provider=fake,
        searcher=searcher,
        registry=default_registry(),
        max_tool_rounds=2,
    )
    result = await pipeline.ask("loop forever?")

    assert fake.remaining >= 0
    assert "budget" in result.answer.lower() or result.answer == "calling again"
    assert len(result.tool_calls) <= 3


async def test_pipeline_context_is_capped() -> None:
    big_text = "word " * 5000
    searcher = StubSearcher(
        hits=[_hit("big.md", i, big_text, 1.0 - i * 0.1) for i in range(5)]
    )
    fake = FakeLlmProvider(responses=[LlmResponse(text="ok")])
    pipeline = RagPipeline(
        provider=fake,
        searcher=searcher,
        top_k=5,
        max_context_chars=2000,
    )
    await pipeline.ask("anything")
    user_msg = fake.calls[0]["messages"][0]["content"]
    assert len(user_msg) < 4000


async def test_pipeline_merges_alternative_queries() -> None:
    class MultiSearcher:
        def __init__(self) -> None:
            self.queries: list[str] = []

        async def search(self, query: str, k: int = 5) -> list[SearchHit]:
            raise AssertionError("search_many should be used for multiple queries")

        async def search_many(self, queries: Sequence[str], k: int = 5) -> list[list[SearchHit]]:
            self.queries = list(queries)
            return [
                [_hit("a.md", 0, "a", 0.5), _hit("b.md", 1, "b", 0.4)],
                [_hit("a.md", 0, "a", 0.9), _hit("c.md", 2, "c", 0.3)],
            ]

    searcher = MultiSearcher()
    fake = FakeLlmProvider(responses=[LlmResponse(text="ok")])
    pipeline = RagPipeline(provider=fake, searcher=searcher, top_k=2)
    result = await pipeline.ask("q1", extra_queries=["q2", "   "])

    assert searcher.queries == ["q1", "q2"]  # blank phrasings dropped
    assert [(r["source"], r["score"]) for r in result.retrieved] == [("a.md", 0.9), ("b.md", 0.4)]


async def test_pipeline_runs_tool_calls_of_one_round_concurrently() -> None:
    # Both tools wait on a 2-party barrier: this only completes if they run
    # at the same time. Sequential execution would raise BrokenBarrierError.
    barrier = threading.Barrier(2, timeout=5)

    def meet(tag: str) -> dict[str, Any]:
        barrier.wait()
        return {"status": "ok", "tag": tag}

    registry = ToolRegistry()
    registry.register(ToolSpec(name="meet", description="sync point"), meet)
    calls = [ToolCall(id=f"c{i}", name="meet", arguments={"tag": f"t{i}"}) for i in range(2)]
    fake = FakeLlmProvider(
        responses=[LlmResponse(text="", tool_calls=calls), LlmResponse(text="done")]
    )
    pipeline = RagPipeline(provider=fake, searcher=None, registry=registry, max_concurrency=2)
    result = await pipeline.ask("q")

    assert result.answer == "done"
    assert [r["result"]["tag"] for r in result.tool_calls] == ["t0", "t1"]  # input order kept
    tool_msgs = [m for m in fake.calls[1]["messages"] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == ["c0", "c1"]


async def test_pipeline_tool_exception_propagates_as_group() -> None:
    def explode() -> dict[str, Any]:
        raise RuntimeError("fixture missing")

    registry = ToolRegistry()
    registry.register(ToolSpec(name="explode", description="x"), explode)
    fake = FakeLlmProvider(
        responses=[LlmResponse(text="", tool_calls=[ToolCall(id="1", name="explode")])]
    )
    pipeline = RagPipeline(provider=fake, searcher=None, registry=registry)
    with pytest.raises(ExceptionGroup) as info:
        await pipeline.ask("q")
    assert info.group_contains(RuntimeError, match="fixture missing")
