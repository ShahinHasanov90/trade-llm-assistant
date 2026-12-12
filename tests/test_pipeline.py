"""Pipeline tests using FakeLlmProvider."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from trade_assistant.pipeline import RagPipeline
from trade_assistant.providers.base import LlmResponse, ToolCall, Usage
from trade_assistant.providers.fake import FakeLlmProvider
from trade_assistant.retrieval.searcher import SearchHit
from trade_assistant.tools.registry import default_registry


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
