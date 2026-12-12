"""HTTP API tests via httpx.AsyncClient + ASGITransport (no network, no server)."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI

from trade_assistant.api import create_app
from trade_assistant.config import Settings
from trade_assistant.http_client import UpstreamError
from trade_assistant.pipeline import RagPipeline
from trade_assistant.providers.base import LlmProvider, LlmResponse, Message, ToolSpec
from trade_assistant.providers.fake import FakeLlmProvider
from trade_assistant.retrieval.embeddings import HashEmbedder
from trade_assistant.retrieval.indexer import Indexer
from trade_assistant.retrieval.searcher import SearchHit


@dataclass
class StubRetriever:
    hits: list[SearchHit]
    is_loaded: bool = True
    many_calls: list[list[str]] = field(default_factory=list)

    @property
    def num_records(self) -> int:
        return len(self.hits)

    async def search(self, query: str, k: int = 5) -> list[SearchHit]:
        return self.hits[:k]

    async def search_many(self, queries: Sequence[str], k: int = 5) -> list[list[SearchHit]]:
        self.many_calls.append(list(queries))
        return [self.hits[:k] for _ in queries]


class FailingProvider:
    name = "failing"

    def __init__(self, exc: Exception) -> None:
        self.exc = exc

    async def complete(
        self, system: str, messages: list[Message], tools: list[ToolSpec] | None = None
    ) -> LlmResponse:
        raise self.exc

    async def aclose(self) -> None:
        return None


HITS = [
    SearchHit(source="fta_rules.md", chunk_id=i, text=f"chunk {i}", heading=None, score=1 - i / 10)
    for i in range(5)
]


@asynccontextmanager
async def _client_for(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    # ASGITransport does not run the lifespan; drive it explicitly like a server.
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://app.test") as client:
            yield client


def _pipeline(
    provider: LlmProvider | None = None, retriever: StubRetriever | None = None
) -> RagPipeline:
    answer = LlmResponse(text="0% under EVFTA [fta_rules.md#0]")
    return RagPipeline(
        provider=provider or FakeLlmProvider([answer]),
        searcher=retriever if retriever is not None else StubRetriever(HITS),
        top_k=3,
    )


async def test_healthz_and_legacy_health() -> None:
    async with _client_for(create_app(pipeline=_pipeline())) as client:
        assert (await client.get("/healthz")).json() == {"status": "ok"}
        assert (await client.get("/health")).status_code == 200


async def test_readyz_ok_when_index_loaded() -> None:
    async with _client_for(create_app(pipeline=_pipeline())) as client:
        resp = await client.get("/readyz")
    assert resp.status_code == 200
    assert resp.json() == {
        "status": "ready",
        "checks": {"pipeline": True, "index_loaded": True, "index_records": 5},
    }


async def test_readyz_503_without_index() -> None:
    pl = replace(_pipeline(), searcher=None)
    async with _client_for(create_app(pipeline=pl)) as client:
        resp = await client.get("/readyz")
    assert resp.status_code == 503
    assert resp.json()["checks"]["index_loaded"] is False


async def test_readyz_503_when_index_not_loaded_yet() -> None:
    pl = _pipeline(retriever=StubRetriever(HITS, is_loaded=False))
    async with _client_for(create_app(pipeline=pl)) as client:
        assert (await client.get("/readyz")).status_code == 503


async def test_ask_returns_answer_and_citations() -> None:
    async with _client_for(create_app(pipeline=_pipeline())) as client:
        resp = await client.post("/ask", json={"question": "Duty for 640391 VN->EU?"})
    assert resp.status_code == 200
    result = resp.json()["result"]
    assert "EVFTA" in result["answer"]
    assert len(result["citations"]) == 3
    assert result["citations"][0]["source"] == "fta_rules.md"


async def test_ask_top_k_override_does_not_mutate_shared_pipeline() -> None:
    pl = _pipeline()
    async with _client_for(create_app(pipeline=pl)) as client:
        resp = await client.post("/ask", json={"question": "q", "top_k": 1})
    assert len(resp.json()["result"]["retrieved"]) == 1
    assert pl.top_k == 3


async def test_ask_with_alternative_queries_uses_concurrent_retrieval() -> None:
    retriever = StubRetriever(HITS)
    async with _client_for(create_app(pipeline=_pipeline(retriever=retriever))) as client:
        resp = await client.post(
            "/ask", json={"question": "boots duty", "queries": ["footwear tariff 6403"]}
        )
    assert resp.status_code == 200
    assert retriever.many_calls == [["boots duty", "footwear tariff 6403"]]
    # Same chunks from both queries are deduplicated.
    assert len(resp.json()["result"]["retrieved"]) == 3


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"question": ""},
        {"question": "q", "top_k": 0},
        {"question": "q", "top_k": 21},
        {"question": "q", "queries": ["a"] * 6},
        {"question": "q", "queries": [""]},
    ],
)
async def test_ask_validation_errors(payload: dict[str, object]) -> None:
    async with _client_for(create_app(pipeline=_pipeline())) as client:
        assert (await client.post("/ask", json=payload)).status_code == 422


async def test_upstream_failure_maps_to_502() -> None:
    pl = _pipeline(provider=FailingProvider(UpstreamError("HTTP 503", status_code=503)))
    async with _client_for(create_app(pipeline=pl)) as client:
        resp = await client.post("/ask", json={"question": "q"})
    assert resp.status_code == 502
    assert "Upstream dependency failed" in resp.json()["detail"]


async def test_upstream_failure_inside_task_group_maps_to_502() -> None:
    group = ExceptionGroup("retrieval", [UpstreamError("embeddings down")])
    pl = _pipeline(provider=FailingProvider(group))
    async with _client_for(create_app(pipeline=pl)) as client:
        assert (await client.post("/ask", json={"question": "q"})).status_code == 502


async def test_unexpected_failure_maps_to_500() -> None:
    pl = _pipeline(provider=FailingProvider(RuntimeError("boom")))
    async with _client_for(create_app(pipeline=pl)) as client:
        resp = await client.post("/ask", json={"question": "q"})
    assert resp.status_code == 500
    assert resp.json()["detail"] == "boom"


async def test_ask_before_startup_is_503() -> None:
    app = create_app(pipeline=_pipeline())
    transport = httpx.ASGITransport(app=app)  # lifespan intentionally not run
    async with httpx.AsyncClient(transport=transport, base_url="http://app.test") as client:
        assert (await client.post("/ask", json={"question": "q"})).status_code == 503
        assert (await client.get("/readyz")).status_code == 503


# --- Full runtime lifespan: real Settings -> shared AsyncClient -> Searcher ---


def _settings(index_path: Path, provider: str = "fake") -> Settings:
    base = Settings.from_env()
    return replace(
        base,
        provider=provider,  # type: ignore[arg-type]
        index_path=index_path,
        embed_backend="hash",
        llama_base_url="http://llama.test",
    )


CORPUS = Path(__file__).resolve().parent.parent / "src" / "trade_assistant" / "corpus"


async def _build_hash_index(path: Path) -> None:
    corpus = CORPUS
    await Indexer(embedder=HashEmbedder(), chunk_tokens=120, overlap=20).build(corpus, path)


async def test_runtime_lifespan_loads_index_and_reports_ready(tmp_path: Path) -> None:
    index = tmp_path / "index"
    await _build_hash_index(index)
    app = create_app(settings_factory=lambda: _settings(index))
    async with _client_for(app) as client:
        ready = await client.get("/readyz")
        ask = await client.post("/ask", json={"question": "leather footwear HS chapter 64"})
    assert ready.status_code == 200
    assert ready.json()["checks"]["index_records"] > 0
    assert ask.status_code == 200
    assert ask.json()["result"]["retrieved"], "retrieval should return corpus chunks"


async def test_runtime_lifespan_without_index_is_not_ready(tmp_path: Path) -> None:
    app = create_app(settings_factory=lambda: _settings(tmp_path / "missing"))
    async with _client_for(app) as client:
        assert (await client.get("/readyz")).status_code == 503
        assert (await client.post("/ask", json={"question": "q"})).status_code == 200


async def test_runtime_lifespan_routes_llm_calls_through_shared_client(tmp_path: Path) -> None:
    index = tmp_path / "index"
    await _build_hash_index(index)
    seen: list[str] = []

    def llama(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        prompt = json.loads(request.content)["messages"][-1]["content"]
        assert "Context:" in prompt
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "mocked"}, "finish_reason": "stop"}]}
        )

    app = create_app(
        settings_factory=lambda: _settings(index, provider="llama"),
        transport=httpx.MockTransport(llama),
    )
    async with _client_for(app) as client:
        resp = await client.post("/ask", json={"question": "sanctions screening"})
    assert resp.status_code == 200
    assert resp.json()["result"]["answer"] == "mocked"
    assert seen == ["http://llama.test/v1/chat/completions"]
