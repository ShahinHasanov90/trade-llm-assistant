"""Embedding backends: concurrent HTTP batching, ordering, normalisation."""

from __future__ import annotations

import asyncio
import json
import random

import httpx
import numpy as np
import pytest

from tests.conftest import RecordingSleep
from trade_assistant.http_client import RetryingClient, RetryPolicy, UpstreamError
from trade_assistant.retrieval.embeddings import HashEmbedder, HttpEmbedder, l2_normalize


def fake_vector(text: str, dim: int = 4) -> list[float]:
    """Deterministic, distinct per text."""
    seed = sum(ord(c) for c in text)
    return [float((seed * (i + 3)) % 17 + 1) for i in range(dim)]


class EmbeddingsServer:
    """Async MockTransport handler emulating /v1/embeddings."""

    def __init__(self, delay: float = 0.02, shuffle: bool = False) -> None:
        self.delay = delay
        self.shuffle = shuffle
        self.in_flight = 0
        self.peak = 0
        self.requests: list[dict[str, object]] = []
        self.fail_on: str | None = None
        self.status_sequence: list[int] = []

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.requests.append({"body": body, "auth": request.headers.get("authorization")})
        self.in_flight += 1
        self.peak = max(self.peak, self.in_flight)
        try:
            await asyncio.sleep(self.delay)
        finally:
            self.in_flight -= 1
        if self.status_sequence:
            status = self.status_sequence.pop(0)
            if status != 200:
                return httpx.Response(status)
        inputs: list[str] = body["input"]
        if self.fail_on is not None and self.fail_on in inputs:
            return httpx.Response(400, json={"error": "bad input"})
        data = [
            {"object": "embedding", "index": i, "embedding": fake_vector(t)}
            for i, t in enumerate(inputs)
        ]
        if self.shuffle:
            random.Random(len(inputs)).shuffle(data)
        return httpx.Response(200, json={"data": data, "model": body["model"]})


def make_embedder(
    server: EmbeddingsServer,
    batch_size: int = 3,
    max_concurrency: int = 2,
    sleep: RecordingSleep | None = None,
) -> tuple[HttpEmbedder, httpx.AsyncClient]:
    raw = httpx.AsyncClient(transport=httpx.MockTransport(server))
    http = RetryingClient(raw, RetryPolicy(jitter=0.0), sleep=sleep or RecordingSleep())
    embedder = HttpEmbedder(
        http,
        base_url="https://embed.test/",
        model="test-embed",
        api_key="test-key",
        batch_size=batch_size,
        max_concurrency=max_concurrency,
    )
    return embedder, raw


async def test_batches_run_concurrently_under_cap_and_keep_order() -> None:
    server = EmbeddingsServer(shuffle=True)
    embedder, raw = make_embedder(server, batch_size=3, max_concurrency=2)
    texts = [f"text {i}" for i in range(10)]
    async with raw:
        vectors = await embedder.embed(texts)

    assert len(server.requests) == 4  # ceil(10 / 3)
    assert server.peak == 2
    assert vectors.shape == (10, 4)
    assert vectors.dtype == np.float32
    expected = l2_normalize(np.asarray([fake_vector(t) for t in texts]))
    np.testing.assert_allclose(vectors, expected, rtol=1e-6)


async def test_request_shape_and_auth_header() -> None:
    server = EmbeddingsServer(delay=0)
    embedder, raw = make_embedder(server, batch_size=10)
    async with raw:
        await embedder.embed(["a", "b"])
    assert embedder.url == "https://embed.test/v1/embeddings"
    assert server.requests[0]["body"] == {"model": "test-embed", "input": ["a", "b"]}
    assert server.requests[0]["auth"] == "Bearer test-key"


async def test_vectors_are_unit_norm() -> None:
    server = EmbeddingsServer(delay=0)
    embedder, raw = make_embedder(server)
    async with raw:
        vectors = await embedder.embed(["x", "yy", "zzz", "w"])
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, rtol=1e-6)


async def test_one_failing_batch_propagates_as_exception_group() -> None:
    server = EmbeddingsServer(delay=0.01)
    server.fail_on = "poison"
    embedder, raw = make_embedder(server, batch_size=2, max_concurrency=4)
    async with raw:
        with pytest.raises(ExceptionGroup) as info:
            await embedder.embed(["a", "b", "poison", "c", "d", "e"])
    assert info.group_contains(UpstreamError)


async def test_retryable_batch_failure_is_retried_transparently() -> None:
    server = EmbeddingsServer(delay=0)
    server.status_sequence = [503, 200]
    sleep = RecordingSleep()
    embedder, raw = make_embedder(server, batch_size=10, sleep=sleep)
    async with raw:
        vectors = await embedder.embed(["a", "b"])
    assert vectors.shape == (2, 4)
    assert len(server.requests) == 2
    assert sleep.delays == [0.5]


async def test_malformed_and_mismatched_responses() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if b'"short"' in request.content:
            return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0]}]})
        return httpx.Response(200, json={"unexpected": True})

    raw = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    embedder = HttpEmbedder(RetryingClient(raw), batch_size=10)
    async with raw:
        with pytest.raises(ExceptionGroup) as info:
            await embedder.embed(["x"])
        assert info.group_contains(UpstreamError, match="Malformed")
        with pytest.raises(ExceptionGroup) as info:
            await embedder.embed(["short", "two"])
        assert info.group_contains(UpstreamError, match="2 inputs")


async def test_empty_input_makes_no_requests() -> None:
    server = EmbeddingsServer()
    embedder, raw = make_embedder(server)
    async with raw:
        assert (await embedder.embed([])).shape[0] == 0
    assert server.requests == []


def test_http_embedder_validates_arguments() -> None:
    raw = httpx.AsyncClient()
    with pytest.raises(ValueError, match="batch_size"):
        HttpEmbedder(RetryingClient(raw), batch_size=0)
    with pytest.raises(ValueError, match="max_concurrency"):
        HttpEmbedder(RetryingClient(raw), max_concurrency=0)


async def test_hash_embedder_is_deterministic_and_normalised() -> None:
    emb = HashEmbedder(dim=32)
    a = await emb.embed(["Leather boots, chapter 64", "cars"])
    b = await HashEmbedder(dim=32).embed(["leather BOOTS chapter 64", "cars"])
    assert a.shape == (2, 32)
    np.testing.assert_allclose(a, b)
    np.testing.assert_allclose(np.linalg.norm(a, axis=1), 1.0, rtol=1e-6)
    assert emb.model == "hash-32"
    with pytest.raises(ValueError, match="dim"):
        HashEmbedder(dim=0)


def test_l2_normalize_handles_zero_rows() -> None:
    out = l2_normalize([[0.0, 0.0], [3.0, 4.0]])
    np.testing.assert_allclose(out, [[0.0, 0.0], [0.6, 0.8]])
