"""Wiring: build HTTP client, provider, embedder and pipeline from Settings.

Shared by the FastAPI lifespan and the CLI so both get identical behaviour.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

import httpx

from trade_assistant.config import Settings
from trade_assistant.http_client import (
    HttpTimeouts,
    RetryingClient,
    RetryPolicy,
    build_async_client,
)
from trade_assistant.pipeline import RagPipeline
from trade_assistant.providers.base import LlmProvider
from trade_assistant.providers.fake import FakeLlmProvider
from trade_assistant.retrieval.embeddings import (
    Embedder,
    HashEmbedder,
    HttpEmbedder,
    SentenceTransformerEmbedder,
)
from trade_assistant.retrieval.searcher import Searcher

logger = logging.getLogger(__name__)


def retry_policy(settings: Settings) -> RetryPolicy:
    return RetryPolicy(
        max_attempts=settings.http_max_attempts,
        backoff_base=settings.http_backoff_base,
        backoff_max=settings.http_backoff_max,
    )


def http_timeouts(settings: Settings) -> HttpTimeouts:
    return HttpTimeouts(connect=settings.http_connect_timeout, read=settings.http_read_timeout)


def build_provider(name: str, settings: Settings, http: RetryingClient) -> LlmProvider:
    sdk_retries = max(0, settings.http_max_attempts - 1)
    if name == "openai":
        from trade_assistant.providers.openai_provider import OpenAIProvider

        return OpenAIProvider(
            model=settings.openai_model,
            timeout=settings.http_read_timeout,
            max_retries=sdk_retries,
        )
    if name == "anthropic":
        from trade_assistant.providers.anthropic_provider import AnthropicProvider

        return AnthropicProvider(
            model=settings.anthropic_model,
            timeout=settings.http_read_timeout,
            max_retries=sdk_retries,
        )
    if name == "llama":
        from trade_assistant.providers.local_llama import LocalLlamaProvider

        return LocalLlamaProvider(
            http=http, base_url=settings.llama_base_url, model=settings.llama_model
        )
    if name == "fake":
        return FakeLlmProvider(responses=[])
    raise ValueError(f"Unknown provider: {name}")


def build_embedder(settings: Settings, http: RetryingClient) -> Embedder:
    if settings.embed_backend == "http":
        return HttpEmbedder(
            http=http,
            base_url=settings.embed_base_url,
            model=settings.embedding_model,
            api_key=settings.embed_api_key,
            batch_size=settings.embed_batch_size,
            max_concurrency=settings.max_concurrency,
        )
    if settings.embed_backend == "hash":
        return HashEmbedder()
    return SentenceTransformerEmbedder(settings.embedding_model)


@dataclass
class Runtime:
    """Everything with a lifecycle, owned by one ``async with`` block."""

    settings: Settings
    http: RetryingClient
    pipeline: RagPipeline
    searcher: Searcher | None


@asynccontextmanager
async def open_runtime(
    settings: Settings,
    provider_name: str | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> AsyncIterator[Runtime]:
    """Create the shared HTTP client, provider and pipeline; close on exit.

    The index is loaded eagerly so readiness reflects reality; a missing
    index leaves ``searcher`` as ``None`` (answers without retrieval).
    """
    async with build_async_client(http_timeouts(settings), transport=transport) as raw:
        http = RetryingClient(raw, retry_policy(settings))
        provider = build_provider(provider_name or settings.provider, settings, http)
        searcher: Searcher | None = None
        candidate = Searcher(
            settings.index_path,
            embedder=build_embedder(settings, http),
            max_concurrency=settings.max_concurrency,
        )
        try:
            await candidate.aload()
            searcher = candidate
        except FileNotFoundError:
            logger.warning("index not found at %s; retrieval disabled", settings.index_path)
        pipeline = RagPipeline(
            provider=provider,
            searcher=searcher,
            top_k=settings.top_k,
            max_context_chars=settings.max_context_chars,
            max_concurrency=settings.max_concurrency,
        )
        try:
            yield Runtime(settings=settings, http=http, pipeline=pipeline, searcher=searcher)
        finally:
            await provider.aclose()
