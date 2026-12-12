"""Command line interface."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import click

from trade_assistant.config import Settings
from trade_assistant.factory import (
    build_embedder,
    http_timeouts,
    open_runtime,
    retry_policy,
)
from trade_assistant.http_client import RetryingClient, build_async_client
from trade_assistant.pipeline import AskResult
from trade_assistant.retrieval.indexer import Indexer

_PROVIDERS = ("openai", "anthropic", "llama", "fake")


def _dump(result: AskResult) -> None:
    click.echo(json.dumps(result.model_dump(), indent=2, ensure_ascii=False))


@click.group()
def cli() -> None:
    """trade-assistant command line entry point."""


async def _build_index(settings: Settings, corpus_dir: Path, index_path: Path) -> int:
    async with build_async_client(http_timeouts(settings)) as raw:
        http = RetryingClient(raw, retry_policy(settings))
        indexer = Indexer(
            embedder=build_embedder(settings, http),
            chunk_tokens=settings.chunk_tokens,
            overlap=settings.chunk_overlap,
        )
        return await indexer.build(corpus_dir, index_path)


@cli.command("index")
@click.option("--corpus", type=click.Path(path_type=Path), default=None)
@click.option("--out", "out_path", type=click.Path(path_type=Path), default=None)
def index_cmd(corpus: Path | None, out_path: Path | None) -> None:
    settings = Settings.from_env()
    corpus_dir = corpus or settings.corpus_dir
    index_path = out_path or settings.index_path
    count = asyncio.run(_build_index(settings, corpus_dir, index_path))
    click.echo(f"Indexed {count} chunks from {corpus_dir} into {index_path}")


async def _chat(settings: Settings, provider_name: str, question: str | None) -> None:
    async with open_runtime(settings, provider_name=provider_name) as runtime:
        if runtime.searcher is None:
            click.echo("(no index found; proceeding without retrieval)", err=True)
        if question:
            _dump(await runtime.pipeline.ask(question))
            return

        click.echo(f"trade-assistant chat (provider={provider_name}). Ctrl-D to exit.")
        while True:
            line = await asyncio.to_thread(sys.stdin.readline)
            if not line:
                break
            q = line.strip()
            if q:
                _dump(await runtime.pipeline.ask(q))


@cli.command("chat")
@click.option("--provider", default=None, help="Provider name (openai/anthropic/llama/fake)")
@click.option("--question", "-q", default=None, help="One-shot question; if omitted, read stdin")
def chat_cmd(provider: str | None, question: str | None) -> None:
    settings = Settings.from_env()
    provider_name = provider or settings.provider
    if provider_name not in _PROVIDERS:
        raise click.ClickException(f"Unknown provider: {provider_name}")
    asyncio.run(_chat(settings, provider_name, question))


if __name__ == "__main__":
    cli()
