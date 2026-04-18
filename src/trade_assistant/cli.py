"""Command line interface."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click

from trade_assistant.config import Settings
from trade_assistant.pipeline import RagPipeline
from trade_assistant.providers.base import LlmProvider
from trade_assistant.providers.fake import FakeLlmProvider
from trade_assistant.retrieval.indexer import Indexer
from trade_assistant.retrieval.searcher import Searcher


def _build_provider(name: str, settings: Settings) -> LlmProvider:
    if name == "openai":
        from trade_assistant.providers.openai_provider import OpenAIProvider

        return OpenAIProvider(model=settings.openai_model)
    if name == "anthropic":
        from trade_assistant.providers.anthropic_provider import AnthropicProvider

        return AnthropicProvider(model=settings.anthropic_model)
    if name == "llama":
        from trade_assistant.providers.local_llama import LocalLlamaProvider

        return LocalLlamaProvider(
            base_url=settings.llama_base_url, model=settings.llama_model
        )
    if name == "fake":
        return FakeLlmProvider(responses=[])
    raise click.ClickException(f"Unknown provider: {name}")


@click.group()
def cli() -> None:
    """trade-assistant command line entry point."""


@cli.command("index")
@click.option("--corpus", type=click.Path(path_type=Path), default=None)
@click.option("--out", "out_path", type=click.Path(path_type=Path), default=None)
def index_cmd(corpus: Path | None, out_path: Path | None) -> None:
    settings = Settings.from_env()
    corpus_dir = corpus or settings.corpus_dir
    index_path = out_path or settings.index_path
    indexer = Indexer(
        embedding_model=settings.embedding_model,
        chunk_tokens=settings.chunk_tokens,
        overlap=settings.chunk_overlap,
    )
    count = indexer.build(corpus_dir, index_path)
    click.echo(f"Indexed {count} chunks from {corpus_dir} into {index_path}")


@cli.command("chat")
@click.option("--provider", default=None, help="Provider name (openai/anthropic/llama/fake)")
@click.option("--question", "-q", default=None, help="One-shot question; if omitted, read stdin")
def chat_cmd(provider: str | None, question: str | None) -> None:
    settings = Settings.from_env()
    provider_name = provider or settings.provider
    llm = _build_provider(provider_name, settings)

    searcher: Searcher | None
    try:
        searcher = Searcher(settings.index_path)
    except FileNotFoundError:
        searcher = None
        click.echo("(no index found; proceeding without retrieval)", err=True)

    pipeline = RagPipeline(
        provider=llm,
        searcher=searcher,
        top_k=settings.top_k,
        max_context_chars=settings.max_context_chars,
    )

    if question:
        result = pipeline.ask(question)
        click.echo(json.dumps(result.model_dump(), indent=2, ensure_ascii=False))
        return

    click.echo(f"trade-assistant chat (provider={provider_name}). Ctrl-D to exit.")
    for line in sys.stdin:
        q = line.strip()
        if not q:
            continue
        result = pipeline.ask(q)
        click.echo(json.dumps(result.model_dump(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    cli()
