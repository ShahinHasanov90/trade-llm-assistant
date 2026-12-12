"""CLI (index + chat) and Settings parsing, fully offline via the hash embedder."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from trade_assistant.cli import cli
from trade_assistant.config import Settings
from trade_assistant.factory import build_embedder, build_provider
from trade_assistant.http_client import RetryingClient, build_async_client
from trade_assistant.retrieval.embeddings import (
    HashEmbedder,
    HttpEmbedder,
    SentenceTransformerEmbedder,
)


@pytest.fixture
def offline_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    index = tmp_path / "index"
    monkeypatch.setenv("TRADE_ASSISTANT_INDEX", str(index))
    monkeypatch.setenv("TRADE_ASSISTANT_EMBED_BACKEND", "hash")
    monkeypatch.setenv("TRADE_ASSISTANT_PROVIDER", "fake")
    return index


def test_cli_index_then_one_shot_chat(offline_env: Path) -> None:
    runner = CliRunner()
    indexed = runner.invoke(cli, ["index"])
    assert indexed.exit_code == 0, indexed.output
    assert "Indexed" in indexed.output
    assert (offline_env / "meta.json").exists()
    assert json.loads((offline_env / "meta.json").read_text())["embedding_model"] == "hash-256"

    chat = runner.invoke(cli, ["chat", "-q", "duty on leather footwear"])
    assert chat.exit_code == 0, chat.output
    payload = json.loads(chat.output)
    assert payload["answer"] == "(no scripted response)"
    assert payload["retrieved"]


def test_cli_chat_reads_stdin_without_index(offline_env: Path) -> None:
    result = CliRunner().invoke(cli, ["chat"], input="first\n\nsecond\n")
    assert result.exit_code == 0, result.output
    assert result.output.count('"answer"') == 2


def test_cli_rejects_unknown_provider(offline_env: Path) -> None:
    result = CliRunner().invoke(cli, ["chat", "--provider", "nope", "-q", "x"])
    assert result.exit_code != 0
    assert "Unknown provider" in result.output


def test_settings_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "TRADE_ASSISTANT_PROVIDER",
        "TRADE_ASSISTANT_EMBED_BACKEND",
        "TRADE_ASSISTANT_EMBED_MODEL",
        "ANTHROPIC_MODEL",
    ):
        monkeypatch.delenv(var, raising=False)
    s = Settings.from_env()
    assert s.provider == "fake"
    assert s.embed_backend == "local"
    assert s.embedding_model == "sentence-transformers/all-MiniLM-L6-v2"
    assert s.anthropic_model == "claude-3-5-sonnet-latest"
    assert s.http_max_attempts == 4


def test_settings_http_backend_and_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRADE_ASSISTANT_EMBED_BACKEND", "HTTP")
    monkeypatch.delenv("TRADE_ASSISTANT_EMBED_MODEL", raising=False)
    monkeypatch.setenv("TRADE_ASSISTANT_EMBED_API_KEY", "k")
    monkeypatch.setenv("TRADE_ASSISTANT_MAX_CONCURRENCY", "8")
    monkeypatch.setenv("TRADE_ASSISTANT_HTTP_READ_TIMEOUT", "12.5")
    s = Settings.from_env()
    assert s.embed_backend == "http"
    assert s.embedding_model == "text-embedding-3-small"
    assert s.embed_api_key == "k"
    assert s.max_concurrency == 8
    assert s.http_read_timeout == 12.5


@pytest.mark.parametrize(
    ("var", "value"),
    [("TRADE_ASSISTANT_PROVIDER", "gpt"), ("TRADE_ASSISTANT_EMBED_BACKEND", "magic")],
)
def test_settings_rejects_unknown_values(
    monkeypatch: pytest.MonkeyPatch, var: str, value: str
) -> None:
    monkeypatch.setenv(var, value)
    with pytest.raises(ValueError, match="Unknown"):
        Settings.from_env()


@pytest.mark.parametrize(
    ("backend", "expected"),
    [("hash", HashEmbedder), ("http", HttpEmbedder), ("local", SentenceTransformerEmbedder)],
)
async def test_build_embedder_selects_backend(
    monkeypatch: pytest.MonkeyPatch, backend: str, expected: type
) -> None:
    monkeypatch.setenv("TRADE_ASSISTANT_EMBED_BACKEND", backend)
    async with build_async_client() as raw:
        assert isinstance(build_embedder(Settings.from_env(), RetryingClient(raw)), expected)


@pytest.mark.parametrize("name", ["openai", "anthropic", "llama", "fake"])
async def test_build_provider_names(name: str) -> None:
    async with build_async_client() as raw:
        provider = build_provider(name, Settings.from_env(), RetryingClient(raw))
        assert provider.name == name
        await provider.aclose()
    with pytest.raises(ValueError, match="Unknown provider"):
        build_provider("nope", Settings.from_env(), RetryingClient(raw))
