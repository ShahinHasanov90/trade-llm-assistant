"""Runtime configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

ProviderName = Literal["openai", "anthropic", "llama", "fake"]
EmbedBackend = Literal["local", "http", "hash"]

_PROVIDERS: tuple[ProviderName, ...] = ("openai", "anthropic", "llama", "fake")
_EMBED_BACKENDS: tuple[EmbedBackend, ...] = ("local", "http", "hash")

_DEFAULT_EMBED_MODELS: dict[EmbedBackend, str] = {
    "local": "sentence-transformers/all-MiniLM-L6-v2",
    "http": "text-embedding-3-small",
    "hash": "hash-256",
}

_PACKAGE_ROOT = Path(__file__).resolve().parent


def _int(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


def _float(name: str, default: float) -> float:
    return float(os.getenv(name, str(default)))


@dataclass(frozen=True)
class Settings:
    provider: ProviderName
    embedding_model: str
    index_path: Path
    corpus_dir: Path
    fixtures_dir: Path
    top_k: int
    chunk_tokens: int
    chunk_overlap: int
    max_context_chars: int
    openai_model: str
    anthropic_model: str
    llama_base_url: str
    llama_model: str
    # Embeddings
    embed_backend: EmbedBackend = "local"
    embed_base_url: str = "https://api.openai.com"
    embed_api_key: str | None = None
    embed_batch_size: int = 64
    # Async / HTTP behaviour
    max_concurrency: int = 4
    http_connect_timeout: float = 5.0
    http_read_timeout: float = 60.0
    http_max_attempts: int = 4
    http_backoff_base: float = 0.5
    http_backoff_max: float = 8.0

    @classmethod
    def from_env(cls) -> Settings:
        provider = os.getenv("TRADE_ASSISTANT_PROVIDER", "fake").lower()
        if provider not in _PROVIDERS:
            raise ValueError(f"Unknown provider: {provider}")
        embed_backend = os.getenv("TRADE_ASSISTANT_EMBED_BACKEND", "local").lower()
        if embed_backend not in _EMBED_BACKENDS:
            raise ValueError(f"Unknown embedding backend: {embed_backend}")

        index_path = Path(
            os.getenv("TRADE_ASSISTANT_INDEX", str(_PACKAGE_ROOT.parent.parent / "index"))
        )
        corpus_dir = Path(os.getenv("TRADE_ASSISTANT_CORPUS", str(_PACKAGE_ROOT / "corpus")))
        fixtures_dir = Path(
            os.getenv("TRADE_ASSISTANT_FIXTURES", str(_PACKAGE_ROOT / "fixtures"))
        )

        return cls(
            provider=provider,
            embedding_model=os.getenv(
                "TRADE_ASSISTANT_EMBED_MODEL",
                _DEFAULT_EMBED_MODELS[embed_backend],
            ),
            index_path=index_path,
            corpus_dir=corpus_dir,
            fixtures_dir=fixtures_dir,
            top_k=_int("TRADE_ASSISTANT_TOP_K", 5),
            chunk_tokens=_int("TRADE_ASSISTANT_CHUNK_TOKENS", 400),
            chunk_overlap=_int("TRADE_ASSISTANT_CHUNK_OVERLAP", 40),
            max_context_chars=_int("TRADE_ASSISTANT_MAX_CTX", 8000),
            openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            anthropic_model=os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-latest"),
            llama_base_url=os.getenv("LLAMA_BASE_URL", "http://localhost:8080"),
            llama_model=os.getenv("LLAMA_MODEL", "llama-3.1-8b-instruct"),
            embed_backend=embed_backend,
            embed_base_url=os.getenv("TRADE_ASSISTANT_EMBED_URL", "https://api.openai.com"),
            embed_api_key=os.getenv("TRADE_ASSISTANT_EMBED_API_KEY")
            or os.getenv("OPENAI_API_KEY"),
            embed_batch_size=_int("TRADE_ASSISTANT_EMBED_BATCH_SIZE", 64),
            max_concurrency=_int("TRADE_ASSISTANT_MAX_CONCURRENCY", 4),
            http_connect_timeout=_float("TRADE_ASSISTANT_HTTP_CONNECT_TIMEOUT", 5.0),
            http_read_timeout=_float("TRADE_ASSISTANT_HTTP_READ_TIMEOUT", 60.0),
            http_max_attempts=_int("TRADE_ASSISTANT_HTTP_MAX_ATTEMPTS", 4),
            http_backoff_base=_float("TRADE_ASSISTANT_HTTP_BACKOFF_BASE", 0.5),
            http_backoff_max=_float("TRADE_ASSISTANT_HTTP_BACKOFF_MAX", 8.0),
        )
