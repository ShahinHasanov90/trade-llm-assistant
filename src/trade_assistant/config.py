"""Runtime configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

ProviderName = Literal["openai", "anthropic", "llama", "fake"]

_PACKAGE_ROOT = Path(__file__).resolve().parent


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

    @classmethod
    def from_env(cls) -> "Settings":
        provider = os.getenv("TRADE_ASSISTANT_PROVIDER", "fake").lower()
        if provider not in ("openai", "anthropic", "llama", "fake"):
            raise ValueError(f"Unknown provider: {provider}")

        index_path = Path(
            os.getenv("TRADE_ASSISTANT_INDEX", _PACKAGE_ROOT.parent.parent / "index")
        )
        corpus_dir = Path(
            os.getenv("TRADE_ASSISTANT_CORPUS", _PACKAGE_ROOT / "corpus")
        )
        fixtures_dir = Path(
            os.getenv("TRADE_ASSISTANT_FIXTURES", _PACKAGE_ROOT / "fixtures")
        )

        return cls(
            provider=provider,  # type: ignore[arg-type]
            embedding_model=os.getenv(
                "TRADE_ASSISTANT_EMBED_MODEL",
                "sentence-transformers/all-MiniLM-L6-v2",
            ),
            index_path=index_path,
            corpus_dir=corpus_dir,
            fixtures_dir=fixtures_dir,
            top_k=int(os.getenv("TRADE_ASSISTANT_TOP_K", "5")),
            chunk_tokens=int(os.getenv("TRADE_ASSISTANT_CHUNK_TOKENS", "400")),
            chunk_overlap=int(os.getenv("TRADE_ASSISTANT_CHUNK_OVERLAP", "40")),
            max_context_chars=int(os.getenv("TRADE_ASSISTANT_MAX_CTX", "8000")),
            openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            anthropic_model=os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-latest"),
            llama_base_url=os.getenv("LLAMA_BASE_URL", "http://localhost:8080"),
            llama_model=os.getenv("LLAMA_MODEL", "llama-3.1-8b-instruct"),
        )
