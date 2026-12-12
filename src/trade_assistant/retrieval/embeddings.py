"""Async embedding backends.

All backends return L2-normalised ``float32`` arrays of shape ``(n, dim)``
so inner product equals cosine similarity in the index.

- ``SentenceTransformerEmbedder``: local model, CPU-bound ``encode`` runs in
  a worker thread so it never blocks the event loop.
- ``HttpEmbedder``: OpenAI-compatible ``/v1/embeddings`` endpoint (OpenAI,
  llama.cpp server, vLLM, TEI, Ollama). Inputs are split into batches that
  run concurrently under a semaphore via ``asyncio.TaskGroup``.
- ``HashEmbedder``: deterministic feature hashing, no model and no network.
  For smoke tests and offline demos only; it carries no semantics.
"""

from __future__ import annotations

import asyncio
import hashlib
import re
from collections.abc import Mapping, Sequence
from functools import partial
from typing import Any, Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

from trade_assistant.concurrency import gather_bounded
from trade_assistant.http_client import RetryingClient, UpstreamError

FloatArray = npt.NDArray[np.float32]

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def l2_normalize(vectors: npt.ArrayLike) -> FloatArray:
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return np.asarray(arr / norms, dtype=np.float32)


@runtime_checkable
class Embedder(Protocol):
    """Embeds texts. ``model`` is persisted in the index metadata."""

    model: str

    async def embed(self, texts: Sequence[str]) -> FloatArray: ...


class SentenceTransformerEmbedder:
    """Local sentence-transformers model (optional ``[local]`` extra)."""

    def __init__(
        self,
        model: str = "sentence-transformers/all-MiniLM-L6-v2",
        encoder: Any | None = None,
    ) -> None:
        self.model = model
        self._encoder: Any = encoder
        self._lock = asyncio.Lock()

    def _load_encoder(self) -> Any:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - depends on extras
            raise RuntimeError(
                "sentence-transformers is not installed. Install with "
                "pip install 'trade-assistant[local]' or set "
                "TRADE_ASSISTANT_EMBED_BACKEND=http"
            ) from exc
        return SentenceTransformer(self.model)

    async def _encoder_instance(self) -> Any:
        if self._encoder is None:
            async with self._lock:
                if self._encoder is None:
                    self._encoder = await asyncio.to_thread(self._load_encoder)
        return self._encoder

    async def embed(self, texts: Sequence[str]) -> FloatArray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        encoder = await self._encoder_instance()
        vectors = await asyncio.to_thread(
            encoder.encode, list(texts), normalize_embeddings=True, convert_to_numpy=True
        )
        return l2_normalize(vectors)


class HashEmbedder:
    """Deterministic hashing-trick embedder (no semantics; tests/demos only)."""

    def __init__(self, dim: int = 256) -> None:
        if dim < 1:
            raise ValueError("dim must be >= 1")
        self.dim = dim
        self.model = f"hash-{dim}"

    def _vector(self, text: str) -> FloatArray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for tok in _TOKEN_RE.findall(text.lower()):
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            vec[int.from_bytes(digest, "little") % self.dim] += 1.0
        return vec

    async def embed(self, texts: Sequence[str]) -> FloatArray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return l2_normalize(np.stack([self._vector(t) for t in texts]))


class HttpEmbedder:
    """OpenAI-compatible embeddings over the shared async HTTP client."""

    def __init__(
        self,
        http: RetryingClient,
        base_url: str = "https://api.openai.com",
        model: str = "text-embedding-3-small",
        api_key: str | None = None,
        batch_size: int = 64,
        max_concurrency: int = 4,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1")
        self.http = http
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.batch_size = batch_size
        self.max_concurrency = max_concurrency

    @property
    def url(self) -> str:
        return f"{self.base_url}/v1/embeddings"

    def _headers(self) -> dict[str, str]:
        return {"authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    async def _embed_batch(self, batch: Sequence[str]) -> FloatArray:
        data = await self.http.post_json(
            self.url, {"model": self.model, "input": list(batch)}, headers=self._headers()
        )
        if not isinstance(data, Mapping) or not isinstance(data.get("data"), list):
            raise UpstreamError(f"Malformed embeddings response from {self.url}")
        items: list[Any] = data["data"]
        if len(items) != len(batch):
            raise UpstreamError(
                f"Embeddings response has {len(items)} vectors for {len(batch)} inputs"
            )
        # The API may return items out of order; ``index`` is authoritative.
        ordered = sorted(items, key=lambda it: int(it.get("index", 0)))
        return np.asarray([it["embedding"] for it in ordered], dtype=np.float32)

    async def embed(self, texts: Sequence[str]) -> FloatArray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        batches = [
            list(texts[i : i + self.batch_size]) for i in range(0, len(texts), self.batch_size)
        ]
        results = await gather_bounded(
            [partial(self._embed_batch, b) for b in batches], self.max_concurrency
        )
        return l2_normalize(np.concatenate(results, axis=0))
