"""Load a vector index and run top-k similarity search."""

from __future__ import annotations

import asyncio
import json
import pickle
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from trade_assistant.concurrency import gather_bounded
from trade_assistant.retrieval.embeddings import (
    Embedder,
    FloatArray,
    SentenceTransformerEmbedder,
)


@dataclass
class SearchHit:
    source: str
    chunk_id: int
    text: str
    heading: str | None
    score: float


def merge_hits(results: Sequence[Sequence[SearchHit]], k: int) -> list[SearchHit]:
    """Merge per-query hit lists: dedupe by chunk, keep best score, top-k."""
    best: dict[tuple[str, int], SearchHit] = {}
    for hits in results:
        for hit in hits:
            key = (hit.source, hit.chunk_id)
            if key not in best or hit.score > best[key].score:
                best[key] = hit
    return sorted(best.values(), key=lambda h: -h.score)[:k]


class Searcher:
    def __init__(
        self,
        index_path: Path,
        embedder: Embedder | None = None,
        max_concurrency: int = 4,
    ) -> None:
        self.index_path = Path(index_path)
        self._embedder = embedder
        self.max_concurrency = max_concurrency
        self._vectors: FloatArray | None = None
        self._records: list[dict[str, Any]] | None = None
        self._faiss_index: Any = None
        self._sklearn_index: Any = None
        self._meta: dict[str, Any] | None = None
        self._load_lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._records is not None

    @property
    def num_records(self) -> int:
        return len(self._records) if self._records is not None else 0

    @property
    def meta(self) -> dict[str, Any]:
        self.load()
        assert self._meta is not None
        return self._meta

    def load(self) -> None:
        """Load vectors/records/ANN index from disk (idempotent, thread-safe)."""
        if self.is_loaded:
            return
        with self._load_lock:
            if not self.is_loaded:  # double-checked: another thread may have won
                self._load_unlocked()

    def _load_unlocked(self) -> None:
        if not self.index_path.exists():
            raise FileNotFoundError(f"Index not found: {self.index_path}")
        vectors = np.load(self.index_path / "vectors.npy").astype(np.float32, copy=False)
        with (self.index_path / "records.json").open("r", encoding="utf-8") as f:
            records: list[dict[str, Any]] = json.load(f)
        with (self.index_path / "meta.json").open("r", encoding="utf-8") as f:
            meta: dict[str, Any] = json.load(f)

        faiss_path = self.index_path / "index.faiss"
        sklearn_path = self.index_path / "sklearn.pkl"
        if faiss_path.exists():
            try:
                import faiss

                self._faiss_index = faiss.read_index(str(faiss_path))
            except ImportError:
                self._faiss_index = None
        if self._faiss_index is None and sklearn_path.exists():
            with sklearn_path.open("rb") as f:
                self._sklearn_index = pickle.load(f)  # trusted: written by Indexer

        self._vectors = vectors
        self._meta = meta
        # Set last: ``is_loaded`` keys off records.
        self._records = records

    async def aload(self) -> None:
        await asyncio.to_thread(self.load)

    def _embedder_instance(self) -> Embedder:
        if self._embedder is None:
            self._embedder = SentenceTransformerEmbedder(self.meta["embedding_model"])
        return self._embedder

    async def embed_query(self, query: str) -> FloatArray:
        return await self._embedder_instance().embed([query])

    async def search(self, query: str, k: int = 5) -> list[SearchHit]:
        await self.aload()
        if k <= 0:
            return []
        q_vec = await self.embed_query(query)
        # Flat-index search is CPU work; keep it off the event loop.
        return await asyncio.to_thread(self.search_vector, q_vec, k)

    async def search_many(self, queries: Sequence[str], k: int = 5) -> list[list[SearchHit]]:
        """Run several queries concurrently (bounded by ``max_concurrency``).

        Results are in query order. If any query fails, the others are
        cancelled and an ``ExceptionGroup`` is raised (TaskGroup semantics).
        """
        await self.aload()
        return await gather_bounded(
            [partial(self.search, q, k) for q in queries], self.max_concurrency
        )

    def search_vector(self, q_vec: FloatArray, k: int = 5) -> list[SearchHit]:
        self.load()
        assert self._records is not None
        assert self._vectors is not None
        k = min(k, len(self._records))
        if k <= 0:
            return []
        q_vec = np.asarray(q_vec, dtype=np.float32).reshape(1, -1)
        if q_vec.shape[1] != self._vectors.shape[1]:
            raise ValueError(
                f"Query dimension {q_vec.shape[1]} does not match index dimension "
                f"{self._vectors.shape[1]}; was the index built with another embedder?"
            )

        idx_list: list[int]
        score_list: list[float]
        if self._faiss_index is not None:
            scores, indices = self._faiss_index.search(q_vec, k)
            idx_list = [int(i) for i in indices[0].tolist()]
            score_list = [float(s) for s in scores[0].tolist()]
        elif self._sklearn_index is not None:
            distances, indices = self._sklearn_index.kneighbors(q_vec, n_neighbors=k)
            idx_list = [int(i) for i in indices[0].tolist()]
            score_list = [1.0 - float(d) for d in distances[0].tolist()]
        else:
            sims = (self._vectors @ q_vec.T).ravel()
            top = np.argsort(-sims)[:k]
            idx_list = [int(i) for i in top.tolist()]
            score_list = [float(sims[i]) for i in idx_list]

        hits: list[SearchHit] = []
        for idx, score in zip(idx_list, score_list, strict=True):
            if idx < 0 or idx >= len(self._records):
                continue
            rec = self._records[idx]
            hits.append(
                SearchHit(
                    source=rec["source"],
                    chunk_id=rec["chunk_id"],
                    text=rec["text"],
                    heading=rec.get("heading"),
                    score=float(score),
                )
            )
        return hits
