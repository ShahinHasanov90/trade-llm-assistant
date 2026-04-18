"""Load a vector index and run top-k similarity search."""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class SearchHit:
    source: str
    chunk_id: int
    text: str
    heading: str | None
    score: float


class Searcher:
    def __init__(self, index_path: Path, encoder: Any | None = None) -> None:
        self.index_path = Path(index_path)
        self._encoder = encoder
        self._vectors: np.ndarray | None = None
        self._records: list[dict[str, Any]] | None = None
        self._faiss_index: Any = None
        self._sklearn_index: Any = None
        self._meta: dict[str, Any] | None = None

    def _load(self) -> None:
        if self._records is not None:
            return
        if not self.index_path.exists():
            raise FileNotFoundError(f"Index not found: {self.index_path}")
        self._vectors = np.load(self.index_path / "vectors.npy")
        with (self.index_path / "records.json").open("r", encoding="utf-8") as f:
            self._records = json.load(f)
        with (self.index_path / "meta.json").open("r", encoding="utf-8") as f:
            self._meta = json.load(f)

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
                self._sklearn_index = pickle.load(f)

    def _encoder_instance(self) -> Any:
        if self._encoder is not None:
            return self._encoder
        from sentence_transformers import SentenceTransformer

        assert self._meta is not None
        self._encoder = SentenceTransformer(self._meta["embedding_model"])
        return self._encoder

    def embed_query(self, query: str) -> np.ndarray:
        encoder = self._encoder_instance()
        vec = encoder.encode([query], normalize_embeddings=True, convert_to_numpy=True)
        return np.asarray(vec, dtype=np.float32)

    def search(self, query: str, k: int = 5) -> list[SearchHit]:
        self._load()
        assert self._records is not None and self._vectors is not None
        if k <= 0:
            return []
        q_vec = self.embed_query(query)
        return self.search_vector(q_vec, k=k)

    def search_vector(self, q_vec: np.ndarray, k: int = 5) -> list[SearchHit]:
        self._load()
        assert self._records is not None and self._vectors is not None
        k = min(k, len(self._records))
        if k == 0:
            return []

        if self._faiss_index is not None:
            scores, indices = self._faiss_index.search(q_vec, k)
            idx_list = indices[0].tolist()
            score_list = scores[0].tolist()
        elif self._sklearn_index is not None:
            distances, indices = self._sklearn_index.kneighbors(q_vec, n_neighbors=k)
            idx_list = indices[0].tolist()
            score_list = [1.0 - float(d) for d in distances[0].tolist()]
        else:
            sims = (self._vectors @ q_vec.T).ravel()
            top = np.argsort(-sims)[:k]
            idx_list = top.tolist()
            score_list = [float(sims[i]) for i in top]

        hits: list[SearchHit] = []
        for idx, score in zip(idx_list, score_list):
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
