"""Build a vector index over corpus chunks."""

from __future__ import annotations

import asyncio
import json
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from trade_assistant.retrieval.chunker import Chunk, chunk_markdown
from trade_assistant.retrieval.embeddings import (
    Embedder,
    FloatArray,
    SentenceTransformerEmbedder,
)


@dataclass
class IndexRecord:
    source: str
    chunk_id: int
    text: str
    heading: str | None


class Indexer:
    def __init__(
        self,
        embedder: Embedder | None = None,
        chunk_tokens: int = 400,
        overlap: int = 40,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> None:
        self.embedder: Embedder = embedder or SentenceTransformerEmbedder(embedding_model)
        self.chunk_tokens = chunk_tokens
        self.overlap = overlap

    @property
    def embedding_model_name(self) -> str:
        return self.embedder.model

    async def embed(self, texts: list[str]) -> FloatArray:
        return await self.embedder.embed(texts)

    def collect_chunks(self, corpus_dir: Path) -> list[Chunk]:
        if not corpus_dir.exists():
            raise FileNotFoundError(f"Corpus directory not found: {corpus_dir}")
        chunks: list[Chunk] = []
        for md_path in sorted(corpus_dir.glob("*.md")):
            chunks.extend(
                chunk_markdown(md_path, chunk_tokens=self.chunk_tokens, overlap=self.overlap)
            )
        return chunks

    async def build(self, corpus_dir: Path, index_path: Path) -> int:
        chunks = await asyncio.to_thread(self.collect_chunks, corpus_dir)
        if not chunks:
            raise ValueError(f"No chunks produced from {corpus_dir}")
        texts = [c.text for c in chunks]
        vectors = await self.embed(texts)
        records = [
            IndexRecord(source=c.source, chunk_id=c.chunk_id, text=c.text, heading=c.heading)
            for c in chunks
        ]
        await asyncio.to_thread(self._persist, index_path, vectors, records)
        return len(records)

    def _persist(
        self,
        index_path: Path,
        vectors: FloatArray,
        records: list[IndexRecord],
    ) -> None:
        index_path.mkdir(parents=True, exist_ok=True)
        np.save(index_path / "vectors.npy", vectors)
        with (index_path / "records.json").open("w", encoding="utf-8") as f:
            json.dump(
                [r.__dict__ for r in records],
                f,
                ensure_ascii=False,
                indent=2,
            )
        meta = {
            "embedding_model": self.embedding_model_name,
            "chunk_tokens": self.chunk_tokens,
            "overlap": self.overlap,
            "num_records": len(records),
            "dim": int(vectors.shape[1]),
        }
        with (index_path / "meta.json").open("w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        try:
            import faiss

            faiss_index = faiss.IndexFlatIP(vectors.shape[1])
            faiss_index.add(vectors)
            faiss.write_index(faiss_index, str(index_path / "index.faiss"))
        except ImportError:
            from sklearn.neighbors import NearestNeighbors

            nn = NearestNeighbors(metric="cosine", algorithm="brute")
            nn.fit(vectors)
            with (index_path / "sklearn.pkl").open("wb") as f:
                pickle.dump(nn, f)
