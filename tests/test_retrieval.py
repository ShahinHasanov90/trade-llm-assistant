"""Retrieval tests using a stub encoder to avoid downloading models."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from trade_assistant.retrieval.indexer import Indexer
from trade_assistant.retrieval.searcher import Searcher


class StubEncoder:
    """Deterministic hashing encoder. Returns normalized vectors of fixed dim."""

    def __init__(self, dim: int = 16) -> None:
        self.dim = dim

    def encode(
        self,
        texts: list[str],
        normalize_embeddings: bool = True,
        convert_to_numpy: bool = True,
    ) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in t.lower().split():
                bucket = hash(tok) % self.dim
                vectors[i, bucket] += 1.0
        if normalize_embeddings:
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            vectors = vectors / norms
        return vectors


@pytest.fixture
def corpus_dir(tmp_path: Path) -> Path:
    d = tmp_path / "corpus"
    d.mkdir()
    (d / "a.md").write_text(
        "# Footwear\nLeather boots chapter 64 customs import duty rate.",
        encoding="utf-8",
    )
    (d / "b.md").write_text(
        "# Electronics\nCellular phones chapter 85 ITA zero tariff.",
        encoding="utf-8",
    )
    (d / "c.md").write_text(
        "# Vehicles\nMotor cars chapter 87 passenger electric battery.",
        encoding="utf-8",
    )
    return d


@pytest.fixture
def built_index(tmp_path: Path, corpus_dir: Path) -> Path:
    indexer = Indexer(chunk_tokens=30, overlap=5)
    indexer._encoder = StubEncoder(dim=16)
    out = tmp_path / "idx"
    count = indexer.build(corpus_dir, out)
    assert count >= 3
    return out


def test_indexer_persists_expected_files(built_index: Path) -> None:
    assert (built_index / "vectors.npy").exists()
    assert (built_index / "records.json").exists()
    assert (built_index / "meta.json").exists()
    meta = json.loads((built_index / "meta.json").read_text())
    assert meta["num_records"] >= 3
    assert meta["dim"] == 16
    records = json.loads((built_index / "records.json").read_text())
    assert all("source" in r and "text" in r for r in records)


def test_searcher_returns_top_k_hits(built_index: Path) -> None:
    encoder = StubEncoder(dim=16)
    searcher = Searcher(built_index, encoder=encoder)
    hits = searcher.search("leather boots chapter 64", k=2)
    assert len(hits) == 2
    assert hits[0].source == "a.md"
    assert hits[0].score >= hits[1].score


def test_searcher_k_respects_index_size(built_index: Path) -> None:
    encoder = StubEncoder(dim=16)
    searcher = Searcher(built_index, encoder=encoder)
    all_hits = searcher.search("cars chapter 87", k=100)
    records = json.loads((built_index / "records.json").read_text())
    assert len(all_hits) == len(records)
    zero_hits = searcher.search("anything", k=0)
    assert zero_hits == []


def test_searcher_missing_index_raises(tmp_path: Path) -> None:
    searcher = Searcher(tmp_path / "does-not-exist", encoder=StubEncoder())
    with pytest.raises(FileNotFoundError):
        searcher.search("test")
