"""Retrieval tests using a stub encoder to avoid downloading models."""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from trade_assistant.http_client import UpstreamError
from trade_assistant.retrieval.embeddings import (
    FloatArray,
    HashEmbedder,
    SentenceTransformerEmbedder,
)
from trade_assistant.retrieval.indexer import Indexer
from trade_assistant.retrieval.searcher import Searcher, SearchHit, merge_hits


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


def stub_embedder(dim: int = 16) -> SentenceTransformerEmbedder:
    """The real local-embedder wrapper around a stub encoder (no model download)."""
    return SentenceTransformerEmbedder(model="stub", encoder=StubEncoder(dim=dim))


@pytest.fixture
async def built_index(tmp_path: Path, corpus_dir: Path) -> Path:
    indexer = Indexer(embedder=stub_embedder(16), chunk_tokens=30, overlap=5)
    out = tmp_path / "idx"
    count = await indexer.build(corpus_dir, out)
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


async def test_searcher_returns_top_k_hits(built_index: Path) -> None:
    searcher = Searcher(built_index, embedder=stub_embedder(16))
    hits = await searcher.search("leather boots chapter 64", k=2)
    assert len(hits) == 2
    assert hits[0].source == "a.md"
    assert hits[0].score >= hits[1].score


async def test_searcher_k_respects_index_size(built_index: Path) -> None:
    searcher = Searcher(built_index, embedder=stub_embedder(16))
    all_hits = await searcher.search("cars chapter 87", k=100)
    records = json.loads((built_index / "records.json").read_text())
    assert len(all_hits) == len(records)
    zero_hits = await searcher.search("anything", k=0)
    assert zero_hits == []


async def test_searcher_missing_index_raises(tmp_path: Path) -> None:
    searcher = Searcher(tmp_path / "does-not-exist", embedder=stub_embedder())
    with pytest.raises(FileNotFoundError):
        await searcher.search("test")


async def test_search_many_runs_queries_and_keeps_order(built_index: Path) -> None:
    searcher = Searcher(built_index, embedder=stub_embedder(16), max_concurrency=2)
    results = await searcher.search_many(
        ["leather boots chapter 64", "cellular phones chapter 85", "motor cars chapter 87"], k=1
    )
    assert [r[0].source for r in results] == ["a.md", "b.md", "c.md"]


async def test_search_many_failure_raises_exception_group(built_index: Path) -> None:
    class FlakyEmbedder:
        model = "flaky"

        def __init__(self) -> None:
            self.inner = stub_embedder(16)

        async def embed(self, texts: Sequence[str]) -> FloatArray:
            if "bad" in texts[0]:
                raise UpstreamError("embedding service down", status_code=503)
            return await self.inner.embed(texts)

    searcher = Searcher(built_index, embedder=FlakyEmbedder())
    with pytest.raises(ExceptionGroup) as info:
        await searcher.search_many(["good query", "bad query"], k=1)
    assert info.group_contains(UpstreamError)


def test_merge_hits_dedupes_and_keeps_best_score() -> None:
    def hit(src: str, cid: int, score: float) -> SearchHit:
        return SearchHit(source=src, chunk_id=cid, text="t", heading=None, score=score)

    merged = merge_hits([[hit("a", 0, 0.2), hit("b", 0, 0.5)], [hit("a", 0, 0.9)]], k=5)
    assert [(h.source, h.score) for h in merged] == [("a", 0.9), ("b", 0.5)]
    assert merge_hits([[hit("a", 0, 0.2), hit("b", 0, 0.5)]], k=1)[0].source == "b"


async def test_dimension_mismatch_is_a_clear_error(built_index: Path) -> None:
    searcher = Searcher(built_index, embedder=stub_embedder(8))
    with pytest.raises(ValueError, match="does not match index dimension"):
        await searcher.search("leather")


async def test_searcher_reports_load_state(built_index: Path) -> None:
    searcher = Searcher(built_index, embedder=stub_embedder(16))
    before = (searcher.is_loaded, searcher.num_records)
    await searcher.aload()
    after = (searcher.is_loaded, searcher.num_records)
    assert before == (False, 0)
    assert after[0] is True
    assert after[1] >= 3
    assert searcher.meta["embedding_model"] == "stub"


@pytest.mark.faiss
async def test_faiss_backend_is_used_when_installed(built_index: Path) -> None:
    assert (built_index / "index.faiss").exists()
    searcher = Searcher(built_index, embedder=stub_embedder(16))
    hits = await searcher.search("leather boots chapter 64", k=2)
    assert searcher._faiss_index is not None
    assert hits[0].source == "a.md"


async def test_sklearn_fallback_without_faiss(
    tmp_path: Path, corpus_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A None entry in sys.modules makes `import faiss` raise ImportError,
    # exercising the fallback even where faiss-cpu is installed.
    monkeypatch.setitem(sys.modules, "faiss", None)
    out = tmp_path / "idx-sk"
    await Indexer(embedder=stub_embedder(16), chunk_tokens=30, overlap=5).build(corpus_dir, out)
    assert (out / "sklearn.pkl").exists()
    assert not (out / "index.faiss").exists()

    searcher = Searcher(out, embedder=stub_embedder(16))
    hits = await searcher.search("cellular phones chapter 85", k=2)
    assert searcher._sklearn_index is not None
    assert hits[0].source == "b.md"
    assert hits[0].score >= hits[1].score


async def test_brute_force_fallback_without_ann_index(built_index: Path) -> None:
    for name in ("index.faiss", "sklearn.pkl"):
        (built_index / name).unlink(missing_ok=True)
    searcher = Searcher(built_index, embedder=stub_embedder(16))
    hits = await searcher.search("motor cars chapter 87", k=1)
    assert searcher._faiss_index is None
    assert searcher._sklearn_index is None
    assert hits[0].source == "c.md"


async def test_indexer_rejects_empty_or_missing_corpus(tmp_path: Path) -> None:
    indexer = Indexer(embedder=HashEmbedder())
    with pytest.raises(FileNotFoundError):
        await indexer.build(tmp_path / "nope", tmp_path / "idx")
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="No chunks"):
        await indexer.build(tmp_path / "empty", tmp_path / "idx")
