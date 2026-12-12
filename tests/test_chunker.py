"""Chunker tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from trade_assistant.retrieval.chunker import chunk_markdown, chunk_text


def test_chunk_text_basic_split() -> None:
    text = " ".join([f"word{i}" for i in range(100)])
    chunks = chunk_text(text, source="doc.md", chunk_tokens=30, overlap=5)
    assert len(chunks) > 1
    assert all(c.source == "doc.md" for c in chunks)
    assert chunks[0].chunk_id == 0
    assert chunks[1].chunk_id == 1
    first_words = chunks[0].text.split()
    second_words = chunks[1].text.split()
    assert first_words[-5:] == second_words[:5]


def test_chunk_text_rejects_bad_overlap() -> None:
    with pytest.raises(ValueError, match="overlap"):
        chunk_text("hello world", source="s", chunk_tokens=10, overlap=10)
    with pytest.raises(ValueError, match="chunk_tokens"):
        chunk_text("hello world", source="s", chunk_tokens=0, overlap=0)


def test_chunk_text_empty_returns_empty() -> None:
    assert chunk_text("", source="empty.md") == []
    assert chunk_text("   \n\t  ", source="empty.md") == []


def test_chunk_markdown_splits_by_heading(tmp_path: Path) -> None:
    body = (
        "# Intro\n"
        + " ".join([f"intro{i}" for i in range(60)])
        + "\n\n## Details\n"
        + " ".join([f"det{i}" for i in range(60)])
        + "\n"
    )
    path = tmp_path / "doc.md"
    path.write_text(body, encoding="utf-8")
    chunks = chunk_markdown(path, chunk_tokens=40, overlap=5)
    assert len(chunks) >= 2
    headings = {c.heading for c in chunks}
    assert "Intro" in headings
    assert "Details" in headings
    assert all(c.source == "doc.md" for c in chunks)
    ids = [c.chunk_id for c in chunks]
    assert ids == sorted(ids)
    assert len(set(ids)) == len(ids)
