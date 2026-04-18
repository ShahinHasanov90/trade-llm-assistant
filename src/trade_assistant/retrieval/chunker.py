"""Split markdown/plain text into overlapping chunks."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

_WORD_RE = re.compile(r"\S+")


@dataclass(frozen=True)
class Chunk:
    source: str
    chunk_id: int
    text: str
    heading: str | None = None


def _split_sections(markdown: str) -> list[tuple[str | None, str]]:
    lines = markdown.splitlines()
    sections: list[tuple[str | None, list[str]]] = []
    current_heading: str | None = None
    current_body: list[str] = []
    for line in lines:
        if line.startswith("#"):
            if current_body:
                sections.append((current_heading, current_body))
                current_body = []
            current_heading = line.lstrip("#").strip() or None
        else:
            current_body.append(line)
    if current_body or current_heading is not None:
        sections.append((current_heading, current_body))
    return [(h, "\n".join(body).strip()) for h, body in sections if "\n".join(body).strip()]


def chunk_text(
    text: str,
    source: str,
    chunk_tokens: int = 400,
    overlap: int = 40,
    heading: str | None = None,
    start_id: int = 0,
) -> list[Chunk]:
    if chunk_tokens <= 0:
        raise ValueError("chunk_tokens must be positive")
    if overlap < 0 or overlap >= chunk_tokens:
        raise ValueError("overlap must be non-negative and smaller than chunk_tokens")

    words = _WORD_RE.findall(text)
    if not words:
        return []

    step = chunk_tokens - overlap
    chunks: list[Chunk] = []
    idx = start_id
    for start in range(0, len(words), step):
        window = words[start : start + chunk_tokens]
        if not window:
            break
        chunks.append(
            Chunk(
                source=source,
                chunk_id=idx,
                text=" ".join(window),
                heading=heading,
            )
        )
        idx += 1
        if start + chunk_tokens >= len(words):
            break
    return chunks


def chunk_markdown(
    path: Path,
    chunk_tokens: int = 400,
    overlap: int = 40,
) -> list[Chunk]:
    markdown = path.read_text(encoding="utf-8")
    source = path.name
    sections = _split_sections(markdown)
    if not sections:
        return chunk_text(markdown, source=source, chunk_tokens=chunk_tokens, overlap=overlap)

    all_chunks: list[Chunk] = []
    counter = 0
    for heading, body in sections:
        section_chunks = chunk_text(
            body,
            source=source,
            chunk_tokens=chunk_tokens,
            overlap=overlap,
            heading=heading,
            start_id=counter,
        )
        all_chunks.extend(section_chunks)
        counter += len(section_chunks)
    return all_chunks
