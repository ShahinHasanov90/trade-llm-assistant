"""Corpus chunking, embedding, and vector search."""

from trade_assistant.retrieval.chunker import Chunk, chunk_markdown, chunk_text
from trade_assistant.retrieval.embeddings import (
    Embedder,
    HashEmbedder,
    HttpEmbedder,
    SentenceTransformerEmbedder,
)
from trade_assistant.retrieval.indexer import Indexer, IndexRecord
from trade_assistant.retrieval.searcher import Searcher, SearchHit, merge_hits

__all__ = [
    "Chunk",
    "chunk_markdown",
    "chunk_text",
    "Embedder",
    "HashEmbedder",
    "HttpEmbedder",
    "SentenceTransformerEmbedder",
    "Indexer",
    "IndexRecord",
    "Searcher",
    "SearchHit",
    "merge_hits",
]
