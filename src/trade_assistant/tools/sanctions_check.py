"""Sanctions screening against local fixture data."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

_DEFAULT_FIXTURE = Path(__file__).resolve().parent.parent / "fixtures" / "sanctions.sample.json"
_WORD_RE = re.compile(r"[A-Za-z0-9]+")


@lru_cache(maxsize=8)
def _load(fixture_path: str) -> list[dict[str, Any]]:
    with Path(fixture_path).open("r", encoding="utf-8") as f:
        rows: list[dict[str, Any]] = json.load(f)
    return rows


def _tokens(text: str) -> set[str]:
    return {t.lower() for t in _WORD_RE.findall(text or "")}


def _similarity(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def sanctions_check(
    entity: str,
    threshold: float = 0.6,
    fixture_path: Path | None = None,
) -> dict[str, Any]:
    path = fixture_path or _DEFAULT_FIXTURE
    rows = _load(str(path))
    entity_tokens = _tokens(entity)
    entity_lower = (entity or "").strip().lower()

    exact_hits: list[dict[str, Any]] = []
    fuzzy_hits: list[dict[str, Any]] = []
    for row in rows:
        names: list[str] = [row.get("name", "")]
        names.extend(row.get("aliases", []) or [])
        exact_for_row = False
        best_score = 0.0
        best_name: str | None = None
        for name in names:
            if not name:
                continue
            if name.lower() == entity_lower:
                exact_hits.append({**row, "matched_name": name, "score": 1.0})
                exact_for_row = True
                break
            score = _similarity(entity_tokens, _tokens(name))
            if score > best_score:
                best_score = score
                best_name = name
        if not exact_for_row and best_name is not None and best_score >= threshold:
            fuzzy_hits.append({**row, "matched_name": best_name, "score": best_score})

    if exact_hits:
        return {"status": "match", "confidence": "high", "hits": exact_hits}
    if fuzzy_hits:
        fuzzy_hits.sort(key=lambda h: -h["score"])
        return {"status": "possible_match", "confidence": "medium", "hits": fuzzy_hits[:5]}
    return {"status": "clear", "query": entity}
