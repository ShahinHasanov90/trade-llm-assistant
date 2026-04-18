"""HS code lookup against local fixture data."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

_DEFAULT_FIXTURE = Path(__file__).resolve().parent.parent / "fixtures" / "hs_codes.sample.json"


@lru_cache(maxsize=8)
def _load(fixture_path: str) -> dict[str, dict[str, Any]]:
    with Path(fixture_path).open("r", encoding="utf-8") as f:
        data = json.load(f)
    table: dict[str, dict[str, Any]] = {}
    for entry in data:
        table[str(entry["code"]).strip()] = entry
    return table


def _normalize(code: str) -> str:
    return "".join(ch for ch in code if ch.isalnum()).upper()


def hs_lookup(code: str, fixture_path: Path | None = None) -> dict[str, Any]:
    path = fixture_path or _DEFAULT_FIXTURE
    table = _load(str(path))
    normalized = _normalize(code)

    if normalized in table:
        return {"status": "exact", "match": table[normalized]}

    for length in (8, 6, 4, 2):
        prefix = normalized[:length]
        if prefix in table:
            return {
                "status": "prefix",
                "matched_prefix": prefix,
                "match": table[prefix],
            }

    prefix_hits = [
        entry
        for key, entry in table.items()
        if normalized and key.startswith(normalized[:4])
    ]
    if prefix_hits:
        return {"status": "partial", "candidates": prefix_hits[:5]}

    return {"status": "not_found", "code": code}
