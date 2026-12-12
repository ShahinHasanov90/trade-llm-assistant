"""Duty rate lookup against local fixture data."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

_DEFAULT_FIXTURE = Path(__file__).resolve().parent.parent / "fixtures" / "duty_rates.sample.json"


@lru_cache(maxsize=8)
def _load(fixture_path: str) -> list[dict[str, Any]]:
    with Path(fixture_path).open("r", encoding="utf-8") as f:
        rows: list[dict[str, Any]] = json.load(f)
    return rows


def _country(value: str) -> str:
    return (value or "").strip().upper()


def _hs(value: str) -> str:
    return "".join(ch for ch in (value or "") if ch.isalnum()).upper()


def duty_rate_lookup(
    hs: str,
    origin: str,
    destination: str,
    fixture_path: Path | None = None,
) -> dict[str, Any]:
    path = fixture_path or _DEFAULT_FIXTURE
    rows = _load(str(path))
    hs_norm = _hs(hs)
    origin_norm = _country(origin)
    dest_norm = _country(destination)

    exact: list[dict[str, Any]] = []
    prefix: list[dict[str, Any]] = []
    for row in rows:
        row_hs = _hs(str(row.get("hs", "")))
        row_dest = _country(str(row.get("destination", "")))
        row_origin = _country(str(row.get("origin", "")))
        if row_dest != dest_norm:
            continue
        if row_origin not in (origin_norm, "ANY", ""):
            continue
        if row_hs == hs_norm:
            exact.append(row)
        elif hs_norm.startswith(row_hs) and row_hs:
            prefix.append(row)

    if exact:
        selected = exact[0]
    elif prefix:
        prefix.sort(key=lambda r: -len(_hs(str(r.get("hs", "")))))
        selected = prefix[0]
    else:
        return {
            "status": "not_found",
            "hs": hs,
            "origin": origin,
            "destination": destination,
        }

    mfn = float(selected.get("mfn_rate", 0.0))
    fta_rate_raw = selected.get("fta_rate")
    fta_rate = float(fta_rate_raw) if fta_rate_raw is not None else None
    preferential = fta_rate if fta_rate is not None and fta_rate < mfn else None

    return {
        "status": "ok",
        "hs": selected.get("hs"),
        "origin": selected.get("origin"),
        "destination": selected.get("destination"),
        "mfn_rate_pct": mfn,
        "fta_name": selected.get("fta_name"),
        "fta_rate_pct": fta_rate,
        "applicable_rate_pct": preferential if preferential is not None else mfn,
        "notes": selected.get("notes", ""),
    }
