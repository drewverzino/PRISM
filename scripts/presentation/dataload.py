"""Shared loaders for presentation figure scripts.

All figures read from docs/presentation/data/*.json written by dump_results.py —
no figure computes strategy results itself (single source of truth).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parents[2] / "docs" / "presentation" / "data"


def load(name: str) -> dict:
    return json.loads((DATA / f"{name}.json").read_text())


def to_series(d: dict[str, float]) -> pd.Series:
    s = pd.Series(d)
    s.index = pd.to_datetime(s.index)
    return s.sort_index()


REGIME_NAMES = {0: "trending", 1: "choppy", 2: "stress"}


def regime_spans(states: pd.Series) -> list[tuple[pd.Timestamp, pd.Timestamp, str]]:
    """Collapse a daily regime-state series into contiguous (start, end, name) spans."""
    states = states.dropna().astype(int)
    spans: list[tuple[pd.Timestamp, pd.Timestamp, str]] = []
    if states.empty:
        return spans
    start = states.index[0]
    cur = states.iloc[0]
    for ts, v in states.items():
        if v != cur:
            spans.append((start, ts, REGIME_NAMES.get(cur, "choppy")))
            start, cur = ts, v
    spans.append((start, states.index[-1], REGIME_NAMES.get(cur, "choppy")))
    return spans
