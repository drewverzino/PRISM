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


# --- Sharpe convention: EXCESS of the risk-free rate (deck-wide, 2026) ---------
# Every Sharpe on the deck is excess of the 3M T-bill: SR = mean(r - rf) / std(r) * sqrt(P).
# rf lives in risk_free.json (annualized daily); per-period rf = annualized / P, aligned
# by date. Subtracting rf (rather than rf=0 on idle-cash-inclusive returns) avoids
# crediting the strategy the risk-free rate that the BTC/SPY benchmarks do not earn.
def excess(returns_simple: pd.Series, periods_per_year: float) -> pd.Series:
    """Return SIMPLE returns minus the per-period risk-free rate, aligned by date."""
    rf = to_series(load("risk_free")["annualized_daily"])
    rf_p = rf.reindex(returns_simple.dropna().index, method="ffill") / periods_per_year
    return (returns_simple.dropna() - rf_p).dropna()


def excess_sharpe(returns_simple: pd.Series, periods_per_year: float) -> float:
    """Annualized EXCESS-return Sharpe (deck convention). NaN if < 2 obs or zero std."""
    import numpy as np
    e = excess(returns_simple, periods_per_year)
    if len(e) < 2 or e.std() == 0:
        return float("nan")
    return float(e.mean() / e.std() * np.sqrt(periods_per_year))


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
