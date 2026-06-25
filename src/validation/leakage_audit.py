"""Lookahead/leakage audit utilities.

A pipeline component is *causal* iff its value at date t does not change when data
after t is appended. This module provides a perturbation-based checker used to PROVE
that the causal components (rolling IC weights, HMM states) are leak-free — and thus
that the walk-forward out-of-sample results are genuinely out-of-sample.
"""
from __future__ import annotations

import pandas as pd


def _to_comparable(index: pd.Index, cutoff) -> tuple[pd.Index, object]:
    """Return (index, cutoff) as comparable types.

    Handles the common case where the index is an Arrow-backed string index
    (ISO date strings) while cutoff is a pd.Timestamp. Converts both to
    pd.DatetimeIndex / pd.Timestamp so comparison works correctly.
    """
    if index.dtype == object or str(index.dtype) == "str":
        # String index — convert to DatetimeIndex; normalise cutoff to date string
        index = pd.to_datetime(index)
        cutoff = pd.Timestamp(cutoff)
    return index, cutoff


def causality_max_diff(short, long, cutoff) -> float:
    """Max |short - long| over rows with index <= cutoff (and shared columns).

    ``short`` and ``long`` are the SAME component computed on a shorter vs longer
    data history (pd.Series or pd.DataFrame, date-indexed). Returns 0.0 iff the
    component is causal up to ``cutoff`` (appending future data left the past untouched).

    Accepts both DatetimeIndex and ISO-date string indexes (the latter is produced
    by ``compute_rolling_book_ic_weights`` via Arrow-backed string storage).
    """
    # Normalise indexes so <= comparison works regardless of index dtype
    short_idx, cutoff_a = _to_comparable(short.index, cutoff)
    long_idx, cutoff_b = _to_comparable(long.index, cutoff)

    a = short.set_axis(short_idx).loc[short_idx <= cutoff_a]
    b = long.set_axis(long_idx).loc[long_idx <= cutoff_b]
    common = a.index.intersection(b.index)
    a, b = a.loc[common], b.loc[common]
    if isinstance(a, pd.DataFrame):
        cols = a.columns.intersection(b.columns)
        a, b = a[cols], b[cols]
    diff = (a - b).abs()
    m = diff.max()
    m = float(m.max()) if isinstance(m, pd.Series) else float(m)
    return 0.0 if pd.isna(m) else m


def assert_causal(short, long, cutoff, tol: float = 1e-9, name: str = "component") -> float:
    """Assert a component is causal up to ``cutoff``; returns the max diff."""
    d = causality_max_diff(short, long, cutoff)
    assert d <= tol, (
        f"{name} LEAKS: values at/<= {cutoff} change by {d:.2e} when future data is appended"
    )
    return d
