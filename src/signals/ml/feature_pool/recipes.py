"""Causal recipe primitives for the Phase-2 feature library.

A RecipeSpec binds a feature name to its theory-home book, kind, coverage class, and a
causal build(fs) -> (dates x assets) DataFrame. Builders compose the causal primitives in
src/signals/signal_processing.py (ts_standardize already applies .shift(1) internally) —
NEVER full-sample fit, NEVER forward returns.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd

from src.signals.signal_processing import ts_standardize, xs_standardize


@dataclass(frozen=True)
class RecipeSpec:
    """One feature: name, theory-home book, kind, coverage class, causal builder.

    book   : 'tf' | 'ct' | 'fc' | 'xbook'  (theory anchor; partition may share via overlap)
    kind   : 'ts' (per-asset own-history) | 'xs' (cross-sectional)
    coverage: a CoverageClass key (masks.py)
    build  : fs -> (dates x assets) causal panel, values roughly in [-3, 3] (z) or [-1, 1]
    """
    name: str
    book: str
    kind: str
    coverage: str
    build: Callable[[object], pd.DataFrame]


def per_symbol_ts(fs, fn: Callable[[object, str], pd.Series]) -> pd.DataFrame:
    """Assemble a (dates x assets) panel by applying a per-symbol causal Series fn.

    Empty symbols (no data) contribute an all-NaN column after the outer align.
    """
    cols = {}
    for s in fs._symbols:
        out = fn(fs, s)
        cols[s] = out if isinstance(out, pd.Series) else pd.Series(dtype=float)
    return pd.DataFrame(cols)


def panel_xs(fs, fn: Callable[[object, str], pd.Series]) -> pd.DataFrame:
    """Build a per-symbol raw panel then cross-sectionally standardize each date."""
    return xs_standardize(per_symbol_ts(fs, fn))


def broadcast_ts(fs, fn: Callable[[object], pd.Series]) -> pd.DataFrame:
    """Compute a single market-wide causal Series then broadcast to every asset column."""
    s = fn(fs)
    return pd.DataFrame({sym: s for sym in fs._symbols})


def interaction(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """Elementwise product of two aligned (dates x assets) panels (interaction feature)."""
    return a * b


__all__ = ["RecipeSpec", "per_symbol_ts", "panel_xs", "broadcast_ts",
           "interaction", "ts_standardize", "xs_standardize"]
