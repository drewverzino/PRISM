"""Tests for the optimization-free risk-parity combiner."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.macro.combiner import combine_equal_risk, vol_match


def _series(arr, start="2020-01-03") -> pd.Series:
    idx = pd.date_range(start, periods=len(arr), freq="W-FRI")
    return pd.Series(arr, index=idx, dtype=float)


def test_vol_match_scales_to_target():
    rng = np.random.default_rng(1)
    r = _series(rng.standard_normal(300) * 0.05)  # ~5% weekly vol
    matched = vol_match(r, target_weekly_vol=0.02, lookback=63)
    rv = matched.dropna().iloc[100:].std()
    assert 0.012 < rv < 0.028


def test_combine_equal_risk_diversifies_anticorrelated_sleeves():
    rng = np.random.default_rng(2)
    a = _series(rng.standard_normal(400) * 0.03)
    b = _series(-a.to_numpy() + rng.standard_normal(400) * 0.005)  # ~anticorrelated
    combined = combine_equal_risk({"a": a, "b": b}, target_weekly_vol=0.02, lookback=63)
    # combined vol well below each vol-matched sleeve's target (diversification)
    assert combined.dropna().iloc[120:].std() < 0.02
