"""Hermetic tests for causal dynamic-blend weighting."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.signals.ml.daily_harness.dynamic_blend import (
    apply_blend,
    inv_vol_weight,
    regime_conditional_weight,
    rolling_sharpe_weight,
    static_weight,
)


def _dates(n: int) -> pd.DatetimeIndex:
    return pd.date_range("2022-01-01", periods=n, freq="D")


def test_apply_blend_convex():
    d = _dates(3)
    ra = pd.Series([0.02, 0.01, -0.01], index=d)
    rb = pd.Series([0.00, 0.00, 0.00], index=d)
    w = static_weight(0.25, d)
    out = apply_blend(ra, rb, w)
    np.testing.assert_allclose(out.to_numpy(), 0.25 * ra.to_numpy())


def test_inv_vol_weight_causal_and_bounded():
    rng = np.random.default_rng(0)
    d = _dates(120)
    ra = pd.Series(rng.normal(0, 0.01, 120), index=d)  # low vol -> higher weight
    rb = pd.Series(rng.normal(0, 0.05, 120), index=d)  # high vol -> lower weight
    w = inv_vol_weight(ra, rb, window=30)
    assert w.between(0, 1).all()
    # after warmup, lower-vol sleeve A should get > 0.5 on average
    assert w.iloc[40:].mean() > 0.5
    # causal: first value is the neutral fill (no future leak)
    assert w.iloc[0] == 0.5


def test_rolling_sharpe_weight_leans_to_better_sleeve():
    d = _dates(200)
    # A: positive drift; B: zero drift, same vol -> A has higher Sharpe -> weight > 0.5
    rng = np.random.default_rng(1)
    ra = pd.Series(0.002 + rng.normal(0, 0.01, 200), index=d)
    rb = pd.Series(rng.normal(0, 0.01, 200), index=d)
    w = rolling_sharpe_weight(ra, rb, window=40, shrink=0.3)
    assert w.between(0, 1).all()
    assert w.iloc[60:].mean() > 0.5
    # shrink=1.0 collapses to a flat 0.5
    w_flat = rolling_sharpe_weight(ra, rb, window=40, shrink=1.0)
    np.testing.assert_allclose(w_flat.dropna().to_numpy(), 0.5)


def test_regime_conditional_weight_routes_by_regime():
    d = _dates(240)
    rng = np.random.default_rng(2)
    s = pd.Series(np.where(np.arange(240) % 2 == 0, "X", "Y"), index=d)
    # in regime X, A wins; in regime Y, B wins
    ra = pd.Series(np.where(s.to_numpy() == "X", 0.004, -0.001) + rng.normal(0, 0.005, 240), index=d)
    rb = pd.Series(np.where(s.to_numpy() == "Y", 0.004, -0.001) + rng.normal(0, 0.005, 240), index=d)
    w = regime_conditional_weight(ra, rb, s, shrink=0.2, min_periods=10)
    assert w.between(0, 1).all()
    late = w.iloc[120:]
    sx = s.iloc[120:] == "X"
    # after warmup: lean to A in X, to B in Y
    assert late[sx].mean() > late[~sx].mean()


def test_regime_conditional_weight_warmup_neutral():
    d = _dates(10)
    s = pd.Series(["X"] * 10, index=d)
    ra = pd.Series(0.01, index=d)
    rb = pd.Series(0.00, index=d)
    w = regime_conditional_weight(ra, rb, s, shrink=0.5, min_periods=20)
    # never enough history -> stays neutral 0.5
    np.testing.assert_allclose(w.to_numpy(), 0.5)
