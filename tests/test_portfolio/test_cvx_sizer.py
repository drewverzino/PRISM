"""Tests for the optional cvx MVO sizer (src/portfolio/constructor.compute_target_weights_cvx).

Cost-aware mean-variance sizing: maximize alpha'w - cost'|w - w_prev| s.t. a vol-target
constraint w'Σw <= (vol_target·exposure)^2, gross-leverage, per-asset, and net-exposure caps.
Optional alternative to the Carver inverse-vol default; must satisfy the same hard caps.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.portfolio.constructor import compute_target_weights_cvx

ASSETS = ["BTC", "ETH", "SOL", "AVAX", "LINK"]


def _psd_cov(n=5, seed=0, scale=0.6):
    """A well-conditioned annualized PSD covariance for n assets."""
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, n))
    cov = a @ a.T / n + np.eye(n)
    return pd.DataFrame(cov * scale**2, index=ASSETS[:n], columns=ASSETS[:n])


def _inputs(n=5):
    idx = ASSETS[:n]
    forecasts = pd.Series([0.8, -0.6, 0.4, -0.3, 0.5][:n], index=idx)
    conviction = pd.Series(1.0, index=idx)
    vol = pd.Series([0.6, 0.7, 0.9, 1.0, 0.8][:n], index=idx)
    return forecasts, conviction, vol


def test_empty_returns_empty():
    out = compute_target_weights_cvx(
        pd.Series(dtype=float), pd.Series(dtype=float), pd.Series(dtype=float),
        pd.DataFrame(), pd.Series(dtype=float), pd.Series(dtype=float), nav=1e6)
    assert out.empty


def test_respects_per_asset_and_gross_caps():
    f, c, v = _inputs()
    cov = _psd_cov()
    w_prev = pd.Series(0.0, index=ASSETS)
    cost = pd.Series(0.0005, index=ASSETS)
    w = compute_target_weights_cvx(f, c, v, cov, w_prev, cost, nav=1e6,
                                   vol_target=0.15, max_per_asset=0.30, max_gross_leverage=2.0)
    assert (w.abs() <= 0.30 + 1e-6).all()
    assert w.abs().sum() <= 2.0 + 1e-6


def test_respects_vol_target_constraint():
    f, c, v = _inputs()
    cov = _psd_cov()
    w_prev = pd.Series(0.0, index=ASSETS)
    cost = pd.Series(0.0005, index=ASSETS)
    vt = 0.15
    w = compute_target_weights_cvx(f, c, v, cov, w_prev, cost, nav=1e6, vol_target=vt)
    port_var = float(w.values @ cov.values @ w.values)
    assert np.sqrt(port_var) <= vt + 1e-4


def test_turnover_penalty_keeps_position_near_prev_when_cost_high():
    """A large per-asset cost should pin the solution near w_prev (don't trade)."""
    f, c, v = _inputs()
    cov = _psd_cov()
    w_prev = pd.Series([0.1, -0.1, 0.05, 0.0, 0.0], index=ASSETS)
    w_lowcost = compute_target_weights_cvx(f, c, v, cov, w_prev,
                                           pd.Series(1e-6, index=ASSETS), nav=1e6)
    w_highcost = compute_target_weights_cvx(f, c, v, cov, w_prev,
                                            pd.Series(0.5, index=ASSETS), nav=1e6)
    drift_low = (w_lowcost - w_prev).abs().sum()
    drift_high = (w_highcost - w_prev).abs().sum()
    assert drift_high < drift_low


def test_degenerate_cov_falls_back_to_prev():
    """Non-finite / unsolvable covariance returns w_prev rather than raising."""
    f, c, v = _inputs()
    bad_cov = pd.DataFrame(np.full((5, 5), np.nan), index=ASSETS, columns=ASSETS)
    w_prev = pd.Series([0.1, -0.1, 0.0, 0.0, 0.0], index=ASSETS)
    w = compute_target_weights_cvx(f, c, v, bad_cov, w_prev,
                                   pd.Series(0.0005, index=ASSETS), nav=1e6)
    pd.testing.assert_series_equal(w, w_prev)


def test_respects_net_exposure_cap():
    """All-positive forecasts must still net within ±0.20."""
    idx = ASSETS
    f = pd.Series(0.8, index=idx)  # all long
    c = pd.Series(1.0, index=idx)
    v = pd.Series(0.7, index=idx)
    cov = _psd_cov()
    w = compute_target_weights_cvx(f, c, v, cov, pd.Series(0.0, index=idx),
                                   pd.Series(0.0005, index=idx), nav=1e6)
    assert abs(w.sum()) <= 0.20 + 1e-6
