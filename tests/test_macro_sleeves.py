"""Tests for macro sleeve signals and weekly-return construction."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.macro.sleeves import (
    build_sleeve_weekly_returns,
    compute_equity_carry_signal,
    compute_tf_signal,
)


def _daily(prices) -> pd.Series:
    idx = pd.date_range("2018-01-01", periods=len(prices), freq="D")
    return pd.Series(prices, index=idx, dtype=float)


def test_tf_signal_all_up_is_plus_one():
    s = _daily(np.linspace(100, 200, 300))  # >252d strictly increasing
    assert compute_tf_signal(s).dropna().iloc[-1] == 1.0


def test_tf_signal_all_down_is_minus_one():
    s = _daily(np.linspace(200, 100, 300))
    assert compute_tf_signal(s).dropna().iloc[-1] == -1.0


def test_tf_signal_is_causal_no_lookahead():
    s = _daily(np.r_[np.linspace(100, 200, 300), np.linspace(200, 100, 60)])
    tf_full = compute_tf_signal(s)
    tf_trunc = compute_tf_signal(s.iloc[:300])
    common = tf_full.index[260:300]
    pd.testing.assert_series_equal(tf_full.loc[common], tf_trunc.loc[common])


def test_tf_signal_values_are_in_blend_set():
    rng = np.random.default_rng(0)
    s = _daily(100 + rng.standard_normal(400).cumsum())
    vals = set(np.round(compute_tf_signal(s).dropna().unique(), 6))
    assert vals.issubset({-1.0, round(-1 / 3, 6), round(1 / 3, 6), 1.0})


def test_equity_carry_bounded_and_finite_on_constant_spread():
    idx = pd.date_range("2018-01-01", periods=200, freq="W-FRI")
    div_yield = pd.Series(0.020, index=idx)  # 2% TTM dividend yield
    tbill = pd.Series(0.005, index=idx)       # 0.5% T-bill
    carry = compute_equity_carry_signal(div_yield, tbill, z_window_weeks=104)
    assert carry.abs().max() <= 1.0
    assert np.isfinite(carry.to_numpy()).all()


def test_equity_carry_sign_tracks_widening_spread():
    idx = pd.date_range("2018-01-01", periods=200, freq="W-FRI")
    spread = pd.Series(np.linspace(-0.01, 0.03, 200), index=idx)  # widens over time
    div_yield = spread + 0.005
    tbill = pd.Series(0.005, index=idx)
    carry = compute_equity_carry_signal(div_yield, tbill, z_window_weeks=104)
    assert carry.dropna().iloc[-1] > 0


def test_sleeve_return_applies_lagged_signal_no_turnover_cost():
    widx = pd.date_range("2020-01-03", periods=6, freq="W-FRI")
    weekly_close = pd.Series([100, 110, 121, 121, 133.1, 146.41], index=widx)
    signal = pd.Series(1.0, index=widx)  # constant long
    out = build_sleeve_weekly_returns(weekly_close, signal, cost_bps=5.0)
    # week 2: lagged signal (=1) * (110/100 - 1) = 0.10, no turnover after first entry
    assert abs(out.loc[widx[1]] - 0.10) < 1e-9


def test_sleeve_return_charges_turnover_on_flip():
    widx = pd.date_range("2020-01-03", periods=4, freq="W-FRI")
    weekly_close = pd.Series([100.0, 100.0, 100.0, 100.0], index=widx)  # flat price
    signal = pd.Series([1.0, -1.0, -1.0, -1.0], index=widx)  # flip after week 1
    out = build_sleeve_weekly_returns(weekly_close, signal, cost_bps=5.0)
    # flat price => week 3 return is purely -turnover (|Δpos|=2 * 5bps = 10bps)
    assert abs(out.loc[widx[2]] - (-0.0010)) < 1e-9
