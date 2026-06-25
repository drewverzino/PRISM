"""Tests for macro sleeve signals and weekly-return construction."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.macro.sleeves import compute_tf_signal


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
