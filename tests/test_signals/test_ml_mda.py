"""Hermetic test for MDA permutation importance (AFML Ch. 8)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.signals.ml.daily_harness.mda import permutation_importance_oos


def test_mda_ranks_signal_feature_above_noise():
    """A feature that drives the cross-sectional target should outrank pure-noise features."""
    rng = np.random.default_rng(0)
    dates = pd.date_range("2021-01-01", periods=200, freq="D")
    assets = ["A", "B", "C", "D", "E", "F", "G", "H"]  # >= min_assets (6) for cross_sectional_ic
    idx = pd.MultiIndex.from_product([dates, assets], names=["date", "asset"])

    signal = pd.Series(rng.normal(size=len(idx)), index=idx)
    noise1 = pd.Series(rng.normal(size=len(idx)), index=idx)
    noise2 = pd.Series(rng.normal(size=len(idx)), index=idx)
    X = pd.DataFrame({"signal": signal, "noise1": noise1, "noise2": noise2})

    # target aligned to signal (demeaned per date so it is a cross-sectional target)
    y = signal * 1.0
    y = y - y.groupby(level="date").transform("mean")

    # returns panel whose forward (h=1) cross-section ranks track the signal:
    # build returns so that ret[t] ~ signal[t-1] (forward_returns shifts -h, so signal at
    # t must predict ret at t+1). Simplest: make ret[t+1] proportional to signal[t].
    sig_panel = signal.unstack("asset").sort_index()
    ret_panel = sig_panel.shift(1).fillna(0.0) * 0.01

    imp = permutation_importance_oos(X, y, ret_panel, model="linear", n_folds=4, k=None, h=1)
    assert not imp.empty
    assert imp.index[0] == "signal"  # highest importance
    assert imp.loc["signal", "importance"] > imp.loc["noise1", "importance"]
    assert imp.loc["signal", "importance"] > imp.loc["noise2", "importance"]
