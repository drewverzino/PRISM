"""Tests for the Corwin-Schultz / Abdi-Ranaldo spread estimators.

Validation strategy: simulate an efficient price random walk plus a bid-ask
bounce of KNOWN spread, build daily OHLC, and confirm the estimators recover the
injected spread (the standard way to validate these estimators).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.lake.spread_estimate import abdi_ranaldo, corwin_schultz


def _simulate(n_days: int = 500, ticks: int = 300, spread: float = 0.001,
              vol: float = 0.0004, seed: int = 7):
    """Daily OHLC from an efficient random walk + bid-ask bounce of size *spread*."""
    rng = np.random.default_rng(seed)
    highs, lows, closes = [], [], []
    log_p = np.log(100.0)
    for _ in range(n_days):
        steps = rng.normal(0, vol, ticks).cumsum()
        eff = log_p + steps
        signs = rng.choice([-1.0, 1.0], ticks)
        obs = np.exp(eff + signs * (spread / 2.0))   # observed = efficient ± half-spread
        highs.append(obs.max()); lows.append(obs.min()); closes.append(obs[-1])
        log_p = eff[-1]
    idx = pd.date_range("2022-01-01", periods=n_days)
    return (pd.Series(highs, idx), pd.Series(lows, idx), pd.Series(closes, idx))


def test_abdi_ranaldo_recovers_known_spread():
    # AR is the trusted estimator (real-L1 validation 2026-06-27 confirmed AR is
    # the cleaner of the two). It should recover the injected spread reasonably.
    h, l, c = _simulate(spread=0.0010)            # 10 bps
    rec_bps = abdi_ranaldo(h, l, c, window=40).dropna().mean() * 1e4
    assert 3.0 < rec_bps < 22.0, f"AR recovered {rec_bps:.1f} bps (expected ~10)"


def test_corwin_schultz_is_upward_biased_vs_ar():
    # CS is known to be upward-biased relative to AR when volatility is large
    # relative to the spread (confirmed on real data: CS > AR for every asset).
    # We assert the documented ordering rather than an absolute recovery.
    h, l, c = _simulate(spread=0.0010)
    cs = corwin_schultz(h, l, 40).dropna().mean()
    ar = abdi_ranaldo(h, l, c, 40).dropna().mean()
    assert cs >= ar, "CS should be >= AR (its known upward bias)"
    assert cs > 0, "CS should be positive"


def test_estimators_increase_with_spread():
    h5, l5, c5 = _simulate(spread=0.0005, seed=11)    # 5 bps
    h25, l25, c25 = _simulate(spread=0.0025, seed=11)  # 25 bps
    cs5 = corwin_schultz(h5, l5, 40).dropna().mean()
    cs25 = corwin_schultz(h25, l25, 40).dropna().mean()
    ar5 = abdi_ranaldo(h5, l5, c5, 40).dropna().mean()
    ar25 = abdi_ranaldo(h25, l25, c25, 40).dropna().mean()
    assert cs25 > cs5, "CS should increase with the injected spread"
    assert ar25 > ar5, "AR should increase with the injected spread"


def test_causal_no_lookahead():
    # CS/AR at index t must not change when future rows are appended.
    h, l, c = _simulate(n_days=120, spread=0.001)
    full_cs = corwin_schultz(h, l, 21)
    trunc_cs = corwin_schultz(h.iloc[:100], l.iloc[:100], 21)
    # values at the overlapping tail (indices 60..99) must match exactly
    pd.testing.assert_series_equal(full_cs.iloc[60:100], trunc_cs.iloc[60:100])
