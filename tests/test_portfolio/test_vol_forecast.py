"""Causality and correctness tests for the volatility forecasters.

The single most important property here is *causality*: the forecast attached to
date ``t`` must depend only on data observed at or before ``t``. The definitive
test (``test_*_forecast_at_t_invariant_to_future``) appends future data to the
input and asserts the forecast at ``t`` is bit-for-bit unchanged. A lookahead bug
that inflates a volatility forecast is exactly the class of error PRISM's CLAUDE.md
Rule 5 warns against, so it is tested adversarially rather than by inspection.

References
----------
- Corsi, F. (2009). "A Simple Approximate Long-Memory Model of Realized
  Volatility." *Journal of Financial Econometrics* 7(2), 174-196.
- Bollerslev, T. (1986). "Generalized Autoregressive Conditional
  Heteroskedasticity." *Journal of Econometrics* 31(3), 307-327.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.portfolio.vol_forecast import (
    _har_design_matrix,
    garch_forecast,
    har_rv_forecast,
)


# ---------------------------------------------------------------------------
# Synthetic fixtures
# ---------------------------------------------------------------------------

def _synth_rv(n: int = 900, seed: int = 7) -> pd.Series:
    """A persistent, strictly-positive daily realized-vol series (log-AR(1))."""
    rng = np.random.default_rng(seed)
    log_rv = np.zeros(n)
    log_rv[0] = np.log(0.03)  # ~daily RV level (decimal, not annualized)
    for i in range(1, n):
        log_rv[i] = 0.97 * log_rv[i - 1] + 0.03 * np.log(0.03) + 0.10 * rng.standard_normal()
    idx = pd.date_range("2019-01-01", periods=n, freq="D")
    return pd.Series(np.exp(log_rv), index=idx, name="rv_daily")


def _synth_returns(n: int = 900, seed: int = 11) -> pd.Series:
    """A GARCH-like daily return series (decimal) with volatility clustering."""
    rng = np.random.default_rng(seed)
    r = np.zeros(n)
    sig2 = np.full(n, 4e-4)  # ~2% daily
    for i in range(1, n):
        sig2[i] = 5e-5 + 0.08 * r[i - 1] ** 2 + 0.90 * sig2[i - 1]
        r[i] = np.sqrt(sig2[i]) * rng.standard_normal()
    idx = pd.date_range("2019-01-01", periods=n, freq="D")
    return pd.Series(r, index=idx, name="ret")


# ---------------------------------------------------------------------------
# HAR regressor construction (hand-checked)
# ---------------------------------------------------------------------------

def test_har_design_matrix_hand_checked():
    """RV_d/RV_w/RV_m at date t use only data <= t (lag-1 daily, 5-day, 22-day means)."""
    # Toy series: rv[i] = i+1 for i=0..29  -> values 1..30
    vals = np.arange(1, 31, dtype=float)
    idx = pd.date_range("2020-01-01", periods=30, freq="D")
    rv = pd.Series(vals, index=idx)

    X = _har_design_matrix(rv)
    # At date index 25 (value 26), the lag-1 daily = rv[24] = 25.
    t = idx[25]
    assert X.loc[t, "rv_d"] == pytest.approx(25.0)
    # weekly = mean of last 5 obs available at t (lag1..lag5) = mean(25,24,23,22,21)=23
    assert X.loc[t, "rv_w"] == pytest.approx(np.mean([25, 24, 23, 22, 21]))
    # monthly = mean of last 22 obs (lag1..lag22) = mean(25,24,...,4) = mean(4..25)
    assert X.loc[t, "rv_m"] == pytest.approx(np.mean(np.arange(4, 26)))


def test_har_design_matrix_is_causal_lag1():
    """RV_d must be the *previous* day's RV, never the contemporaneous one."""
    rv = _synth_rv(n=100)
    X = _har_design_matrix(rv)
    # rv_d at t equals rv shifted by 1 (strictly past)
    shifted = rv.shift(1)
    common = X.dropna().index
    assert np.allclose(X.loc[common, "rv_d"].values, shifted.loc[common].values)


# ---------------------------------------------------------------------------
# Causality: forecast at t invariant to FUTURE data (the definitive test)
# ---------------------------------------------------------------------------

def test_har_forecast_at_t_invariant_to_future():
    """Appending future RV must not change any forecast at or before the cutoff."""
    rv = _synth_rv(n=900)
    cutoff = rv.index[700]

    full = har_rv_forecast(rv, horizon=1, min_train=504)
    truncated = har_rv_forecast(rv.loc[:cutoff], horizon=1, min_train=504)

    common = full.loc[:cutoff].dropna().index.intersection(truncated.dropna().index)
    assert len(common) > 50, "expected a non-trivial overlap of forecast dates"
    # Bit-for-bit identical: the forecast at each t used only data <= t.
    assert np.allclose(
        full.loc[common].values, truncated.loc[common].values, rtol=0, atol=1e-12
    ), "HAR forecast at t changed when future data was appended -> LOOKAHEAD"


def test_har_forecast_h7_invariant_to_future():
    rv = _synth_rv(n=900)
    cutoff = rv.index[700]
    full = har_rv_forecast(rv, horizon=7, min_train=504)
    truncated = har_rv_forecast(rv.loc[:cutoff], horizon=7, min_train=504)
    common = full.loc[:cutoff].dropna().index.intersection(truncated.dropna().index)
    assert len(common) > 50
    assert np.allclose(full.loc[common].values, truncated.loc[common].values, atol=1e-12)


def test_garch_forecast_at_t_invariant_to_future():
    """Appending future returns must not change any GARCH forecast at/before cutoff.

    GARCH is refit on a rolling window; the refit at each anchor uses only data
    <= the anchor, so appending future returns leaves earlier forecasts unchanged.
    """
    r = _synth_returns(n=900)
    cutoff = r.index[700]

    full = garch_forecast(r, horizon=1, refit_window=504, refit_every=21)
    truncated = garch_forecast(r.loc[:cutoff], horizon=1, refit_window=504, refit_every=21)

    common = full.loc[:cutoff].dropna().index.intersection(truncated.dropna().index)
    assert len(common) > 30, "expected a non-trivial overlap of forecast dates"
    # GARCH fits are deterministic given identical input windows -> identical output.
    assert np.allclose(
        full.loc[common].values, truncated.loc[common].values, rtol=1e-8, atol=1e-10
    ), "GARCH forecast at t changed when future data was appended -> LOOKAHEAD"


# ---------------------------------------------------------------------------
# Units / sanity
# ---------------------------------------------------------------------------

def test_har_forecast_units_and_sanity():
    rv = _synth_rv(n=900)
    f = har_rv_forecast(rv, horizon=1, min_train=504).dropna()
    assert len(f) > 100
    assert np.isfinite(f).all()
    assert (f > 0).all()
    # synthetic daily RV ~0.03 -> annualized ~0.03*sqrt(365) ~ 0.57; allow a wide band
    assert f.median() > 0.10 and f.median() < 3.0


def test_garch_forecast_units_and_sanity():
    r = _synth_returns(n=900)
    f = garch_forecast(r, horizon=1, refit_window=504, refit_every=21).dropna()
    assert len(f) > 50
    assert np.isfinite(f).all()
    assert (f > 0).all()
    # ~2% daily -> annualized ~0.02*sqrt(365) ~ 0.38; allow a wide plausible band
    assert f.median() > 0.05 and f.median() < 3.0


def test_har_window_rolling_vs_expanding_differ():
    """A finite rolling window must generally differ from expanding (sanity that
    the `window` argument is actually wired through). The rolling window must be
    >= min_train, else it can never accumulate enough training rows."""
    rv = _synth_rv(n=1300)
    exp = har_rv_forecast(rv, horizon=1, min_train=378, window=None).dropna()
    roll = har_rv_forecast(rv, horizon=1, min_train=378, window=504).dropna()
    common = exp.index.intersection(roll.index)
    assert len(common) > 50
    # Not identical (different training samples).
    assert not np.allclose(exp.loc[common].values, roll.loc[common].values)
