# tests/test_beta_hedge.py
import numpy as np
import pandas as pd
import pytest

from src.validation import beta_hedge as bh


def _dates(n: int) -> pd.DatetimeIndex:
    return pd.date_range("2022-01-01", periods=n, freq="D")


def test_causal_beta_recovers_constant_beta_and_is_causal():
    rng = np.random.default_rng(0)
    n = 400
    idx = _dates(n)
    mkt = pd.Series(rng.standard_normal(n) * 0.03, index=idx)
    strat = 0.5 * mkt + pd.Series(rng.standard_normal(n) * 0.004, index=idx)
    b = bh.causal_beta(strat, mkt, window=90, min_obs=60, lag=1)
    assert b.dropna().mean() == pytest.approx(0.5, abs=0.1)
    # causal: with min_obs=60 + lag=1 the first valid beta lands at index 60, so 0..59 are NaN
    assert b.iloc[:60].isna().all()


def test_apply_beta_hedge_reduces_market_correlation():
    rng = np.random.default_rng(1)
    n = 500
    idx = _dates(n)
    mkt = pd.Series(rng.standard_normal(n) * 0.03, index=idx)
    strat = 0.8 * mkt + pd.Series(rng.standard_normal(n) * 0.004, index=idx)
    b = bh.causal_beta(strat, mkt, window=90, min_obs=60, lag=1)
    h = bh.apply_beta_hedge(strat, mkt, b)
    # only assess rows where a real causal beta was applied (warm-up rows pass through unhedged)
    common = b.dropna().index.intersection(h.dropna().index)
    raw = abs(np.corrcoef(strat.reindex(common), mkt.reindex(common))[0, 1])
    hedged = abs(np.corrcoef(h.reindex(common), mkt.reindex(common))[0, 1])
    assert hedged < raw
    assert hedged < 0.25


def test_apply_beta_hedge_falls_back_to_unhedged_when_beta_nan():
    idx = _dates(5)
    strat = pd.Series([0.01, 0.02, -0.01, 0.0, 0.03], index=idx)
    mkt = pd.Series([0.02, 0.01, -0.02, 0.01, 0.0], index=idx)
    beta = pd.Series([np.nan, np.nan, 1.0, 1.0, 1.0], index=idx)
    h = bh.apply_beta_hedge(strat, mkt, beta)
    # first two dates: beta NaN -> unhedged (equal to strat)
    assert h.iloc[0] == pytest.approx(strat.iloc[0])
    assert h.iloc[2] == pytest.approx(strat.iloc[2] - 1.0 * mkt.iloc[2])
