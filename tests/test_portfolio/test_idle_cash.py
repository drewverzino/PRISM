"""Tests for the idle-cash yield accounting overlay (src/portfolio/idle_cash.py)."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.portfolio.idle_cash import (
    DAYS_PER_YEAR,
    FALLBACK_DFF_ANNUAL,
    add_idle_cash,
    idle_fraction,
    idle_yield,
)


def _weights(dates, gross):
    """Two-asset book whose |w| sums to *gross* (one long, one short of |gross|/2)."""
    g = float(gross) / 2.0
    return pd.DataFrame({"A": g, "B": -g}, index=dates)


def test_idle_fraction_basic():
    g = pd.Series([0.0, 0.6, 1.0, 12.0])
    f = idle_fraction(g, margin_rate=0.10)
    assert f.iloc[0] == pytest.approx(1.0)            # no positions -> all idle
    assert f.iloc[1] == pytest.approx(0.94)           # 1 - 0.6*0.10
    assert f.iloc[2] == pytest.approx(0.90)
    assert f.iloc[3] == pytest.approx(0.0)            # over-levered -> clipped to 0, not negative


def test_idle_yield_matches_closed_form_with_real_rf():
    dates = pd.date_range("2024-01-01", periods=10, freq="D")
    w = _weights(dates, gross=0.6)
    rf = pd.Series(0.05, index=dates)  # 5% annual, flat
    iy = idle_yield(w, rf, margin_rate=0.10, spread=0.0010)
    # idle_frac=0.94, net rf=0.049, daily = 0.94*0.049/365
    expected = 0.94 * 0.049 / DAYS_PER_YEAR
    assert np.allclose(iy.values, expected)
    assert (iy.index == dates).all()


def test_fallback_dff_used_when_no_series():
    dates = pd.to_datetime(["2021-06-01", "2023-06-01"])  # 2021 ~0%, 2023 ~5%
    w = _weights(dates, gross=0.6)
    iy = idle_yield(w, rf_series=None, margin_rate=0.10, spread=0.0010)
    rf21 = max(0.0, FALLBACK_DFF_ANNUAL[2021] - 0.0010)
    rf23 = max(0.0, FALLBACK_DFF_ANNUAL[2023] - 0.0010)
    assert iy.iloc[0] == pytest.approx(0.94 * rf21 / DAYS_PER_YEAR)
    assert iy.iloc[1] == pytest.approx(0.94 * rf23 / DAYS_PER_YEAR)
    # 2023 (high-rate) idle yield is far larger than 2021 (zero-rate)
    assert iy.iloc[1] > 10 * iy.iloc[0]


def test_add_idle_cash_is_additive_and_aligned():
    dates = pd.date_range("2024-01-01", periods=5, freq="D")
    w = _weights(dates, gross=0.6)
    dr = pd.Series(0.001, index=dates)
    total = add_idle_cash(dr, w, pd.Series(0.05, index=dates), margin_rate=0.10, spread=0.0010)
    iy = idle_yield(w, pd.Series(0.05, index=dates), margin_rate=0.10, spread=0.0010)
    assert np.allclose(total.values, dr.values + iy.values)


def test_idle_yield_annual_magnitude_reasonable():
    # ~0.94 idle at 5% -> ~4.6% annual uplift (compounded daily ~ matches the analysis +3-4pp).
    dates = pd.date_range("2024-01-01", periods=365, freq="D")
    w = _weights(dates, gross=0.6)
    iy = idle_yield(w, pd.Series(0.05, index=dates), margin_rate=0.10, spread=0.0010)
    annual = (1 + iy).prod() - 1
    assert 0.043 < annual < 0.048


def test_empty_weights_returns_empty():
    assert idle_yield(pd.DataFrame()).empty


def test_period_idle_yield_closed_form():
    from src.portfolio.idle_cash import period_idle_yield
    # gross 0.6, margin 0.10 -> frac 0.94; rf 0.05 - 0.001 spread; over 7 days
    y = period_idle_yield(0.6, 0.05, 7, margin_rate=0.10, spread=0.0010)
    assert y == pytest.approx(0.94 * 0.049 * 7 / DAYS_PER_YEAR)
    assert period_idle_yield(12.0, 0.05, 7) == pytest.approx(0.0)  # over-levered -> 0 idle


def test_annual_rf_on_fallback_and_real():
    from src.portfolio.idle_cash import annual_rf_on
    assert annual_rf_on("2023-06-01", None) == pytest.approx(FALLBACK_DFF_ANNUAL[2023])
    real = pd.Series([0.052, 0.053], index=pd.to_datetime(["2024-01-01", "2024-02-01"]))
    assert annual_rf_on("2024-01-15", real) == pytest.approx(0.052)  # ffill from Jan
