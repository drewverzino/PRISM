"""Shared fixtures for validation layer tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

N_WEEKS = 200


@pytest.fixture(scope="module")
def weekly_returns():
    """Synthetic weekly portfolio returns with slight positive drift."""
    rng = np.random.default_rng(11)
    dates = pd.date_range("2022-01-07", periods=N_WEEKS, freq="W-FRI").strftime("%Y-%m-%d")
    rets = rng.normal(0.002, 0.03, N_WEEKS)  # ~10% annual return, ~21% annual vol
    return pd.Series(rets, index=dates, name="portfolio_return")


@pytest.fixture(scope="module")
def positive_returns():
    """Returns with a strong positive Sharpe (~2.0 annualized)."""
    rng = np.random.default_rng(22)
    dates = pd.date_range("2022-01-07", periods=N_WEEKS, freq="W-FRI").strftime("%Y-%m-%d")
    rets = rng.normal(0.008, 0.03, N_WEEKS)  # ~40% annual / ~21% vol
    return pd.Series(rets, index=dates, name="portfolio_return")


@pytest.fixture(scope="module")
def random_returns():
    """Pure noise returns — zero expected Sharpe."""
    rng = np.random.default_rng(33)
    dates = pd.date_range("2022-01-07", periods=N_WEEKS, freq="W-FRI").strftime("%Y-%m-%d")
    rets = rng.normal(0.0, 0.03, N_WEEKS)
    return pd.Series(rets, index=dates, name="portfolio_return")


@pytest.fixture(scope="module")
def vol_series():
    """Synthetic BTC 30d Parkinson vol aligned to weekly dates."""
    rng = np.random.default_rng(44)
    dates = pd.date_range("2022-01-07", periods=N_WEEKS, freq="W-FRI").strftime("%Y-%m-%d")
    return pd.Series(rng.uniform(0.3, 0.9, N_WEEKS), index=dates, name="vol_30d")


@pytest.fixture(scope="module")
def adx_series():
    """Synthetic ADX(14) aligned to weekly dates."""
    rng = np.random.default_rng(55)
    dates = pd.date_range("2022-01-07", periods=N_WEEKS, freq="W-FRI").strftime("%Y-%m-%d")
    return pd.Series(rng.uniform(10, 40, N_WEEKS), index=dates, name="adx_14")
