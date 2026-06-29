from __future__ import annotations

import os

import pandas as pd
import pytest

from src.config import DB_PATH, DEFAULT_SYMBOLS
from src.data.features import FeatureStore
from src.data.store import DataStore
from src.portfolio.pipeline_v4 import run_v4_pipeline

pytestmark = pytest.mark.skipif(
    not os.path.exists(DB_PATH), reason="needs real prism.db (daily pipeline warm-up)"
)


@pytest.fixture(scope="module")
def fs():
    return FeatureStore(DataStore(str(DB_PATH)), DEFAULT_SYMBOLS, "2022-01-01", "2023-06-01")


def test_override_none_is_bit_exact(fs):
    base = run_v4_pipeline(fs, DEFAULT_SYMBOLS, enable_daily_mode=True)
    over = run_v4_pipeline(fs, DEFAULT_SYMBOLS, enable_daily_mode=True, net_forecast_override=None)
    pd.testing.assert_series_equal(base.daily_returns, over.daily_returns)


def test_override_zero_forecast_is_cash(fs):
    base = run_v4_pipeline(fs, DEFAULT_SYMBOLS, enable_daily_mode=True)
    zero = pd.DataFrame(0.0, index=base.net_forecast.index, columns=base.net_forecast.columns)
    res = run_v4_pipeline(fs, DEFAULT_SYMBOLS, enable_daily_mode=True, net_forecast_override=zero)
    # zero forecast -> zero target weights every day -> flat book
    assert float(res.daily_weights.abs().to_numpy().sum()) < 1e-9


def test_override_panel_drives_weights(fs):
    base = run_v4_pipeline(fs, DEFAULT_SYMBOLS, enable_daily_mode=True)
    # constant long-BTC / short-ETH forecast -> book must hold a nonzero net position
    f = pd.DataFrame(0.0, index=base.net_forecast.index, columns=base.net_forecast.columns)
    if "BTC" in f.columns:
        f["BTC"] = 0.8
    if "ETH" in f.columns:
        f["ETH"] = -0.8
    res = run_v4_pipeline(fs, DEFAULT_SYMBOLS, enable_daily_mode=True, net_forecast_override=f)
    assert float(res.daily_weights.abs().to_numpy().sum()) > 0.0
