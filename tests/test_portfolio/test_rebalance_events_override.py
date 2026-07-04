"""Tests for the ``rebalance_events_override`` seam on ``run_v4_pipeline``.

The seam (2026-07-03 dollar-clock experiment) lets callers supply an external
rebalance-eligibility event set that replaces the internal BTC price-CUSUM
events in daily mode, making future gate A/Bs one-line experiments.

Contract under test:
1. Hook present but ``None`` is bit-exact with the default path.
2. Feeding the pipeline's own ``cusum_events`` back through the override
   reproduces the default path exactly — the normalize-and-map logic is a
   faithful identity on the internal event set.
3. An empty override actually takes effect: only the forced
   ``max_rebal_interval_days`` cadence remains.
"""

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


@pytest.fixture(scope="module")
def base(fs):
    return run_v4_pipeline(fs, DEFAULT_SYMBOLS, enable_daily_mode=True)


def test_override_none_is_bit_exact(fs, base):
    over = run_v4_pipeline(
        fs, DEFAULT_SYMBOLS, enable_daily_mode=True, rebalance_events_override=None
    )
    pd.testing.assert_series_equal(base.daily_returns, over.daily_returns, check_exact=True)
    pd.testing.assert_series_equal(base.daily_nav, over.daily_nav, check_exact=True)
    assert base.rebal_dates == over.rebal_dates


def test_override_with_internal_events_is_bit_exact(fs, base):
    over = run_v4_pipeline(
        fs,
        DEFAULT_SYMBOLS,
        enable_daily_mode=True,
        rebalance_events_override=pd.DatetimeIndex(base.cusum_events),
    )
    pd.testing.assert_series_equal(base.daily_returns, over.daily_returns, check_exact=True)
    assert base.rebal_dates == over.rebal_dates


def test_empty_override_forces_interval_cadence_only(fs, base):
    over = run_v4_pipeline(
        fs,
        DEFAULT_SYMBOLS,
        enable_daily_mode=True,
        rebalance_events_override=pd.DatetimeIndex([]),
    )
    # No eligibility events -> only the max_rebal_interval_days forced path fires.
    assert len(over.cusum_events) == 0
    assert 0 < len(over.rebal_dates) < len(base.rebal_dates)
