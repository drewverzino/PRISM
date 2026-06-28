# tests/test_signals/test_registry_daily.py
from __future__ import annotations

import numpy as np
import pandas as pd

from src.signals.ml.feature_pool.registry_daily import DAILY_REGISTRY


def test_daily_registry_names_unique_and_tagged():
    names = [r.name for r in DAILY_REGISTRY]
    assert len(names) == len(set(names)), "duplicate daily recipe names"
    assert all(r.book == "daily" for r in DAILY_REGISTRY)
    assert all(r.kind in ("ts", "xs") for r in DAILY_REGISTRY)
    # both a TS and an XS variant exist for a representative intraday column
    assert "id_realized_skew_ts" in names and "id_realized_skew_xs" in names


def test_daily_registry_builds_named_columns():
    # Each recipe.build returns a (dates x assets) frame keyed by the spec name.
    from src.signals.ml.feature_pool.registry_daily import _INTRADAY_COLS
    assert "realized_skew" in _INTRADAY_COLS and "oi_intraday_change" in _INTRADAY_COLS


# ---------------------------------------------------------------------------
# Task 7: short-horizon + cross-asset recipes
# ---------------------------------------------------------------------------

from src.data.features import FeatureStore
from src.data.store import DataStore
from src.signals.ml.feature_pool.library import build_daily_feature_library


def _fs_with_prices():
    store = DataStore(":memory:")
    dates = pd.date_range("2022-01-01", periods=400, freq="D").strftime("%Y-%m-%d").tolist()
    rng = np.random.default_rng(0)
    for sym, base in [("BTC", 30000.0), ("ETH", 2000.0), ("SOL", 80.0)]:
        close = base * np.cumprod(1 + rng.normal(0, 0.03, 400))
        store.upsert("ohlcv_spot", pd.DataFrame({
            "symbol": sym, "date": dates, "open": close * 0.999,
            "high": close * 1.02, "low": close * 0.98, "close": close,
            "volume": rng.uniform(1e8, 5e8, 400), "source": "yf"}))
        store.upsert("funding_rate", pd.DataFrame({
            "symbol": sym, "date": dates, "rate": rng.normal(1e-4, 3e-4, 400), "source": "g"}))
        store.upsert("open_interest", pd.DataFrame({
            "symbol": sym, "date": dates, "oi": rng.uniform(1e9, 2e9, 400), "source": "g"}))
    return FeatureStore(store, ["BTC", "ETH", "SOL"], "2022-01-01", "2023-01-31")


def test_short_horizon_and_cross_asset_recipes_present():
    names = [r.name for r in DAILY_REGISTRY]
    for h in (1, 2, 3, 5):
        assert f"mom_{h}d_ts" in names and f"rev_{h}d_xs" in names
        assert f"funding_chg_{h}d_ts" in names and f"oi_chg_{h}d_ts" in names
    assert "beta_btc_60d_ts" in names and "corr_btc_60d_ts" in names


def test_short_horizon_recipes_have_real_coverage():
    fs = _fs_with_prices()
    lib = build_daily_feature_library(fs)
    panel = lib["mom_5d_ts"]
    assert panel.notna().to_numpy().mean() > 0.0   # price-based => real data
    arr = panel.to_numpy(); arr = arr[~pd.isna(arr)]
    assert arr.max() <= 3.0 + 1e-6 and arr.min() >= -3.0 - 1e-6


# ---------------------------------------------------------------------------
# Task 8: universal causal/bounded/deterministic gate tests
# ---------------------------------------------------------------------------

def test_daily_library_bounded_and_deterministic():
    fs = _fs_with_prices()
    a = build_daily_feature_library(fs)
    b = build_daily_feature_library(fs)
    assert len(a) == len(DAILY_REGISTRY)
    for name, panel in a.items():
        arr = panel.to_numpy(); arr = arr[~pd.isna(arr)]
        if arr.size:
            assert arr.max() <= 3.0 + 1e-6 and arr.min() >= -3.0 - 1e-6, name
        pd.testing.assert_frame_equal(a[name], b[name])


def test_daily_library_no_future_leak():
    store = _fs_with_prices().store
    short = build_daily_feature_library(FeatureStore(store, ["BTC", "ETH", "SOL"], "2022-01-01", "2022-09-30"))
    long = build_daily_feature_library(FeatureStore(store, ["BTC", "ETH", "SOL"], "2022-01-01", "2023-01-31"))
    for name in short:
        a = short[name].loc[:"2022-09-30"]
        b = long[name].loc[:"2022-09-30"]
        common = a.index.intersection(b.index)
        aa, bb = a.loc[common], b.loc[common]
        mask = (aa.notna() & bb.notna()).to_numpy()
        if mask.any():
            assert np.allclose(aa.to_numpy()[mask], bb.to_numpy()[mask], atol=1e-9), name
