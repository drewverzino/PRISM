"""build_hmm_features vol_feature selection (parkinson | realized)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.features import FeatureStore
from src.data.store import DataStore
from src.regime.hmm import build_hmm_features


@pytest.fixture
def store_with_rv():
    s = DataStore(":memory:")
    dates = pd.date_range("2024-01-01", periods=90, freq="D").strftime("%Y-%m-%d").tolist()
    rng = np.random.default_rng(0)
    for sym, base in [("BTC", 40000.0), ("ETH", 2500.0)]:
        close = base + np.cumsum(rng.standard_normal(90) * base * 0.02)
        high = close * (1 + np.abs(rng.standard_normal(90) * 0.01))
        low = close * (1 - np.abs(rng.standard_normal(90) * 0.01))
        s.upsert("ohlcv_spot", pd.DataFrame({
            "symbol": sym, "date": dates, "open": close * 0.999,
            "high": high, "low": low, "close": close,
            "volume": rng.integers(1_000_000, 5_000_000, 90).astype(float),
            "source": "binance_global",
        }))
        s.upsert("funding_rate", pd.DataFrame({
            "symbol": sym, "date": dates, "rate": rng.standard_normal(90) * 2e-4,
            "source": "binance_global",
        }))
        # realized_vol distinctly different from parkinson (constant 0.9 on 365 clock)
        s.upsert("realized_vol", pd.DataFrame({
            "symbol": sym, "date": dates, "rv_5m": np.full(90, 0.90),
            "n_bars": 288, "source": "binance_global",
        }))
    yield s
    s.close()


def test_vol_feature_default_is_parkinson(store_with_rv):
    fs = FeatureStore(store_with_rv, ["BTC", "ETH"], "2024-01-01", "2024-04-01")
    default = build_hmm_features(fs)
    park = build_hmm_features(fs, vol_feature="parkinson")
    pd.testing.assert_frame_equal(default, park)


def test_vol_feature_realized_changes_apmem(store_with_rv):
    fs = FeatureStore(store_with_rv, ["BTC", "ETH"], "2024-01-01", "2024-04-01")
    park = build_hmm_features(fs, vol_feature="parkinson")
    rv = build_hmm_features(fs, vol_feature="realized")
    # The 4 non-vol features are identical; apmem_innovation differs.
    common = park.index.intersection(rv.index)
    assert len(common) > 0
    for col in ["autocorr_lag5", "xs_dispersion", "funding_level", "signed_breadth"]:
        pd.testing.assert_series_equal(park.loc[common, col], rv.loc[common, col])
    assert not np.allclose(
        park.loc[common, "apmem_innovation"].values,
        rv.loc[common, "apmem_innovation"].values,
    )


def test_vol_feature_rejects_invalid(store_with_rv):
    fs = FeatureStore(store_with_rv, ["BTC"], "2024-01-01", "2024-04-01")
    with pytest.raises(ValueError, match="vol_feature"):
        build_hmm_features(fs, vol_feature="bogus")


# --- Phase 2b: extra_features (microstructure emissions) ---

def test_extra_features_default_empty_is_base(store_with_rv):
    fs = FeatureStore(store_with_rv, ["BTC", "ETH"], "2024-01-01", "2024-04-01")
    base = build_hmm_features(fs)
    explicit = build_hmm_features(fs, extra_features=())
    pd.testing.assert_frame_equal(base, explicit)
    assert list(base.columns) == ["apmem_innovation", "autocorr_lag5",
        "xs_dispersion", "funding_level", "signed_breadth"]


def test_extra_features_appends_columns(store_with_rv):
    dates = pd.date_range("2024-01-01", periods=90, freq="D").strftime("%Y-%m-%d").tolist()
    rng = np.random.default_rng(1)
    for sym in ["BTC", "ETH"]:
        store_with_rv.upsert("order_flow", pd.DataFrame({
            "symbol": sym, "date": dates,
            "taker_buy_ratio": np.clip(0.5 + rng.standard_normal(90) * 0.05, 0, 1),
            "net_taker_base": rng.standard_normal(90) * 1000,
            "quote_volume": rng.uniform(1e8, 5e8, 90),
            "n_trades": rng.integers(int(1e5), int(5e5), 90), "source": "binance_global",
        }))
    fs = FeatureStore(store_with_rv, ["BTC", "ETH"], "2024-01-01", "2024-04-01")
    out = build_hmm_features(fs, extra_features=("vol_of_vol", "order_flow_imbalance"))
    assert "vol_of_vol" in out.columns and "order_flow_imbalance" in out.columns
    assert len(out) > 0


def test_extra_features_rejects_unknown(store_with_rv):
    fs = FeatureStore(store_with_rv, ["BTC"], "2024-01-01", "2024-04-01")
    with pytest.raises(ValueError, match="extra_features"):
        build_hmm_features(fs, extra_features=("bogus",))


def test_extra_features_cross_asset_corr(store_with_rv):
    """cross_asset_corr appends a market-wide co-movement column in [-1, 1]."""
    fs = FeatureStore(store_with_rv, ["BTC", "ETH"], "2024-01-01", "2024-04-01")
    out = build_hmm_features(fs, extra_features=("cross_asset_corr",))
    assert "cross_asset_corr" in out.columns
    assert len(out) > 0
    v = out["cross_asset_corr"].dropna()
    assert ((v >= -1.0001) & (v <= 1.0001)).all()


def test_extra_features_vix_stress(store_with_rv):
    """vix_stress appends a macro fear-surprise column; weekday VIX ffilled to 24/7 clock."""
    vix_dates = pd.bdate_range("2024-01-01", periods=65).strftime("%Y-%m-%d").tolist()
    rng = np.random.default_rng(7)
    store_with_rv.upsert("vix", pd.DataFrame({
        "date": vix_dates,
        "close": np.clip(18 + rng.standard_normal(65) * 3, 9, 80),
        "source": "yfinance",
    }))
    fs = FeatureStore(store_with_rv, ["BTC", "ETH"], "2024-01-01", "2024-04-01")
    out = build_hmm_features(fs, extra_features=("vix_stress",))
    assert "vix_stress" in out.columns
    assert len(out) > 0
    assert out["vix_stress"].notna().all()   # ffill bridged weekends -> no NaN after dropna
