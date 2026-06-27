"""Tests for FeatureStore and normalization utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.features import FeatureStore, cross_sectional_rank, z_score_normalize
from src.data.store import DataStore


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def store():
    """In-memory DataStore with a small set of pre-populated rows."""
    s = DataStore(":memory:")

    dates = pd.date_range("2024-01-01", periods=60, freq="D").strftime("%Y-%m-%d").tolist()
    np.random.seed(42)

    # ohlcv_spot: BTC and ETH
    for symbol, base in [("BTC", 40000.0), ("ETH", 2500.0)]:
        close = base + np.cumsum(np.random.randn(60) * base * 0.02)
        high = close * (1 + np.abs(np.random.randn(60) * 0.01))
        low = close * (1 - np.abs(np.random.randn(60) * 0.01))
        df = pd.DataFrame({
            "symbol": symbol,
            "date": dates,
            "open": close * 0.999,
            "high": high,
            "low": low,
            "close": close,
            "volume": np.random.randint(1_000_000, 5_000_000, 60).astype(float),
            "source": "yfinance",
        })
        s.upsert("ohlcv_spot", df)

    # funding_rate: BTC
    fr_df = pd.DataFrame({
        "symbol": "BTC",
        "date": dates,
        "rate": np.random.randn(60) * 0.0002,
        "source": "gate",
    })
    s.upsert("funding_rate", fr_df)

    # open_interest: BTC
    oi_df = pd.DataFrame({
        "symbol": "BTC",
        "date": dates,
        "oi": np.random.uniform(5e9, 15e9, 60),
        "source": "gate",
    })
    s.upsert("open_interest", oi_df)

    # liquidations: BTC
    liq_df = pd.DataFrame({
        "symbol": "BTC",
        "date": dates,
        "liq_long": np.random.uniform(1e6, 50e6, 60),
        "liq_short": np.random.uniform(1e6, 50e6, 60),
        "liq_total": np.random.uniform(2e6, 100e6, 60),
        "source": "gate",
    })
    s.upsert("liquidations", liq_df)

    # mvrv + nupl: BTC
    mvrv_df = pd.DataFrame({
        "symbol": "BTC",
        "date": dates,
        "mvrv": np.random.uniform(1.0, 3.0, 60),
        "source": "coinmetrics",
    })
    s.upsert("mvrv", mvrv_df)

    nupl_df = pd.DataFrame({
        "symbol": "BTC",
        "date": dates,
        "nupl": np.random.uniform(0.0, 0.7, 60),
        "source": "coinmetrics",
    })
    s.upsert("nupl", nupl_df)

    # dvol: BTC
    dvol_df = pd.DataFrame({
        "symbol": "BTC",
        "date": dates,
        "dvol": np.random.uniform(40.0, 90.0, 60),
        "source": "deribit",
    })
    s.upsert("dvol", dvol_df)

    # fear_greed
    fg_df = pd.DataFrame({
        "date": dates,
        "value": np.random.randint(10, 90, 60),
        "classification": "Neutral",
        "source": "alternative",
    })
    s.upsert("fear_greed", fg_df)

    # recession_prob
    rp_df = pd.DataFrame({
        "date": dates,
        "prob": np.random.uniform(0, 20, 60),
        "source": "fred",
    })
    s.upsert("recession_prob", rp_df)

    yield s
    s.close()


@pytest.fixture
def fs(store):
    return FeatureStore(store, ["BTC", "ETH"], "2024-01-01", "2024-03-01")


# ---------------------------------------------------------------------------
# z_score_normalize
# ---------------------------------------------------------------------------

class TestZScoreNormalize:
    def test_output_in_tanh_range(self):
        s = pd.Series(np.random.randn(100))
        result = z_score_normalize(s, window=20)
        # tanh output is strictly in (-1, 1) for finite inputs
        valid = result.dropna()
        assert (valid > -1).all() and (valid < 1).all()

    def test_burns_in_correctly(self):
        """First (min_periods - 1) values should be NaN."""
        s = pd.Series(np.random.randn(100))
        result = z_score_normalize(s, window=20, min_periods=10)
        assert result.iloc[:9].isna().all()
        assert result.iloc[9:].notna().all()

    def test_constant_series_returns_zero(self):
        """Constant input → std=0 → z≈0 → tanh(0)=0."""
        s = pd.Series([5.0] * 50)
        result = z_score_normalize(s, window=10)
        valid = result.dropna()
        assert (valid.abs() < 1e-6).all()

    def test_default_min_periods(self):
        """Default min_periods should be max(window//2, 10)."""
        s = pd.Series(np.random.randn(100))
        result = z_score_normalize(s, window=30)
        # min_periods = max(15, 10) = 15 → first 14 should be NaN
        assert result.iloc[:14].isna().all()

    def test_class_staticmethod_matches_module_function(self):
        s = pd.Series(np.random.randn(50))
        assert (
            FeatureStore.z_score_normalize(s, 10).equals(z_score_normalize(s, 10))
        )


# ---------------------------------------------------------------------------
# cross_sectional_rank
# ---------------------------------------------------------------------------

class TestCrossSecionalRank:
    def test_output_in_minus1_plus1(self):
        df = pd.DataFrame(np.random.randn(20, 4), columns=["A", "B", "C", "D"])
        result = cross_sectional_rank(df)
        assert (result >= -1).all().all()
        assert (result <= 1).all().all()

    def test_highest_gets_plus1(self):
        """The largest value in a row should map to +1."""
        df = pd.DataFrame({"A": [1.0], "B": [2.0], "C": [3.0]})
        result = cross_sectional_rank(df)
        assert abs(result["C"].iloc[0] - 1.0) < 1e-9

    def test_lowest_ranked_below_zero(self):
        """Lowest asset maps to 2*(1/n) - 1 < 0, not exactly -1 (formula is rank/n based)."""
        df = pd.DataFrame({"A": [1.0], "B": [2.0], "C": [3.0]})
        result = cross_sectional_rank(df)
        assert result["A"].iloc[0] < 0
        assert result["B"].iloc[0] > result["A"].iloc[0]

    def test_nan_preserved(self):
        df = pd.DataFrame({"A": [1.0, np.nan], "B": [2.0, 3.0]})
        result = cross_sectional_rank(df)
        assert np.isnan(result["A"].iloc[1])

    def test_class_staticmethod_matches_module_function(self):
        df = pd.DataFrame(np.random.randn(10, 3))
        pd.testing.assert_frame_equal(
            FeatureStore.cross_sectional_rank(df),
            cross_sectional_rank(df),
        )


# ---------------------------------------------------------------------------
# Raw data accessors
# ---------------------------------------------------------------------------

class TestRawAccessors:
    def test_ohlcv_returns_dataframe(self, fs):
        df = fs.ohlcv("BTC")
        assert not df.empty
        assert set(["open", "high", "low", "close", "volume"]).issubset(df.columns)

    def test_ohlcv_drops_symbol_and_source(self, fs):
        df = fs.ohlcv("BTC")
        assert "symbol" not in df.columns
        assert "source" not in df.columns

    def test_close_is_series(self, fs):
        s = fs.close("BTC")
        assert isinstance(s, pd.Series)
        assert not s.empty

    def test_close_unknown_symbol_returns_empty(self, fs):
        s = fs.close("UNKNOWN")
        assert s.empty

    def test_funding_rate_series(self, fs):
        s = fs.funding_rate("BTC")
        assert isinstance(s, pd.Series)
        assert not s.empty

    def test_funding_rate_missing_symbol_empty(self, fs):
        s = fs.funding_rate("ETH")  # no ETH funding in fixture
        assert s.empty

    def test_open_interest_series(self, fs):
        s = fs.open_interest("BTC")
        assert not s.empty

    def test_liquidations_columns(self, fs):
        df = fs.liquidations("BTC")
        assert set(df.columns) == {"liq_long", "liq_short", "liq_total"}

    def test_mvrv_series(self, fs):
        s = fs.mvrv("BTC")
        assert not s.empty

    def test_mvrv_unknown_symbol_empty(self, fs):
        s = fs.mvrv("SOL")
        assert s.empty

    def test_nupl_series(self, fs):
        s = fs.nupl("BTC")
        assert not s.empty

    def test_dvol_series(self, fs):
        s = fs.dvol("BTC")
        assert not s.empty

    def test_fear_greed_series(self, fs):
        s = fs.fear_greed()
        assert not s.empty

    def test_recession_prob_series(self, fs):
        s = fs.recession_prob()
        assert not s.empty

    def test_missing_market_wide_returns_empty(self, fs):
        # google_trends not populated in fixture → should return empty Series
        s = fs.google_trends()
        assert s.empty


# ---------------------------------------------------------------------------
# Caching
# ---------------------------------------------------------------------------

class TestCaching:
    def test_same_object_returned_on_second_call(self, fs):
        """Cache should return the same DataFrame object, not a re-query."""
        df1 = fs.ohlcv("BTC")
        df2 = fs.ohlcv("BTC")
        assert df1 is df2

    def test_clear_cache_forces_reload(self, fs):
        df1 = fs.ohlcv("BTC")
        fs.clear_cache()
        df2 = fs.ohlcv("BTC")
        # After clearing, a new object is created (different identity)
        assert df1 is not df2
        # But content should be equal
        pd.testing.assert_frame_equal(df1, df2)


# ---------------------------------------------------------------------------
# Derived features
# ---------------------------------------------------------------------------

class TestDerivedFeatures:
    def test_log_returns_length(self, fs):
        ret = fs.log_returns("BTC", horizon=1)
        close = fs.close("BTC")
        assert len(ret) == len(close)

    def test_log_returns_first_is_nan(self, fs):
        ret = fs.log_returns("BTC", horizon=1)
        assert np.isnan(ret.iloc[0])

    def test_log_returns_horizon_7_shifts_correctly(self, fs):
        ret = fs.log_returns("BTC", horizon=7)
        assert ret.iloc[:7].isna().all()

    def test_parkinson_vol_positive(self, fs):
        vol = fs.parkinson_vol("BTC", window=10)
        valid = vol.dropna()
        assert (valid > 0).all()

    def test_parkinson_vol_annualized_range(self, fs):
        """Annualized crypto vol should be in a plausible range (20%–300%)."""
        vol = fs.parkinson_vol("BTC", window=10)
        valid = vol.dropna()
        assert (valid > 0.05).all()
        assert (valid < 5.0).all()

    def test_price_panel_shape(self, fs):
        panel = fs.price_panel()
        assert set(panel.columns) == {"BTC", "ETH"}
        assert len(panel) == len(fs.close("BTC"))

    def test_log_returns_panel_shape(self, fs):
        panel = fs.log_returns_panel(horizon=7)
        assert set(panel.columns) == {"BTC", "ETH"}

    def test_breadth_in_zero_one(self, fs):
        b = fs.breadth(ma_window=10)
        valid = b.dropna()
        assert (valid >= 0).all()
        assert (valid <= 1).all()

    def test_price_panel_cached(self, fs):
        p1 = fs.price_panel()
        p2 = fs.price_panel()
        assert p1 is p2


def test_featurestore_exposes_store(tmp_path):
    from src.data.store import DataStore
    from src.data.features import FeatureStore
    store = DataStore(str(tmp_path / "t.db"))
    fs = FeatureStore(store, ["BTC"], "2022-01-01", "2022-02-01")
    assert fs.store is store
    store.close()


# ---------------------------------------------------------------------------
# realized_vol (5m RV accessor; 252-rescaled, parkinson fallback)
# ---------------------------------------------------------------------------

def test_realized_vol_rescales_365_to_252(store):
    """rv_5m is stored on the 365-day clock; the accessor rescales to 252."""
    dates = pd.date_range("2024-01-01", periods=60, freq="D").strftime("%Y-%m-%d").tolist()
    rv_df = pd.DataFrame({
        "symbol": "BTC", "date": dates,
        "rv_5m": np.full(60, 0.80),      # 80% annualized on the 365 clock
        "n_bars": 288, "source": "binance_global",
    })
    store.upsert("realized_vol", rv_df)
    fs = FeatureStore(store, ["BTC", "ETH"], "2024-01-01", "2024-03-01")
    rv = fs.realized_vol("BTC", 21).dropna()
    assert np.isclose(rv.iloc[-1], 0.80 * np.sqrt(252.0 / 365.0), atol=1e-9)


def test_realized_vol_falls_back_to_parkinson_when_missing(store):
    """No realized_vol rows for ETH -> identical to parkinson_vol."""
    fs = FeatureStore(store, ["BTC", "ETH"], "2024-01-01", "2024-03-01")
    rv = fs.realized_vol("ETH", 21)
    pk = fs.parkinson_vol("ETH", 21)
    pd.testing.assert_series_equal(rv, pk, check_names=False)


def test_realized_vol_rejects_nondefault_window(store):
    fs = FeatureStore(store, ["BTC"], "2024-01-01", "2024-03-01")
    with pytest.raises(NotImplementedError):
        fs.realized_vol("BTC", 30)


def test_realized_vol_panel_shape(store):
    fs = FeatureStore(store, ["BTC", "ETH"], "2024-01-01", "2024-03-01")
    panel = fs.realized_vol_panel(21)
    assert list(panel.columns) == ["BTC", "ETH"]
    assert len(panel) > 0


def test_order_flow_accessor(store):
    dates = pd.date_range("2024-01-01", periods=60, freq="D").strftime("%Y-%m-%d").tolist()
    store.upsert("order_flow", pd.DataFrame({
        "symbol": "BTC", "date": dates,
        "taker_buy_ratio": np.clip(0.5 + np.random.randn(60) * 0.05, 0, 1),
        "net_taker_base": np.random.randn(60) * 1000,
        "quote_volume": np.random.uniform(1e8, 5e8, 60),
        "n_trades": np.random.randint(int(1e5), int(5e5), 60),
        "source": "binance_global",
    }))
    fs = FeatureStore(store, ["BTC", "ETH"], "2024-01-01", "2024-03-01")
    of = fs.order_flow("BTC")
    assert set(["taker_buy_ratio", "net_taker_base", "quote_volume"]).issubset(of.columns)
    assert not of.empty
    assert fs.order_flow("ETH").empty   # no ETH rows -> empty
