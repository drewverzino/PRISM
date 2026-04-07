"""Tests for TFL (Trend-Follow Long) book."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.signals.books.tfl import TFLBook, _tfl_tsmom, _tfl_oi_confirm, _tfl_volume_trend, _BASE_WEIGHTS
from src.signals.base import validate_forecast


class TestTFLBookOutput:
    def test_compute_returns_dataframe(self, fs):
        book = TFLBook()
        result = book.compute(fs)
        assert isinstance(result, pd.DataFrame)

    def test_columns_are_all_symbols(self, fs):
        book = TFLBook()
        result = book.compute(fs)
        assert set(result.columns) == set(fs._symbols)

    def test_values_in_range(self, fs):
        book = TFLBook()
        result = book.compute(fs)
        valid = result.stack().dropna()
        assert (valid >= -1).all() and (valid <= 1).all()

    def test_has_non_nan_values(self, fs):
        book = TFLBook()
        result = book.compute(fs)
        # After burn-in, most values should be non-NaN
        assert result.iloc[100:].notna().mean().mean() > 0.9

    def test_validate_forecast_passes(self, fs):
        book = TFLBook()
        result = book.compute(fs)
        validate_forecast(result, book_name="tfl")  # should not raise

    def test_not_all_zeros(self, fs):
        book = TFLBook()
        result = book.compute(fs)
        assert result.abs().max().max() > 0.01

    def test_all_universe_assets_present(self, fs):
        book = TFLBook()
        result = book.compute(fs)
        for sym in ["BTC", "ETH", "SOL", "AVAX", "LINK"]:
            assert sym in result.columns


class TestTFLComponents:
    def test_tsmom_returns_three_series(self, fs):
        log_ret = fs.log_returns("BTC", horizon=1)
        result = _tfl_tsmom(log_ret)
        assert isinstance(result, tuple) and len(result) == 3
        for s in result:
            assert isinstance(s, pd.Series)

    def test_tsmom_horizons_in_range(self, fs):
        log_ret = fs.log_returns("BTC", horizon=1)
        s7, s14, s28 = _tfl_tsmom(log_ret)
        for s in (s7, s14, s28):
            valid = s.dropna()
            assert (valid > -1).all() and (valid < 1).all()

    def test_tsmom_burns_in(self, fs):
        log_ret = fs.log_returns("BTC", horizon=1)
        s7, s14, s28 = _tfl_tsmom(log_ret)
        # Need ~28 days for longest lookback + z-score burn-in
        assert s28.iloc[:30].isna().all() or s28.iloc[:10].isna().any()

    def test_tsmom_horizons_share_index(self, fs):
        log_ret = fs.log_returns("BTC", horizon=1)
        s7, s14, s28 = _tfl_tsmom(log_ret)
        assert s7.index.equals(s14.index)
        assert s14.index.equals(s28.index)

    def test_base_weights_sum_to_one(self):
        total = sum(_BASE_WEIGHTS.values())
        assert abs(total - 1.0) < 1e-10

    def test_base_weights_has_horizon_keys(self):
        assert "tsmom_7d" in _BASE_WEIGHTS
        assert "tsmom_14d" in _BASE_WEIGHTS
        assert "tsmom_28d" in _BASE_WEIGHTS
        assert "tsmom" not in _BASE_WEIGHTS

    def test_oi_confirm_empty_oi(self, fs):
        """When OI is empty, oi_confirm returns empty Series."""
        close = fs.close("BTC")
        signal = _tfl_oi_confirm(pd.Series(dtype=float), close)
        assert signal.empty

    def test_oi_confirm_in_range(self, fs):
        oi = fs.open_interest("BTC")
        close = fs.close("BTC")
        signal = _tfl_oi_confirm(oi, close)
        valid = signal.dropna()
        assert (valid >= -1).all() and (valid <= 1).all()

    def test_volume_trend_in_range(self, fs):
        ohlcv = fs.ohlcv("BTC")
        close = fs.close("BTC")
        signal = _tfl_volume_trend(ohlcv, close)
        valid = signal.dropna()
        assert (valid >= -1).all() and (valid <= 1).all()

    def test_volume_trend_is_per_asset(self, fs):
        """Volume trend returns different values for different assets."""
        ohlcv_btc = fs.ohlcv("BTC")
        ohlcv_eth = fs.ohlcv("ETH")
        close_btc = fs.close("BTC")
        close_eth = fs.close("ETH")
        sig_btc = _tfl_volume_trend(ohlcv_btc, close_btc).dropna()
        sig_eth = _tfl_volume_trend(ohlcv_eth, close_eth).dropna()
        common = sig_btc.index.intersection(sig_eth.index)
        assert not (sig_btc.loc[common] == sig_eth.loc[common]).all()


