"""Tests for TFL (Trend-Follow Long) book."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.signals.books.tfl import TFLBook, _tfl_tsmom, _tfl_oi_confirm, _tfl_volume_trend, _TFL_EXCLUDE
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


class TestTFLPerBookGating:
    """Tests for 9-asset per-book gating: DOT excluded from TFL."""

    def test_dot_in_exclude_set(self):
        assert "DOT" in _TFL_EXCLUDE

    def test_dot_is_all_nan_in_9asset(self, fs9):
        """DOT must produce all-NaN in TFL (anti-predictive IC)."""
        result = TFLBook().compute(fs9)
        assert "DOT" in result.columns
        assert result["DOT"].isna().all(), "DOT should be all NaN in TFL"

    def test_atom_near_xrp_are_active_in_9asset(self, fs9):
        """ATOM, NEAR, XRP must produce non-NaN TFL signals (after burn-in)."""
        result = TFLBook().compute(fs9)
        for sym in ["ATOM", "NEAR", "XRP"]:
            assert sym in result.columns
            active = result[sym].iloc[100:].dropna()
            assert len(active) > 0, f"{sym} has no non-NaN TFL values after burn-in"

    def test_9asset_values_in_range(self, fs9):
        result = TFLBook().compute(fs9)
        valid = result.drop(columns=["DOT"]).stack().dropna()
        assert (valid >= -1).all() and (valid <= 1).all()


class TestTFLComponents:
    def test_tsmom_in_range(self, fs):
        log_ret = fs.log_returns("BTC", horizon=1)
        signal = _tfl_tsmom(log_ret)
        valid = signal.dropna()
        assert (valid > -1).all() and (valid < 1).all()

    def test_tsmom_burns_in(self, fs):
        log_ret = fs.log_returns("BTC", horizon=1)
        signal = _tfl_tsmom(log_ret)
        # Need ~28 days for longest lookback + z-score burn-in
        assert signal.iloc[:30].isna().all() or signal.iloc[:10].isna().any()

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


