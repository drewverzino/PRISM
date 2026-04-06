"""Tests for TFL (Trend-Follow Long) book."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from src.signals.books.tfl import TFLBook, _tfl_tsmom, _tfl_oi_confirm, _tfl_volume_trend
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


class TestTFLMacroSignals:
    """Tests for TFL-6 (copper/gold) and TFL-7 (credit spread) components."""

    def test_copper_gold_ratio_called(self, fs):
        """TFL compute() invokes fs.copper_gold_ratio()."""
        book = TFLBook()
        with patch.object(fs, "copper_gold_ratio", wraps=fs.copper_gold_ratio) as mock_cg:
            book.compute(fs)
            mock_cg.assert_called_once()

    def test_credit_spread_called(self, fs):
        """TFL compute() invokes fs.credit_spread()."""
        book = TFLBook()
        with patch.object(fs, "credit_spread", wraps=fs.credit_spread) as mock_cs:
            book.compute(fs)
            mock_cs.assert_called_once()

    def test_output_shape_unchanged(self, fs):
        """Adding TFL-6/7 does not change output shape (dates x symbols)."""
        book = TFLBook()
        result = book.compute(fs)
        assert isinstance(result, pd.DataFrame)
        assert set(result.columns) == set(fs._symbols)
        assert len(result) > 0

    def test_values_still_in_range(self, fs):
        """Output values remain in [-1, 1] after adding new components."""
        book = TFLBook()
        result = book.compute(fs)
        valid = result.stack().dropna()
        assert (valid >= -1).all() and (valid <= 1).all()

    def test_works_with_empty_macro_signals(self, fs):
        """TFL book produces valid output when macro signals return empty Series."""
        book = TFLBook()
        with patch.object(fs, "copper_gold_ratio", return_value=pd.Series(dtype=float)):
            with patch.object(fs, "credit_spread", return_value=pd.Series(dtype=float)):
                result = book.compute(fs)
                assert isinstance(result, pd.DataFrame)
                assert set(result.columns) == set(fs._symbols)
                valid = result.stack().dropna()
                assert (valid >= -1).all() and (valid <= 1).all()

    def test_validate_forecast_with_macro_signals(self, fs):
        """validate_forecast still passes with new components."""
        book = TFLBook()
        result = book.compute(fs)
        validate_forecast(result, book_name="tfl")  # should not raise
