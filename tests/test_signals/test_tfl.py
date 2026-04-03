"""Tests for TFL (Trend-Follow Long) book."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.signals.books.tfl import TFLBook, _tfl_tsmom, _tfl_oi_confirm, _tfl_breadth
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

    def test_breadth_in_range(self, fs):
        panel = fs.price_panel()
        signal = _tfl_breadth(panel)
        valid = signal.dropna()
        assert (valid > -1).all() and (valid < 1).all()

    def test_breadth_is_market_wide(self, fs):
        """Breadth returns a single Series (not per-asset)."""
        panel = fs.price_panel()
        signal = _tfl_breadth(panel)
        assert isinstance(signal, pd.Series)
