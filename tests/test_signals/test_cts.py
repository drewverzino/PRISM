"""Tests for CTS (Contrarian Short) book."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.signals.books.cts import (
    CTSBook,
    _cts_cycle_top,
    _cts_sustained_funding,
    _cts_oi_exhaustion,
    _cts_recession_momentum,
    _CTS_SYMBOLS,
)
from src.signals.base import validate_forecast


class TestCTSBookOutput:
    def test_compute_returns_dataframe(self, fs):
        book = CTSBook()
        result = book.compute(fs)
        assert isinstance(result, pd.DataFrame)

    def test_columns_are_all_symbols(self, fs):
        book = CTSBook()
        result = book.compute(fs)
        assert set(result.columns) == set(fs._symbols)

    def test_eligible_values_leq_zero(self, fs):
        """CTS is short-only — all non-NaN values must be <= 0."""
        book = CTSBook()
        result = book.compute(fs)
        for sym in ["BTC", "ETH", "SOL", "LINK"]:
            valid = result[sym].dropna()
            assert (valid <= 0).all(), f"{sym} has positive CTS values"

    def test_avax_is_nan(self, fs):
        """AVAX must be all NaN (insufficient funding rate data)."""
        book = CTSBook()
        result = book.compute(fs)
        assert result["AVAX"].isna().all(), "AVAX should be all NaN in CTS"

    def test_values_in_range(self, fs):
        book = CTSBook()
        result = book.compute(fs)
        eligible = ["BTC", "ETH", "SOL", "LINK"]
        valid = result[eligible].stack().dropna()
        assert (valid >= -1).all() and (valid <= 0).all()

    def test_validate_forecast_passes(self, fs):
        book = CTSBook()
        result = book.compute(fs)
        eligible = [c for c in result.columns if c != "AVAX"]
        validate_forecast(result[eligible], book_name="cts")


class TestCTSPerBookGating:
    """Tests for 9-asset per-book gating: ATOM, NEAR, XRP, DOT added to CTS."""

    def test_new_assets_in_cts_symbols(self):
        for sym in ["ATOM", "NEAR", "XRP", "DOT"]:
            assert sym in _CTS_SYMBOLS, f"{sym} should be in _CTS_SYMBOLS"

    def test_avax_not_in_cts_symbols(self):
        assert "AVAX" not in _CTS_SYMBOLS

    def test_new_assets_produce_nonnan_in_9asset(self, fs9):
        """ATOM, NEAR, XRP, DOT must produce non-NaN CTS signals after burn-in."""
        result = CTSBook().compute(fs9)
        for sym in ["ATOM", "NEAR", "XRP", "DOT"]:
            assert sym in result.columns
            active = result[sym].iloc[100:].dropna()
            assert len(active) > 0, f"{sym} should have non-NaN CTS values"

    def test_new_assets_values_leq_zero(self, fs9):
        """CTS is short-only — all new asset non-NaN values must be <= 0."""
        result = CTSBook().compute(fs9)
        for sym in ["ATOM", "NEAR", "XRP", "DOT"]:
            valid = result[sym].dropna()
            assert (valid <= 0).all(), f"{sym} has positive CTS values"

    def test_avax_still_nan_in_9asset(self, fs9):
        result = CTSBook().compute(fs9)
        assert result["AVAX"].isna().all(), "AVAX should remain all NaN in CTS"


class TestCTSComponents:
    def test_cycle_top_in_range(self, fs):
        mvrv_fd = fs.mvrv_fd("BTC")
        signal = _cts_cycle_top(mvrv_fd)
        valid = signal.dropna()
        assert (valid >= -1).all() and (valid <= 1).all()

    def test_cycle_top_empty_when_no_data(self):
        signal = _cts_cycle_top(pd.Series(dtype=float))
        assert signal.empty

    def test_cycle_top_fires_negative_when_mvrv_high(self):
        """Sustained high MVRV should produce a negative (short) signal."""
        idx = pd.date_range("2020-01-01", periods=400, freq="D").strftime("%Y-%m-%d")
        mvrv = pd.Series(4.5, index=idx)   # above historic top range
        signal = _cts_cycle_top(mvrv)
        valid = signal.dropna()
        assert (valid <= 0).all()

    def test_sustained_funding_in_range(self, fs):
        funding_ann = fs.funding_rate("BTC") * 3 * 365
        signal = _cts_sustained_funding(funding_ann)
        valid = signal.dropna()
        assert (valid >= -1).all() and (valid <= 0).all()

    def test_sustained_funding_fires_when_persistently_high(self):
        """Persistently elevated funding (>15% APR for 14 days) → negative signal."""
        idx = pd.date_range("2024-01-01", periods=100, freq="D").strftime("%Y-%m-%d")
        funding = pd.Series(0.30, index=idx)   # 30% APR — well above 15% threshold
        signal = _cts_sustained_funding(funding)
        valid = signal.dropna()
        assert (valid <= 0).all()

    def test_oi_exhaustion_empty_when_no_data(self):
        signal = _cts_oi_exhaustion(pd.Series(dtype=float), pd.Series(dtype=float))
        assert signal.empty

    def test_oi_exhaustion_in_range(self, fs):
        oi = fs.open_interest("BTC")
        close = fs.close("BTC")
        if oi.empty or close.empty:
            pytest.skip("No OI or close data in fixture")
        signal = _cts_oi_exhaustion(oi, close)
        valid = signal.dropna()
        assert (valid >= -1).all() and (valid <= 0).all()

    def test_recession_momentum_empty_when_no_data(self):
        """When recession_prob is empty, CTS-4 should return empty Series."""
        signal = _cts_recession_momentum(pd.Series(dtype=float), pd.Series(dtype=float))
        assert signal.empty

    def test_recession_momentum_in_range(self, fs):
        rec_prob = fs.recession_prob()
        close = fs.close("BTC")
        if rec_prob.empty:
            pytest.skip("No recession probability data in fixture")
        signal = _cts_recession_momentum(rec_prob, close)
        valid = signal.dropna()
        assert (valid >= -1).all() and (valid <= 0).all()
