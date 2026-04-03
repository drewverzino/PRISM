"""Tests for CTS (Contrarian Short) book."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.signals.books.cts import (
    CTSBook,
    _cts_cycle_top,
    _cts_sustained_funding,
    _cts_leverage_crowding,
    _cts_attention_fomo,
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

    def test_btc_eth_values_leq_zero(self, fs):
        """CTS is short-only — all non-NaN values must be <= 0."""
        book = CTSBook()
        result = book.compute(fs)
        for sym in ["BTC", "ETH"]:
            valid = result[sym].dropna()
            assert (valid <= 0).all(), f"{sym} has positive CTS values"

    def test_alts_are_nan(self, fs):
        """SOL, AVAX, LINK must be all NaN (CFM constraint)."""
        book = CTSBook()
        result = book.compute(fs)
        for sym in ["SOL", "AVAX", "LINK"]:
            assert result[sym].isna().all(), f"{sym} should be all NaN in CTS"

    def test_values_in_range(self, fs):
        book = CTSBook()
        result = book.compute(fs)
        valid = result[["BTC", "ETH"]].stack().dropna()
        assert (valid >= -1).all() and (valid <= 0).all()

    def test_validate_forecast_passes(self, fs):
        book = CTSBook()
        result = book.compute(fs)
        validate_forecast(result[["BTC", "ETH"]], book_name="cts")


class TestCTSComponents:
    def test_cycle_top_in_range(self, fs):
        mvrv_fd = fs.mvrv_fd("BTC")
        nupl_fd = fs.nupl_fd("BTC")
        signal = _cts_cycle_top(mvrv_fd, nupl_fd)
        valid = signal.dropna()
        assert (valid >= -1).all() and (valid <= 1).all()

    def test_cycle_top_empty_when_no_data(self):
        signal = _cts_cycle_top(pd.Series(dtype=float), pd.Series(dtype=float))
        assert signal.empty

    def test_cycle_top_fires_negative_when_mvrv_high(self):
        """Sustained high MVRV should produce a negative (short) signal."""
        idx = pd.date_range("2020-01-01", periods=400, freq="D").strftime("%Y-%m-%d")
        mvrv = pd.Series(4.5, index=idx)   # above historic top range
        nupl = pd.Series(0.8, index=idx)   # extreme greed
        signal = _cts_cycle_top(mvrv, nupl)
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

    def test_leverage_crowding_empty_when_no_data(self):
        signal = _cts_leverage_crowding(pd.Series(dtype=float))
        assert signal.empty

    def test_leverage_crowding_in_range(self, fs):
        lsr = fs.long_short_ratio("BTC")
        signal = _cts_leverage_crowding(lsr)
        valid = signal.dropna()
        assert (valid >= -1).all() and (valid <= 0).all()

    def test_attention_fomo_empty_when_no_trends(self, fs):
        """When google_svi is empty, CTS-4 should return empty Series."""
        trend = fs.log_returns("BTC", horizon=1)  # reuse as proxy
        signal = _cts_attention_fomo(pd.Series(dtype=float), trend)
        assert signal.empty

    def test_attention_fomo_in_range(self, fs):
        svi = fs.google_trends()
        if svi.empty:
            pytest.skip("No google_trends data in fixture")
        trend = fs.log_returns("BTC", horizon=1)
        signal = _cts_attention_fomo(svi, trend)
        valid = signal.dropna()
        assert (valid >= -1).all() and (valid <= 0).all()
