"""Tests for TFS (Trend-Follow Short) book."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.signals.books.tfs import TFSBook, _tfs_tsmom, _tfs_funding_decline
from src.signals.base import validate_forecast


class TestTFSBookOutput:
    def test_compute_returns_dataframe(self, fs):
        book = TFSBook()
        result = book.compute(fs)
        assert isinstance(result, pd.DataFrame)

    def test_columns_are_all_symbols(self, fs):
        book = TFSBook()
        result = book.compute(fs)
        assert set(result.columns) == set(fs._symbols)

    def test_eligible_values_leq_zero(self, fs):
        """TFS is short-only — all non-NaN values must be <= 0."""
        book = TFSBook()
        result = book.compute(fs)
        for sym in ["BTC", "ETH", "SOL", "LINK"]:
            valid = result[sym].dropna()
            assert (valid <= 0).all(), f"{sym} has positive TFS values"

    def test_avax_is_nan(self, fs):
        """AVAX must be all NaN (insufficient funding rate data)."""
        book = TFSBook()
        result = book.compute(fs)
        assert result["AVAX"].isna().all(), "AVAX should be all NaN in TFS"

    def test_values_in_range(self, fs):
        book = TFSBook()
        result = book.compute(fs)
        eligible = ["BTC", "ETH", "SOL", "LINK"]
        valid = result[eligible].stack().dropna()
        assert (valid >= -1).all() and (valid <= 0).all()

    def test_validate_forecast_passes(self, fs):
        book = TFSBook()
        result = book.compute(fs)
        eligible = [c for c in result.columns if c != "AVAX"]
        validate_forecast(result[eligible], book_name="tfs")


class TestTFSMultiConfirm:
    def test_signal_is_zero_when_no_agreement(self, fs):
        """When no signals agree on short, TFS should output 0 (not negative)."""
        book = TFSBook()
        result = book.compute(fs)
        # Most periods won't have all 3 confirming → many zeros expected
        btc = result["BTC"].dropna()
        # At least some zero values (multi-confirm blocks many periods)
        assert (btc == 0).sum() > 0

    def test_tsmom_is_clipped_upper_zero(self, fs):
        log_ret = fs.log_returns("BTC", horizon=1)
        signal = _tfs_tsmom(log_ret)
        valid = signal.dropna()
        assert (valid <= 0).all()

    def test_funding_decline_in_range(self, fs):
        funding_ann = fs.funding_rate("BTC") * 3 * 365
        signal = _tfs_funding_decline(funding_ann)
        valid = signal.dropna()
        assert (valid >= -1).all() and (valid <= 0).all()

    def test_funding_decline_empty_returns_empty(self):
        signal = _tfs_funding_decline(pd.Series(dtype=float))
        assert signal.empty


