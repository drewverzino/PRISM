"""Tests for credit spread stress scaler in CTL and CTS books.

Verifies that:
- Both books call fs.credit_spread()
- Output ranges are preserved (CTL [0, 1], CTS [-1, 0])
- When credit signal is empty, output is unchanged
- When credit signal is stressed (< -0.75), output is amplified
"""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from src.signals.books.ctl import CTLBook
from src.signals.books.cts import CTSBook


class TestCTLCreditScaler:
    """Credit spread stress scaler tests for CTL book."""

    def test_credit_spread_called(self, fs):
        """CTL.compute() must call fs.credit_spread()."""
        book = CTLBook()
        with patch.object(fs, "credit_spread", wraps=fs.credit_spread) as spy:
            book.compute(fs)
            spy.assert_called_once()

    def test_output_range_preserved(self, fs):
        """CTL output must stay in [0, 1] even with credit scaler active."""
        book = CTLBook()
        result = book.compute(fs)
        valid = result.stack().dropna()
        assert (valid >= 0).all(), "CTL has negative values"
        assert (valid <= 1).all(), "CTL has values > 1"

    def test_empty_credit_signal_no_change(self, fs):
        """When credit_spread() returns empty Series, output is unchanged."""
        book = CTLBook()
        # Run with real (empty) credit signal — conftest has no credit_spread data
        result_no_credit = book.compute(fs)

        # Now mock credit_spread to return explicit empty Series
        with patch.object(
            fs, "credit_spread", return_value=pd.Series(dtype=float)
        ):
            result_empty = book.compute(fs)

        # Both should be identical (both have no credit data)
        pd.testing.assert_frame_equal(result_no_credit, result_empty)

    def test_stress_amplifies_signal(self, fs):
        """When credit signal < -0.75, CTL output should be amplified (up to clip)."""
        book = CTLBook()

        # Baseline: no credit data (empty → fillna(0) → scale=1.0)
        result_baseline = book.compute(fs)

        # Stressed credit: all values at -0.9 (below -0.75 threshold)
        dates = pd.date_range("2022-01-01", periods=730, freq="D")
        stressed_credit = pd.Series(-0.9, index=dates)
        with patch.object(fs, "credit_spread", return_value=stressed_credit):
            result_stressed = book.compute(fs)

        # Where baseline is nonzero, stressed should be >= baseline (amplified)
        for sym in result_baseline.columns:
            base = result_baseline[sym].dropna()
            stress = result_stressed[sym].reindex(base.index).fillna(0)
            nonzero_mask = base > 0
            if nonzero_mask.any():
                # Stressed values should be >= baseline (1.2x amplification, clipped to 1)
                assert (
                    stress[nonzero_mask] >= base[nonzero_mask] - 1e-9
                ).all(), f"CTL {sym}: stressed should be >= baseline"


class TestCTSCreditScaler:
    """Credit spread stress scaler tests for CTS book."""

    def test_credit_spread_called(self, fs):
        """CTS.compute() must call fs.credit_spread()."""
        book = CTSBook()
        with patch.object(fs, "credit_spread", wraps=fs.credit_spread) as spy:
            book.compute(fs)
            spy.assert_called_once()

    def test_output_range_preserved(self, fs):
        """CTS output must stay in [-1, 0] for eligible assets."""
        book = CTSBook()
        result = book.compute(fs)
        for sym in ["BTC", "ETH", "SOL", "LINK"]:
            valid = result[sym].dropna()
            assert (valid >= -1).all(), f"CTS {sym} has values < -1"
            assert (valid <= 0).all(), f"CTS {sym} has positive values"

    def test_empty_credit_signal_no_change(self, fs):
        """When credit_spread() returns empty Series, output is unchanged."""
        book = CTSBook()
        # Run with real (empty) credit signal — conftest has no credit_spread data
        result_no_credit = book.compute(fs)

        # Now mock credit_spread to return explicit empty Series
        with patch.object(
            fs, "credit_spread", return_value=pd.Series(dtype=float)
        ):
            result_empty = book.compute(fs)

        # Both should be identical
        pd.testing.assert_frame_equal(result_no_credit, result_empty)

    def test_stress_amplifies_signal(self, fs):
        """When credit signal < -0.75, CTS output magnitude should increase."""
        book = CTSBook()

        # Baseline: no credit data
        result_baseline = book.compute(fs)

        # Stressed credit: all values at -0.9
        dates = pd.date_range("2022-01-01", periods=730, freq="D")
        stressed_credit = pd.Series(-0.9, index=dates)
        with patch.object(fs, "credit_spread", return_value=stressed_credit):
            result_stressed = book.compute(fs)

        # For eligible symbols, where baseline is nonzero (negative),
        # stressed should be more negative (larger magnitude), clipped to [-1, 0]
        for sym in ["BTC", "ETH", "SOL", "LINK"]:
            base = result_baseline[sym].dropna()
            stress = result_stressed[sym].reindex(base.index).fillna(0)
            nonzero_mask = base < 0
            if nonzero_mask.any():
                # Stressed values should be <= baseline (more negative = amplified)
                assert (
                    stress[nonzero_mask] <= base[nonzero_mask] + 1e-9
                ).all(), f"CTS {sym}: stressed should be <= baseline (more negative)"

    def test_avax_still_nan(self, fs):
        """AVAX must remain all NaN regardless of credit signal."""
        book = CTSBook()
        dates = pd.date_range("2022-01-01", periods=730, freq="D")
        stressed_credit = pd.Series(-0.9, index=dates)
        with patch.object(fs, "credit_spread", return_value=stressed_credit):
            result = book.compute(fs)
        assert result["AVAX"].isna().all(), "AVAX should be all NaN in CTS"


class TestCreditScalerNeutral:
    """When credit signal is NOT stressed (> -0.75), scale should be 1.0."""

    def test_neutral_credit_no_amplification_ctl(self, fs):
        """Credit at -0.5 (above threshold) should not amplify CTL."""
        book = CTLBook()
        result_baseline = book.compute(fs)

        dates = pd.date_range("2022-01-01", periods=730, freq="D")
        neutral_credit = pd.Series(-0.5, index=dates)
        with patch.object(fs, "credit_spread", return_value=neutral_credit):
            result_neutral = book.compute(fs)

        pd.testing.assert_frame_equal(result_baseline, result_neutral)

    def test_neutral_credit_no_amplification_cts(self, fs):
        """Credit at -0.5 (above threshold) should not amplify CTS."""
        book = CTSBook()
        result_baseline = book.compute(fs)

        dates = pd.date_range("2022-01-01", periods=730, freq="D")
        neutral_credit = pd.Series(-0.5, index=dates)
        with patch.object(fs, "credit_spread", return_value=neutral_credit):
            result_neutral = book.compute(fs)

        pd.testing.assert_frame_equal(result_baseline, result_neutral)
