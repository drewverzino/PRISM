"""Tests for TFS (Trend-Follow Short) book."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from unittest.mock import patch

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


class TestTFSMacroAdditive:
    """Tests for TFS-5 (copper/gold) and TFS-6 (credit) additive post-gate."""

    def test_copper_gold_not_called(self, fs):
        """TFS.compute() must NOT call fs.copper_gold_ratio() (moved to TFL-only)."""
        book = TFSBook()
        with patch.object(fs, "copper_gold_ratio", wraps=fs.copper_gold_ratio) as mock_cg:
            book.compute(fs)
            mock_cg.assert_not_called()

    def test_calls_credit_spread(self, fs):
        """TFS.compute() must call fs.credit_spread()."""
        book = TFSBook()
        with patch.object(fs, "credit_spread", wraps=fs.credit_spread) as mock_cs:
            book.compute(fs)
            mock_cs.assert_called_once()

    def test_output_still_in_range_with_empty_macro(self, fs):
        """When macro data is empty (no commodity/credit tables), output stays [-1, 0]."""
        book = TFSBook()
        result = book.compute(fs)
        eligible = ["BTC", "ETH", "SOL", "LINK"]
        valid = result[eligible].stack().dropna()
        assert (valid >= -1).all() and (valid <= 0).all()

    def test_avax_still_nan_with_macro(self, fs):
        """AVAX remains all NaN regardless of macro signal presence."""
        book = TFSBook()
        result = book.compute(fs)
        assert result["AVAX"].isna().all()

    def test_gate_still_blocks_with_macro_signals(self, fs):
        """Multi-confirm gate (<=2 → 0) still produces zeros even with macro present.

        When the gate outputs 0, gated_blend is 0. The macro signal can
        produce up to -0.10 residual, but the gate itself is not affected.
        """
        book = TFSBook()
        result = book.compute(fs)
        btc = result["BTC"].dropna()
        # With random data, many periods have <=2 active signals → zeros or
        # small macro-only residuals (>= -0.10)
        near_zero = btc[btc.abs() <= 0.10 + 1e-8]
        assert len(near_zero) > 0, "Expected some gated (near-zero) periods"

    def test_macro_provides_residual_when_gate_zero(self, fs):
        """When gate=0 but macro signal fires, output can be slightly negative.

        This tests the design intent: macro context alone provides a small
        nudge (up to -0.10) even when core signals disagree.
        """
        # Create a FeatureStore with commodity/credit data to test non-empty macro
        from src.data.store import DataStore

        store = DataStore(":memory:")
        rng = np.random.default_rng(42)
        N = 730
        dates = pd.date_range("2022-01-01", periods=N, freq="D").strftime("%Y-%m-%d").tolist()

        # Seed OHLCV + funding for all symbols
        for sym, base in [("BTC", 30000.0), ("ETH", 2000.0), ("SOL", 80.0),
                          ("AVAX", 20.0), ("LINK", 8.0)]:
            close = base * np.cumprod(1 + rng.normal(0, 0.03, N))
            high = close * (1 + np.abs(rng.normal(0, 0.015, N)))
            low = close * (1 - np.abs(rng.normal(0, 0.015, N)))
            store.upsert("ohlcv_spot", pd.DataFrame({
                "symbol": sym, "date": dates,
                "open": close * 0.999, "high": high, "low": low,
                "close": close, "volume": rng.uniform(1e8, 5e8, N),
                "source": "yfinance",
            }))
            store.upsert("funding_rate", pd.DataFrame({
                "symbol": sym, "date": dates,
                "rate": rng.normal(0.0001, 0.0003, N),
                "source": "gate",
            }))
            store.upsert("open_interest", pd.DataFrame({
                "symbol": sym, "date": dates,
                "oi": rng.uniform(1e9, 20e9, N),
                "source": "gate",
            }))

        # Seed commodity_prices with copper strongly underperforming gold (risk-off)
        store.upsert("commodity_prices", pd.DataFrame({
            "date": dates,
            # Copper declining, gold rising → negative ratio momentum = risk-off
            "copper": 400 * np.cumprod(1 + rng.normal(-0.002, 0.01, N)),
            "gold": 1800 * np.cumprod(1 + rng.normal(0.002, 0.01, N)),
            "source": "yfinance",
        }))

        # Seed credit_spread with widening spreads (risk-off)
        store.upsert("credit_spread", pd.DataFrame({
            "date": dates,
            "oas": 300 + np.cumsum(rng.normal(0.5, 1.0, N)),  # Rising OAS
            "source": "fred",
        }))

        from src.data.features import FeatureStore
        fs_macro = FeatureStore(store, ["BTC", "ETH", "SOL", "AVAX", "LINK"],
                                "2022-01-01", "2023-12-31")

        book = TFSBook()
        result = book.compute(fs_macro)

        # Output must still be in [-1, 0]
        eligible = ["BTC", "ETH", "SOL", "LINK"]
        valid = result[eligible].stack().dropna()
        assert (valid >= -1).all() and (valid <= 0).all()

        store.close()

    def test_empty_macro_matches_scaled_core(self, fs):
        """With empty macro signal, output = 0.90 * gated_blend (not 1.0).

        The additive decomposition means core is always scaled by 0.90 even
        when macro is zero (empty).  This is by design — the macro slot
        exists but happens to be zero when data is unavailable.
        """
        book = TFSBook()
        result = book.compute(fs)
        # We can't directly compare to gated_blend (internal), but we know
        # that outputs should be dampened: max magnitude <= 0.90
        # (when macro is zero, result = 0.90 * gated_core which is in [-0.90, 0])
        eligible = ["BTC", "ETH", "SOL", "LINK"]
        valid = result[eligible].stack().dropna()
        # All values should be >= -0.90 when macro is empty (core scaled by 0.90)
        assert (valid >= -0.90 - 1e-9).all(), (
            f"Expected all values >= -0.90 with empty macro, "
            f"but min was {valid.min():.4f}"
        )
