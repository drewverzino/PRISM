"""Tests for DataIntegrityChecker."""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import pytest

from src.data.integrity import DataIntegrityChecker
from src.data.store import DataStore


# ---------------------------------------------------------------------------
# Helper factories
# ---------------------------------------------------------------------------

def _make_ohlcv(dates: list[str], symbol: str = "BTC", volume: float = 2e9) -> pd.DataFrame:
    n = len(dates)
    return pd.DataFrame({
        "symbol": [symbol] * n,
        "date": dates,
        "open": [42000.0] * n,
        "high": [43000.0] * n,
        "low": [41000.0] * n,
        "close": [42500.0] * n,
        "volume": [volume] * n,
        "source": ["yfinance"] * n,
    })


def _make_fear_greed(dates: list[str]) -> pd.DataFrame:
    n = len(dates)
    return pd.DataFrame({
        "date": dates,
        "value": [50] * n,
        "classification": ["Neutral"] * n,
        "source": ["alternative.me"] * n,
    })


# ---------------------------------------------------------------------------
# TestGapReport
# ---------------------------------------------------------------------------

class TestGapReport:
    def test_detects_gap(self, mem_store: DataStore):
        """Insert data with a 6-day gap (Jan 3 → Jan 9) and assert 1 gap."""
        dates = ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-09", "2024-01-10"]
        mem_store.upsert("ohlcv_spot", _make_ohlcv(dates))
        checker = DataIntegrityChecker(mem_store)
        gaps = checker.gap_report("ohlcv_spot", "BTC")
        assert len(gaps) == 1
        gap_start, gap_end, gap_days = gaps[0]
        assert gap_start == "2024-01-03"
        assert gap_end == "2024-01-09"
        assert gap_days == 6

    def test_no_gap_when_clean(self, mem_store: DataStore):
        """Consecutive daily dates should produce zero gaps."""
        dates = ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
        mem_store.upsert("ohlcv_spot", _make_ohlcv(dates))
        checker = DataIntegrityChecker(mem_store)
        gaps = checker.gap_report("ohlcv_spot", "BTC")
        assert gaps == []

    def test_max_gap_threshold_boundary(self, mem_store: DataStore):
        """A gap of exactly max_gap_days should NOT be flagged."""
        # 2-day gap (Jan 3 → Jan 5 = 2 calendar days) with default threshold of 2
        dates = ["2024-01-01", "2024-01-03", "2024-01-05"]
        mem_store.upsert("ohlcv_spot", _make_ohlcv(dates))
        checker = DataIntegrityChecker(mem_store)
        gaps = checker.gap_report("ohlcv_spot", "BTC", max_gap_days=2)
        assert gaps == []

    def test_empty_table_returns_empty(self, mem_store: DataStore):
        checker = DataIntegrityChecker(mem_store)
        gaps = checker.gap_report("ohlcv_spot", "BTC")
        assert gaps == []

    def test_single_row_returns_empty(self, mem_store: DataStore):
        mem_store.upsert("ohlcv_spot", _make_ohlcv(["2024-01-01"]))
        checker = DataIntegrityChecker(mem_store)
        gaps = checker.gap_report("ohlcv_spot", "BTC")
        assert gaps == []

    def test_multiple_gaps(self, mem_store: DataStore):
        """Two separate gaps should both be detected."""
        dates = [
            "2024-01-01", "2024-01-02",
            "2024-01-08",  # 6-day gap
            "2024-01-09",
            "2024-01-15",  # 6-day gap
            "2024-01-16",
        ]
        mem_store.upsert("ohlcv_spot", _make_ohlcv(dates))
        checker = DataIntegrityChecker(mem_store)
        gaps = checker.gap_report("ohlcv_spot", "BTC")
        assert len(gaps) == 2


# ---------------------------------------------------------------------------
# TestStalenessCheck
# ---------------------------------------------------------------------------

class TestStalenessCheck:
    def test_stale_data(self, mem_store: DataStore):
        """Data from 2024-01 should be stale today (2026-04-03)."""
        dates = ["2024-01-01", "2024-01-02", "2024-01-03"]
        mem_store.upsert("ohlcv_spot", _make_ohlcv(dates))
        checker = DataIntegrityChecker(mem_store)
        assert checker.staleness_check("ohlcv_spot", symbol="BTC") is False

    def test_empty_table_is_stale(self, mem_store: DataStore):
        """An empty table should return False (stale)."""
        checker = DataIntegrityChecker(mem_store)
        assert checker.staleness_check("ohlcv_spot", symbol="BTC") is False

    def test_fresh_data(self, mem_store: DataStore):
        """Data dated today should be fresh."""
        today = date.today().isoformat()
        mem_store.upsert("ohlcv_spot", _make_ohlcv([today]))
        checker = DataIntegrityChecker(mem_store)
        assert checker.staleness_check("ohlcv_spot", symbol="BTC") is True

    def test_data_within_threshold(self, mem_store: DataStore):
        """Data from 2 days ago should pass with max_stale_days=3."""
        two_days_ago = (date.today() - timedelta(days=2)).isoformat()
        mem_store.upsert("ohlcv_spot", _make_ohlcv([two_days_ago]))
        checker = DataIntegrityChecker(mem_store)
        assert checker.staleness_check("ohlcv_spot", symbol="BTC", max_stale_days=3) is True

    def test_market_wide_staleness(self, mem_store: DataStore):
        """Market-wide table staleness check (no symbol)."""
        checker = DataIntegrityChecker(mem_store)
        assert checker.staleness_check("fear_greed") is False


# ---------------------------------------------------------------------------
# TestVolumeSanity
# ---------------------------------------------------------------------------

class TestVolumeSanity:
    def test_flags_low_volume(self, mem_store: DataStore):
        """One row below 1M, one above — assert only the low row is flagged."""
        df = pd.DataFrame({
            "symbol": ["BTC", "BTC"],
            "date": ["2024-01-01", "2024-01-02"],
            "open": [42000.0, 42000.0],
            "high": [43000.0, 43000.0],
            "low": [41000.0, 41000.0],
            "close": [42500.0, 42500.0],
            "volume": [500_000.0, 2_000_000.0],  # first below threshold
            "source": ["yfinance", "yfinance"],
        })
        mem_store.upsert("ohlcv_spot", df)
        checker = DataIntegrityChecker(mem_store)
        flagged = checker.volume_sanity("BTC", min_daily_volume=1_000_000)
        assert flagged == ["2024-01-01"]

    def test_no_flags_when_all_volume_ok(self, mem_store: DataStore):
        """All rows above threshold — empty list returned."""
        dates = ["2024-01-01", "2024-01-02", "2024-01-03"]
        mem_store.upsert("ohlcv_spot", _make_ohlcv(dates, volume=5e9))
        checker = DataIntegrityChecker(mem_store)
        flagged = checker.volume_sanity("BTC")
        assert flagged == []

    def test_empty_table_returns_empty(self, mem_store: DataStore):
        checker = DataIntegrityChecker(mem_store)
        flagged = checker.volume_sanity("BTC")
        assert flagged == []

    def test_all_rows_flagged(self, mem_store: DataStore):
        """All rows below threshold — all dates returned."""
        dates = ["2024-01-01", "2024-01-02"]
        mem_store.upsert("ohlcv_spot", _make_ohlcv(dates, volume=1_000.0))
        checker = DataIntegrityChecker(mem_store)
        flagged = checker.volume_sanity("BTC")
        assert len(flagged) == 2


# ---------------------------------------------------------------------------
# TestCoverageReport
# ---------------------------------------------------------------------------

class TestCoverageReport:
    def test_coverage_report_structure(
        self,
        mem_store: DataStore,
        sample_ohlcv: pd.DataFrame,
        sample_fear_greed: pd.DataFrame,
    ):
        """Insert ohlcv + fear_greed, verify DataFrame columns and row presence."""
        mem_store.upsert("ohlcv_spot", sample_ohlcv)
        mem_store.upsert("fear_greed", sample_fear_greed)
        checker = DataIntegrityChecker(mem_store)
        report = checker.coverage_report(["BTC"])
        # Verify required columns
        expected_cols = {"table", "symbol", "first_date", "last_date", "total_rows", "gap_count"}
        assert expected_cols.issubset(set(report.columns))

    def test_coverage_report_ohlcv_row(
        self,
        mem_store: DataStore,
        sample_ohlcv: pd.DataFrame,
    ):
        """BTC ohlcv_spot row should have correct counts."""
        mem_store.upsert("ohlcv_spot", sample_ohlcv)
        checker = DataIntegrityChecker(mem_store)
        report = checker.coverage_report(["BTC"])
        btc_row = report[(report["table"] == "ohlcv_spot") & (report["symbol"] == "BTC")]
        assert len(btc_row) == 1
        assert int(btc_row["total_rows"].iloc[0]) == 3
        assert btc_row["first_date"].iloc[0] == "2024-01-01"
        assert btc_row["last_date"].iloc[0] == "2024-01-03"

    def test_coverage_report_market_wide_row(
        self,
        mem_store: DataStore,
        sample_fear_greed: pd.DataFrame,
    ):
        """Market-wide table row should use _MARKET sentinel."""
        mem_store.upsert("fear_greed", sample_fear_greed)
        checker = DataIntegrityChecker(mem_store)
        report = checker.coverage_report(["BTC"])
        fg_row = report[report["table"] == "fear_greed"]
        assert len(fg_row) == 1
        assert fg_row["symbol"].iloc[0] == "_MARKET"
        assert int(fg_row["total_rows"].iloc[0]) == 3

    def test_coverage_report_empty_tables_have_none(self, mem_store: DataStore):
        """Empty tables should have None for first_date / last_date and 0 for total_rows."""
        checker = DataIntegrityChecker(mem_store)
        report = checker.coverage_report(["BTC"])
        empty_rows = report[report["total_rows"] == 0]
        assert len(empty_rows) > 0
        assert empty_rows["first_date"].isna().all()
        assert empty_rows["last_date"].isna().all()

    def test_coverage_report_includes_all_tables(self, mem_store: DataStore):
        """Report should have one row per ALL_TABLES entry (symbol tables × symbols)."""
        from src.data.schema import ALL_TABLES
        from src.data.store import _SYMBOL_TABLES
        checker = DataIntegrityChecker(mem_store)
        symbols = ["BTC", "ETH"]
        report = checker.coverage_report(symbols)
        # Symbol tables: 1 row per symbol; market-wide: 1 row per table
        expected_rows = (
            sum(1 for t in ALL_TABLES if t in _SYMBOL_TABLES) * len(symbols)
            + sum(1 for t in ALL_TABLES if t not in _SYMBOL_TABLES)
        )
        assert len(report) == expected_rows
