"""End-to-end smoke test: scaffold → backfill (mocked) → export → QC.

This test verifies the full data pipeline without hitting any real APIs.
It patches FETCHER_REGISTRY in src.data.backfill with a minimal mock fetcher
that returns deterministic sample data for both symbol tables (ohlcv_spot)
and market-wide tables (fear_greed / vix).
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from src.data.backfill import BackfillOrchestrator
from src.data.integrity import DataIntegrityChecker
from src.data.store import DataStore


# ---------------------------------------------------------------------------
# Mock fetcher
# ---------------------------------------------------------------------------

def _make_ohlcv_rows(symbols: list[str], dates: list[str]) -> pd.DataFrame:
    rows = []
    for sym in symbols:
        for d in dates:
            rows.append({
                "symbol": sym,
                "date": d,
                "open": 40000.0,
                "high": 41000.0,
                "low": 39000.0,
                "close": 40500.0,
                "volume": 2_000_000_000.0,
                "source": "mock_yfinance",
            })
    return pd.DataFrame(rows)


def _make_vix_rows(dates: list[str]) -> pd.DataFrame:
    return pd.DataFrame({
        "date": dates,
        "close": [20.0] * len(dates),
        "source": ["mock_yfinance"] * len(dates),
    })


class MockYFinanceFetcher:
    """Minimal mock that mimics the BaseFetcher interface."""

    source_name = "yfinance"
    tables = ["ohlcv_spot", "vix"]
    requires_api_key = False

    _DATES = ["2024-01-01", "2024-01-02", "2024-01-03"]

    def fetch_all(
        self, symbols: list[str], start: str, end: str
    ) -> dict[str, pd.DataFrame]:
        return {
            "ohlcv_spot": _make_ohlcv_rows(symbols, self._DATES),
            "vix": _make_vix_rows(self._DATES),
        }


MOCK_REGISTRY: dict[str, type] = {
    "yfinance": MockYFinanceFetcher,
}


# ---------------------------------------------------------------------------
# End-to-end test
# ---------------------------------------------------------------------------

class TestEndToEnd:
    def test_backfill_store_export_qc(self, tmp_path: Path):
        """Full pipeline: backfill (mocked) → store → parquet → coverage report."""

        # 1. Create DataStore on disk (not in-memory, to verify file creation)
        db_path = tmp_path / "prism_test.db"
        store = DataStore(str(db_path))

        # 2. Create BackfillOrchestrator
        orchestrator = BackfillOrchestrator(store)

        # 3. Run backfill with mock registry
        symbols = ["BTC", "ETH"]
        with patch("src.data.backfill.FETCHER_REGISTRY", MOCK_REGISTRY):
            result = orchestrator.backfill_source(
                source="yfinance",
                symbols=symbols,
                start="2024-01-01",
                end="2024-01-03",
            )

        # 4. Verify backfill result
        assert result.status == "success", f"Backfill failed: {result.error_msg}"
        assert result.total_rows > 0, "Expected at least some rows written"
        assert "ohlcv_spot" in result.tables_written
        assert result.tables_written["ohlcv_spot"] == 6  # 2 symbols × 3 dates

        # 5. Query store — verify BTC and ETH data
        btc_df = store.query("ohlcv_spot", symbol="BTC")
        eth_df = store.query("ohlcv_spot", symbol="ETH")
        assert len(btc_df) == 3, f"Expected 3 BTC rows, got {len(btc_df)}"
        assert len(eth_df) == 3, f"Expected 3 ETH rows, got {len(eth_df)}"
        assert btc_df.index.tolist() == ["2024-01-01", "2024-01-02", "2024-01-03"]
        assert eth_df.index.tolist() == ["2024-01-01", "2024-01-02", "2024-01-03"]

        # Verify vix data was also stored
        vix_df = store.query("vix")
        assert len(vix_df) == 3

        # 6. Export to parquet — verify files exist
        feature_store_dir = tmp_path / "feature_store"
        paths = store.export_all_parquet(feature_store_dir)

        assert len(paths) > 0, "export_all_parquet returned no paths"
        for key, path in paths.items():
            assert path.exists(), f"Exported file missing: {path} (key={key!r})"

        # Spot-check expected keys
        assert "ohlcv_spot_BTC" in paths
        assert "ohlcv_spot_ETH" in paths
        assert "vix" in paths

        # Verify directory structure
        assert (feature_store_dir / "price").is_dir()
        assert (feature_store_dir / "macro").is_dir()

        # 7. Run coverage_report — verify structure
        checker = DataIntegrityChecker(store)
        report = checker.coverage_report(symbols)

        assert isinstance(report, pd.DataFrame)
        expected_cols = {"table", "symbol", "first_date", "last_date", "total_rows", "gap_count"}
        assert expected_cols.issubset(set(report.columns))

        btc_ohlcv = report[
            (report["table"] == "ohlcv_spot") & (report["symbol"] == "BTC")
        ]
        assert len(btc_ohlcv) == 1
        assert int(btc_ohlcv["total_rows"].iloc[0]) == 3
        assert btc_ohlcv["first_date"].iloc[0] == "2024-01-01"
        assert btc_ohlcv["last_date"].iloc[0] == "2024-01-03"
        assert int(btc_ohlcv["gap_count"].iloc[0]) == 0

        # 8. Check backfill_log — verify entries exist
        log_rows = store._conn.execute(
            "SELECT table_name, symbol, status, rows_upserted FROM backfill_log"
        ).fetchall()
        assert len(log_rows) > 0, "backfill_log should have at least one entry"

        # All log entries should have status = "ok"
        statuses = {row[2] for row in log_rows}
        assert statuses == {"ok"}, f"Unexpected statuses in backfill_log: {statuses}"

        # At least one entry per symbol for ohlcv_spot
        ohlcv_log = [r for r in log_rows if r[0] == "ohlcv_spot"]
        assert len(ohlcv_log) >= 2, "Expected backfill_log entries for both BTC and ETH"

        store.close()

    def test_empty_store_coverage_report(self, tmp_path: Path):
        """Coverage report on an empty store returns a well-formed DataFrame."""
        store = DataStore(str(tmp_path / "empty.db"))
        checker = DataIntegrityChecker(store)
        report = checker.coverage_report(["BTC"])

        assert isinstance(report, pd.DataFrame)
        assert len(report) > 0
        # All rows should have 0 total_rows since the store is empty
        assert (report["total_rows"] == 0).all()
        store.close()

    def test_incremental_backfill_noop_when_current(self, tmp_path: Path):
        """incremental_backfill returns 0 rows when ALL tables are up to date.

        The noop path in BackfillOrchestrator.incremental_backfill triggers when
        the earliest start_str required (across all tables × symbols) is >= today.
        We achieve this by inserting today's data into ALL tables the mock fetcher
        knows about (ohlcv_spot and vix).
        """
        from datetime import date

        # Build a mock fetcher that only uses ohlcv_spot so we can precisely
        # control which table's last_date matters.
        class SingleTableMockFetcher:
            source_name = "yfinance"
            tables = ["ohlcv_spot"]  # only one table — simplifies noop test
            requires_api_key = False

            def fetch_all(self, symbols, start, end):
                return {"ohlcv_spot": _make_ohlcv_rows(symbols, [start])}

        single_table_registry = {"yfinance": SingleTableMockFetcher}

        store = DataStore(str(tmp_path / "prism_inc.db"))
        orchestrator = BackfillOrchestrator(store)

        today = date.today().isoformat()

        # Insert today's data for BTC so last_date() returns today
        store.upsert("ohlcv_spot", pd.DataFrame({
            "symbol": ["BTC"],
            "date": [today],
            "open": [40000.0],
            "high": [41000.0],
            "low": [39000.0],
            "close": [40500.0],
            "volume": [1e9],
            "source": ["mock"],
        }))

        with patch("src.data.backfill.FETCHER_REGISTRY", single_table_registry):
            result = orchestrator.incremental_backfill(
                source="yfinance",
                symbols=["BTC"],
            )

        assert result.status == "success"
        assert result.total_rows == 0  # already up to date

        store.close()
