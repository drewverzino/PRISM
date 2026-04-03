"""Tests for BackfillOrchestrator with mocked FETCHER_REGISTRY."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.data.backfill import BackfillOrchestrator, BackfillResult
from src.data.store import DataStore


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_ohlcv(symbols: list[str], n: int = 3) -> pd.DataFrame:
    """Return a minimal ohlcv_spot DataFrame for the given symbols."""
    rows = []
    base_date = pd.Timestamp("2024-01-01")
    for sym in symbols:
        for i in range(n):
            d = (base_date + pd.Timedelta(days=i)).strftime("%Y-%m-%d")
            rows.append({
                "symbol": sym,
                "date": d,
                "open": 40000.0,
                "high": 41000.0,
                "low": 39000.0,
                "close": 40500.0,
                "volume": 1e9,
                "source": "yfinance",
            })
    return pd.DataFrame(rows)


def _make_vix(n: int = 3) -> pd.DataFrame:
    rows = []
    base = pd.Timestamp("2024-01-01")
    for i in range(n):
        rows.append({
            "date": (base + pd.Timedelta(days=i)).strftime("%Y-%m-%d"),
            "close": 15.0 + i,
            "source": "yfinance",
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Fake fetcher for use in tests
# ---------------------------------------------------------------------------

class _FakeYFinanceFetcher:
    source_name = "yfinance"
    tables = ["ohlcv_spot", "vix"]

    def fetch_all(self, symbols, start, end):
        return {
            "ohlcv_spot": _make_ohlcv(symbols),
            "vix": _make_vix(),
        }

    def fetch(self, symbol, start, end):
        return {"ohlcv_spot": _make_ohlcv([symbol])}


_FAKE_REGISTRY = {"yfinance": _FakeYFinanceFetcher}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestBackfillResult:
    def test_defaults(self):
        r = BackfillResult(source="yfinance")
        assert r.status == "success"
        assert r.total_rows == 0
        assert r.tables_written == {}
        assert r.error_msg is None


class TestBackfillSource:
    def test_success_stores_data(self, mem_store: DataStore):
        with patch("src.data.backfill.FETCHER_REGISTRY", _FAKE_REGISTRY):
            orch = BackfillOrchestrator(mem_store)
            result = orch.backfill_source(
                "yfinance", ["BTC", "ETH"], "2024-01-01", "2024-01-03"
            )

        assert result.status == "success"
        assert result.total_rows > 0
        assert "ohlcv_spot" in result.tables_written
        assert "vix" in result.tables_written

    def test_success_row_count_matches_upserted(self, mem_store: DataStore):
        with patch("src.data.backfill.FETCHER_REGISTRY", _FAKE_REGISTRY):
            orch = BackfillOrchestrator(mem_store)
            result = orch.backfill_source(
                "yfinance", ["BTC"], "2024-01-01", "2024-01-03"
            )

        # ohlcv: 1 symbol × 3 rows; vix: 3 rows
        assert result.tables_written["ohlcv_spot"] == 3
        assert result.tables_written["vix"] == 3
        assert result.total_rows == 6

    def test_data_is_actually_stored(self, mem_store: DataStore):
        with patch("src.data.backfill.FETCHER_REGISTRY", _FAKE_REGISTRY):
            orch = BackfillOrchestrator(mem_store)
            orch.backfill_source(
                "yfinance", ["BTC"], "2024-01-01", "2024-01-03"
            )

        df = mem_store.query("ohlcv_spot", symbol="BTC")
        assert len(df) == 3

    def test_unknown_source_raises_value_error(self, mem_store: DataStore):
        with patch("src.data.backfill.FETCHER_REGISTRY", _FAKE_REGISTRY):
            orch = BackfillOrchestrator(mem_store)
            with pytest.raises(ValueError, match="Unknown source"):
                orch.backfill_source(
                    "not_a_source", ["BTC"], "2024-01-01", "2024-01-03"
                )

    def test_logs_to_backfill_log(self, mem_store: DataStore):
        with patch("src.data.backfill.FETCHER_REGISTRY", _FAKE_REGISTRY):
            orch = BackfillOrchestrator(mem_store)
            orch.backfill_source(
                "yfinance", ["BTC", "ETH"], "2024-01-01", "2024-01-03"
            )

        # backfill_log has no 'date' column — query via the underlying connection
        log_df = pd.read_sql_query(
            "SELECT * FROM backfill_log", mem_store._conn
        )
        assert not log_df.empty
        assert "yfinance" in log_df["source"].values

    def test_fetcher_error_returns_error_result(self, mem_store: DataStore):
        class _BrokenFetcher:
            source_name = "yfinance"
            tables = ["ohlcv_spot"]

            def fetch_all(self, symbols, start, end):
                raise RuntimeError("API is down")

        broken_registry = {"yfinance": _BrokenFetcher}
        with patch("src.data.backfill.FETCHER_REGISTRY", broken_registry):
            orch = BackfillOrchestrator(mem_store)
            result = orch.backfill_source(
                "yfinance", ["BTC"], "2024-01-01", "2024-01-03"
            )

        assert result.status == "error"
        assert "API is down" in result.error_msg
        assert result.total_rows == 0

    def test_error_is_logged_to_backfill_log(self, mem_store: DataStore):
        class _BrokenFetcher:
            source_name = "yfinance"
            tables = ["ohlcv_spot"]

            def fetch_all(self, symbols, start, end):
                raise RuntimeError("boom")

        broken_registry = {"yfinance": _BrokenFetcher}
        with patch("src.data.backfill.FETCHER_REGISTRY", broken_registry):
            orch = BackfillOrchestrator(mem_store)
            orch.backfill_source("yfinance", ["BTC"], "2024-01-01", "2024-01-03")

        # backfill_log has no 'date' column — query via the underlying connection
        log_df = pd.read_sql_query(
            "SELECT * FROM backfill_log", mem_store._conn
        )
        assert not log_df.empty
        assert "error" in log_df["status"].values


class TestBackfillAll:
    def test_backfill_all_runs_all_sources(self, mem_store: DataStore):
        registry = {
            "source_a": _FakeYFinanceFetcher,
            "source_b": _FakeYFinanceFetcher,
        }
        with patch("src.data.backfill.FETCHER_REGISTRY", registry):
            orch = BackfillOrchestrator(mem_store)
            results = orch.backfill_all(["BTC"], "2024-01-01", "2024-01-03")

        assert set(results.keys()) == {"source_a", "source_b"}
        for res in results.values():
            assert res.status == "success"

    def test_backfill_all_returns_dict_of_results(self, mem_store: DataStore):
        with patch("src.data.backfill.FETCHER_REGISTRY", _FAKE_REGISTRY):
            orch = BackfillOrchestrator(mem_store)
            results = orch.backfill_all(["BTC"], "2024-01-01", "2024-01-03")

        assert isinstance(results, dict)
        assert all(isinstance(v, BackfillResult) for v in results.values())


class TestIncrementalBackfill:
    def test_incremental_starts_from_default_when_empty(self, mem_store: DataStore):
        """When no data exists, incremental should backfill from 2022-01-01."""
        class _CapturingFetcher:
            source_name = "yfinance"
            tables = ["ohlcv_spot", "vix"]
            captured_start = None

            def fetch_all(self, symbols, start, end):
                _CapturingFetcher.captured_start = start
                return {
                    "ohlcv_spot": _make_ohlcv(symbols),
                    "vix": _make_vix(),
                }

        registry = {"yfinance": _CapturingFetcher}
        with patch("src.data.backfill.FETCHER_REGISTRY", registry):
            orch = BackfillOrchestrator(mem_store)
            orch.incremental_backfill("yfinance", ["BTC"])

        assert _CapturingFetcher.captured_start == "2022-01-01"

    def test_incremental_starts_from_day_after_last(self, mem_store: DataStore):
        """When data exists up to 2024-01-03, next fetch starts at 2024-01-04."""
        # Pre-populate with 3 rows
        ohlcv = _make_ohlcv(["BTC"], n=3)  # dates: 2024-01-01 to 2024-01-03
        mem_store.upsert("ohlcv_spot", ohlcv)
        vix = _make_vix(n=3)
        mem_store.upsert("vix", vix)

        class _CapturingFetcher:
            source_name = "yfinance"
            tables = ["ohlcv_spot", "vix"]
            captured_start = None

            def fetch_all(self, symbols, start, end):
                _CapturingFetcher.captured_start = start
                return {"ohlcv_spot": pd.DataFrame(), "vix": pd.DataFrame()}

        registry = {"yfinance": _CapturingFetcher}
        with patch("src.data.backfill.FETCHER_REGISTRY", registry):
            orch = BackfillOrchestrator(mem_store)
            orch.incremental_backfill("yfinance", ["BTC"])

        assert _CapturingFetcher.captured_start == "2024-01-04"

    def test_incremental_unknown_source_raises(self, mem_store: DataStore):
        with patch("src.data.backfill.FETCHER_REGISTRY", _FAKE_REGISTRY):
            orch = BackfillOrchestrator(mem_store)
            with pytest.raises(ValueError, match="Unknown source"):
                orch.incremental_backfill("not_real", ["BTC"])
