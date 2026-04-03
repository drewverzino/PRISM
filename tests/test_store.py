"""Tests for DataStore CRUD operations."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.data.store import DataStore


class TestUpsert:
    def test_upsert_inserts_rows(self, mem_store: DataStore, sample_ohlcv: pd.DataFrame):
        count = mem_store.upsert("ohlcv_spot", sample_ohlcv)
        assert count == 3

    def test_upsert_is_idempotent(self, mem_store: DataStore, sample_ohlcv: pd.DataFrame):
        mem_store.upsert("ohlcv_spot", sample_ohlcv)
        count = mem_store.upsert("ohlcv_spot", sample_ohlcv)
        assert count == 3
        result = mem_store.query("ohlcv_spot", symbol="BTC")
        assert len(result) == 3

    def test_upsert_updates_existing_rows(self, mem_store: DataStore, sample_ohlcv: pd.DataFrame):
        mem_store.upsert("ohlcv_spot", sample_ohlcv)
        updated = sample_ohlcv.copy()
        updated.loc[0, "close"] = 99999.0
        mem_store.upsert("ohlcv_spot", updated)
        result = mem_store.query("ohlcv_spot", symbol="BTC")
        assert result.loc["2024-01-01", "close"] == 99999.0

    def test_upsert_market_wide_table(self, mem_store: DataStore, sample_fear_greed: pd.DataFrame):
        count = mem_store.upsert("fear_greed", sample_fear_greed)
        assert count == 3


class TestQuery:
    def test_query_all(self, mem_store: DataStore, sample_ohlcv: pd.DataFrame):
        mem_store.upsert("ohlcv_spot", sample_ohlcv)
        result = mem_store.query("ohlcv_spot")
        assert len(result) == 3

    def test_query_by_symbol(self, mem_store: DataStore, sample_ohlcv: pd.DataFrame):
        eth_row = pd.DataFrame({
            "symbol": ["ETH"], "date": ["2024-01-01"],
            "open": [2200.0], "high": [2300.0], "low": [2100.0],
            "close": [2250.0], "volume": [5e8], "source": ["yfinance"],
        })
        mem_store.upsert("ohlcv_spot", sample_ohlcv)
        mem_store.upsert("ohlcv_spot", eth_row)
        result = mem_store.query("ohlcv_spot", symbol="BTC")
        assert len(result) == 3

    def test_query_by_date_range(self, mem_store: DataStore, sample_ohlcv: pd.DataFrame):
        mem_store.upsert("ohlcv_spot", sample_ohlcv)
        result = mem_store.query("ohlcv_spot", start="2024-01-02", end="2024-01-03")
        assert len(result) == 2

    def test_query_empty_table_returns_empty_df(self, mem_store: DataStore):
        result = mem_store.query("ohlcv_spot")
        assert len(result) == 0
        assert isinstance(result, pd.DataFrame)


class TestLastDate:
    def test_last_date_returns_most_recent(self, mem_store: DataStore, sample_ohlcv: pd.DataFrame):
        mem_store.upsert("ohlcv_spot", sample_ohlcv)
        assert mem_store.last_date("ohlcv_spot", symbol="BTC") == "2024-01-03"

    def test_last_date_returns_none_when_empty(self, mem_store: DataStore):
        assert mem_store.last_date("ohlcv_spot", symbol="BTC") is None

    def test_last_date_market_wide_table(self, mem_store: DataStore, sample_fear_greed: pd.DataFrame):
        mem_store.upsert("fear_greed", sample_fear_greed)
        assert mem_store.last_date("fear_greed") == "2024-01-03"


class TestLogBackfill:
    def test_log_backfill_writes_row(self, mem_store: DataStore):
        mem_store.log_backfill(
            table_name="ohlcv_spot", symbol="BTC", source="yfinance",
            start_date="2024-01-01", end_date="2024-01-31",
            rows_upserted=31, duration_sec=2.5,
        )
        rows = mem_store._conn.execute("SELECT * FROM backfill_log").fetchall()
        assert len(rows) == 1

    def test_log_backfill_error(self, mem_store: DataStore):
        mem_store.log_backfill(
            table_name="funding_rate", symbol="BTC", source="gate",
            start_date="2024-01-01", end_date="2024-01-31",
            rows_upserted=0, duration_sec=0.5,
            status="error", error_msg="Connection timeout",
        )
        row = mem_store._conn.execute("SELECT status, error_msg FROM backfill_log").fetchone()
        assert row[0] == "error"
        assert row[1] == "Connection timeout"


class TestParquetExport:
    def test_export_parquet_creates_file(
        self,
        mem_store: DataStore,
        sample_ohlcv: pd.DataFrame,
        tmp_path: Path,
    ):
        mem_store.upsert("ohlcv_spot", sample_ohlcv)
        path = mem_store.export_parquet("ohlcv_spot", tmp_path, symbol="BTC")
        assert path.exists()
        df = pd.read_parquet(path)
        assert len(df) == 3

    def test_export_parquet_market_wide(
        self,
        mem_store: DataStore,
        sample_fear_greed: pd.DataFrame,
        tmp_path: Path,
    ):
        mem_store.upsert("fear_greed", sample_fear_greed)
        path = mem_store.export_parquet("fear_greed", tmp_path)
        assert path.exists()
        assert "fear_greed.parquet" in str(path)

    def test_export_parquet_symbol_filename(
        self,
        mem_store: DataStore,
        sample_ohlcv: pd.DataFrame,
        tmp_path: Path,
    ):
        """Exported file should be named ohlcv_spot_BTC.parquet."""
        mem_store.upsert("ohlcv_spot", sample_ohlcv)
        path = mem_store.export_parquet("ohlcv_spot", tmp_path, symbol="BTC")
        assert path.name == "ohlcv_spot_BTC.parquet"

    def test_export_all_parquet(
        self,
        mem_store: DataStore,
        sample_ohlcv: pd.DataFrame,
        sample_fear_greed: pd.DataFrame,
        tmp_path: Path,
    ):
        mem_store.upsert("ohlcv_spot", sample_ohlcv)
        mem_store.upsert("fear_greed", sample_fear_greed)
        paths = mem_store.export_all_parquet(tmp_path)
        assert len(paths) > 0
        for path in paths.values():
            assert path.exists()

    def test_export_all_parquet_keys(
        self,
        mem_store: DataStore,
        sample_ohlcv: pd.DataFrame,
        sample_fear_greed: pd.DataFrame,
        tmp_path: Path,
    ):
        """Keys should follow 'table_symbol' and 'table' conventions."""
        mem_store.upsert("ohlcv_spot", sample_ohlcv)
        mem_store.upsert("fear_greed", sample_fear_greed)
        paths = mem_store.export_all_parquet(tmp_path)
        assert "ohlcv_spot_BTC" in paths
        assert "fear_greed" in paths

    def test_export_all_parquet_subdir_structure(
        self,
        mem_store: DataStore,
        sample_ohlcv: pd.DataFrame,
        tmp_path: Path,
    ):
        """Files should be written into the correct sub-directory."""
        mem_store.upsert("ohlcv_spot", sample_ohlcv)
        paths = mem_store.export_all_parquet(tmp_path)
        btc_path = paths["ohlcv_spot_BTC"]
        assert btc_path.parent.name == "price"

    def test_export_all_parquet_skips_empty_tables(
        self,
        mem_store: DataStore,
        sample_ohlcv: pd.DataFrame,
        tmp_path: Path,
    ):
        """Empty tables should not appear in the returned dict."""
        mem_store.upsert("ohlcv_spot", sample_ohlcv)
        paths = mem_store.export_all_parquet(tmp_path)
        # fear_greed was not upserted — should not be a key
        assert "fear_greed" not in paths

    def test_export_all_parquet_data_roundtrip(
        self,
        mem_store: DataStore,
        sample_ohlcv: pd.DataFrame,
        tmp_path: Path,
    ):
        """Data read back from parquet should match what was upserted."""
        mem_store.upsert("ohlcv_spot", sample_ohlcv)
        paths = mem_store.export_all_parquet(tmp_path)
        df = pd.read_parquet(paths["ohlcv_spot_BTC"])
        assert len(df) == 3
        assert set(df.columns) == {"symbol", "open", "high", "low", "close", "volume", "source"}
