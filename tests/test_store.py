"""Tests for DataStore CRUD operations."""

from __future__ import annotations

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
