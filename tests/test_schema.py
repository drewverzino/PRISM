"""Tests for SQLite schema creation."""

import sqlite3

from src.data.schema import create_all_tables, ALL_TABLES


def test_create_all_tables_creates_expected_tables():
    conn = sqlite3.connect(":memory:")
    create_all_tables(conn)
    cursor = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
    )
    tables = sorted(row[0] for row in cursor.fetchall())
    expected = sorted(ALL_TABLES + ["backfill_log"])
    assert tables == expected


def test_create_all_tables_is_idempotent():
    conn = sqlite3.connect(":memory:")
    create_all_tables(conn)
    create_all_tables(conn)  # should not raise
    cursor = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
    )
    tables = sorted(row[0] for row in cursor.fetchall())
    expected = sorted(ALL_TABLES + ["backfill_log"])
    assert tables == expected


def test_ohlcv_spot_columns():
    conn = sqlite3.connect(":memory:")
    create_all_tables(conn)
    cursor = conn.execute("PRAGMA table_info(ohlcv_spot)")
    columns = [row[1] for row in cursor.fetchall()]
    assert columns == ["symbol", "date", "open", "high", "low", "close", "volume", "source"]


def test_backfill_log_has_autoincrement():
    conn = sqlite3.connect(":memory:")
    create_all_tables(conn)
    conn.execute(
        "INSERT INTO backfill_log (table_name, source, start_date, end_date, rows_upserted, duration_sec) "
        "VALUES ('ohlcv_spot', 'yfinance', '2022-01-01', '2022-01-31', 31, 1.5)"
    )
    conn.execute(
        "INSERT INTO backfill_log (table_name, source, start_date, end_date, rows_upserted, duration_sec) "
        "VALUES ('ohlcv_spot', 'yfinance', '2022-02-01', '2022-02-28', 28, 1.2)"
    )
    rows = conn.execute("SELECT id FROM backfill_log ORDER BY id").fetchall()
    assert rows[0][0] == 1
    assert rows[1][0] == 2


def test_commodity_prices_table_exists():
    conn = sqlite3.connect(":memory:")
    create_all_tables(conn)
    cursor = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='commodity_prices'"
    )
    assert cursor.fetchone() is not None
    conn.close()


def test_credit_spread_table_exists():
    conn = sqlite3.connect(":memory:")
    create_all_tables(conn)
    cursor = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='credit_spread'"
    )
    assert cursor.fetchone() is not None
    conn.close()


def test_commodity_prices_in_all_tables():
    assert "commodity_prices" in ALL_TABLES


def test_credit_spread_in_all_tables():
    assert "credit_spread" in ALL_TABLES
