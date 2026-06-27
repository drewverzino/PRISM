"""Tests for the Binance flat-file ingestion client.

Focus: the two verified ingestion footguns (ms/us timestamp switch, no-header
klines) plus checksum verification — the bug-prone core of data ingestion.
"""

from __future__ import annotations

import hashlib
import io
import zipfile

import pandas as pd

from src.data.lake.flatfile_client import (
    detect_ts_unit,
    parse_funding_csv,
    parse_klines_csv,
    parse_metrics_csv,
    unzip_single_csv,
    verify_checksum,
)


# --- ms / us timestamp detection -------------------------------------------

def test_detect_ts_unit_ms():
    assert detect_ts_unit(1_704_067_200_000) == "ms"          # 2024-01-01 in ms


def test_detect_ts_unit_us():
    assert detect_ts_unit(1_735_689_600_000_000) == "us"      # 2025-01-01 in us


# --- no-header klines parse, both timestamp units ---------------------------

_MS_ROW = "1704067200000,42000.0,42100.0,41900.0,42050.0,100.5,1704067499999,4220000.0,1500,60.2,2530000.0,0"
_MS_ROW2 = "1704067500000,42050.0,42200.0,42000.0,42150.0,90.1,1704067799999,3790000.0,1400,55.0,2310000.0,0"


def test_parse_klines_no_header_ms():
    df = parse_klines_csv((_MS_ROW + "\n" + _MS_ROW2 + "\n").encode())
    assert list(df.columns) == [
        "open_time", "open", "high", "low", "close", "volume",
        "quote_volume", "trade_count", "taker_buy_base",
    ]
    assert len(df) == 2
    assert df["open_time"].iloc[0] == pd.Timestamp("2024-01-01 00:00:00")
    assert df["close"].iloc[0] == 42050.0
    assert df["high"].iloc[1] == 42200.0


def test_parse_klines_microsecond_unit_does_not_explode():
    # us epoch for 2025-01-01; a naive ms-parse would yield year ~56000.
    us_row = "1735689600000000,90000.0,90500.0,89900.0,90250.0,12.3,1735689899999999,1100000.0,800,6.0,540000.0,0"
    df = parse_klines_csv((us_row + "\n").encode())
    assert df["open_time"].iloc[0] == pd.Timestamp("2025-01-01 00:00:00")
    assert df["open_time"].iloc[0].year == 2025  # NOT 56000


def test_parse_klines_with_header_row_is_skipped():
    header = ",".join([
        "open_time", "open", "high", "low", "close", "volume", "close_time",
        "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume", "ignore",
    ])
    df = parse_klines_csv((header + "\n" + _MS_ROW + "\n").encode())
    assert len(df) == 1
    assert df["open"].iloc[0] == 42000.0


# --- funding parse (has header) --------------------------------------------

def test_parse_funding_csv():
    csv = "calc_time,funding_interval_hours,last_funding_rate\n1704067200000,8,0.0001\n1704096000000,8,-0.00005\n"
    df = parse_funding_csv(csv.encode())
    assert len(df) == 2
    assert df["calc_time"].iloc[0] == pd.Timestamp("2024-01-01 00:00:00")
    assert df["funding_interval_hours"].iloc[0] == 8
    assert df["last_funding_rate"].iloc[1] == -0.00005


# --- metrics parse (string create_time + epoch both supported) -------------

def test_parse_metrics_csv_string_time():
    csv = (
        "create_time,symbol,sum_open_interest,sum_open_interest_value,"
        "count_toptrader_long_short_ratio,sum_toptrader_long_short_ratio,"
        "count_long_short_ratio,sum_taker_long_short_vol_ratio\n"
        "2024-01-01 00:00:00,BTCUSDT,50000.0,2100000000.0,1.2,1.1,0.98,1.05\n"
    )
    df = parse_metrics_csv(csv.encode())
    assert df["create_time"].iloc[0] == pd.Timestamp("2024-01-01 00:00:00")
    assert df["sum_open_interest_value"].iloc[0] == 2_100_000_000.0
    assert df["count_long_short_ratio"].iloc[0] == 0.98


# --- checksum + unzip -------------------------------------------------------

def test_verify_checksum_roundtrip():
    data = b"hello,world\n1,2\n"
    h = hashlib.sha256(data).hexdigest()
    assert verify_checksum(data, f"{h}  BTCUSDT-5m-2024-01.zip")
    assert not verify_checksum(data, "deadbeef  BTCUSDT-5m-2024-01.zip")


def test_unzip_single_csv():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("BTCUSDT-5m-2024-01.csv", _MS_ROW)
    assert unzip_single_csv(buf.getvalue()) == _MS_ROW.encode()
