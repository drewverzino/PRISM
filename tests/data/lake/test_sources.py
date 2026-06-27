"""Tests for lake URL builders and period enumeration."""

from __future__ import annotations

from datetime import date

from src.data.lake import sources as src


def test_months_between():
    assert src.months_between("2023-11", "2024-02") == ["2023-11", "2023-12", "2024-01", "2024-02"]
    assert src.months_between("2024-05", "2024-05") == ["2024-05"]


def test_days_between():
    days = src.days_between("2024-01-30", date(2024, 2, 2))
    assert days == ["2024-01-30", "2024-01-31", "2024-02-01", "2024-02-02"]


def test_url_builders():
    assert src.spot_klines_url("BTC", "2024-01") == (
        "https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/5m/BTCUSDT-5m-2024-01.zip"
    )
    assert src.funding_url("ETH", "2024-01") == (
        "https://data.binance.vision/data/futures/um/monthly/fundingRate/ETHUSDT/ETHUSDT-fundingRate-2024-01.zip"
    )
    assert src.metrics_url("SOL", "2024-01-15") == (
        "https://data.binance.vision/data/futures/um/daily/metrics/SOLUSDT/SOLUSDT-metrics-2024-01-15.zip"
    )


def test_latest_month_from_listing():
    xml = (
        "<Key>data/spot/monthly/klines/BTCUSDT/5m/BTCUSDT-5m-2024-01.zip</Key>"
        "<Key>data/spot/monthly/klines/BTCUSDT/5m/BTCUSDT-5m-2024-03.zip</Key>"
        "<Key>data/spot/monthly/klines/BTCUSDT/5m/BTCUSDT-5m-2024-02.zip.CHECKSUM</Key>"
    )
    assert src.latest_month_from_listing(xml) == "2024-03"


def test_metrics_earliest_floors():
    assert src.metrics_earliest("BTC") == "2020-09-01"
    assert src.metrics_earliest("INJ") == "2022-08-17"
    assert src.metrics_earliest("SOL") == "2021-12-01"
