"""Tests for the Coinalyze liquidation fetcher (parse logic, no network)."""

from __future__ import annotations

import pandas as pd

from src.data.fetchers.coinalyze import parse_liquidation_history


def test_parse_liquidation_history_basic():
    payload = [{
        "symbol": "BTCUSDT_PERP.A",
        "history": [
            {"t": 1704067200, "l": 1000000.0, "s": 500000.0},   # 2024-01-01
            {"t": 1704153600, "l": 0.0, "s": 2000000.0},        # 2024-01-02
        ],
    }]
    df = parse_liquidation_history(payload, "BTC")
    assert list(df.columns) == ["symbol", "date", "liq_long", "liq_short", "liq_total", "source"]
    assert df["date"].tolist() == ["2024-01-01", "2024-01-02"]
    assert df["symbol"].unique().tolist() == ["BTC"]
    assert df["source"].unique().tolist() == ["coinalyze"]
    assert df["liq_long"].iloc[0] == 1000000.0
    assert df["liq_total"].iloc[0] == 1500000.0   # 1.0M long + 0.5M short
    assert df["liq_total"].iloc[1] == 2000000.0


def test_parse_liquidation_history_empty():
    assert parse_liquidation_history([], "BTC").empty
    assert parse_liquidation_history([{"symbol": "X", "history": []}], "BTC").empty
