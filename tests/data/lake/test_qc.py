"""Tests for the data-quality audit module."""

from __future__ import annotations

import pandas as pd

from src.data.lake import qc
from src.data.store import DataStore


def _seed(db_path, symbol, dates, closes, source="binance_global"):
    store = DataStore(db_path)
    df = pd.DataFrame({
        "symbol": symbol, "date": dates,
        "open": closes, "high": [c * 1.01 for c in closes],
        "low": [c * 0.99 for c in closes], "close": closes,
        "volume": [1.0] * len(dates), "source": source,
    })
    store.upsert("ohlcv_spot", df)
    store.close()
    return df


def test_coverage_audit_basic(tmp_path):
    db = tmp_path / "cur.db"
    _seed(db, "BTC", ["2024-01-01", "2024-01-02", "2024-01-05"], [100, 101, 104])
    cov = qc.coverage_audit(db)
    row = cov[(cov["table"] == "ohlcv_spot") & (cov["symbol"] == "BTC")].iloc[0]
    assert row["rows"] == 3
    assert row["first"] == "2024-01-01"
    assert row["last"] == "2024-01-05"
    assert row["gaps_gt2d"] == 1  # 02 -> 05 is a 3-day gap


def test_compare_coverage_delta(tmp_path):
    base = tmp_path / "base.db"
    cur = tmp_path / "cur.db"
    _seed(base, "BTC", ["2024-01-01", "2024-01-02"], [100, 101], source="yfinance")
    _seed(cur, "BTC", ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"], [100, 101, 102, 103])
    cmp = qc.compare_coverage(base, cur)
    row = cmp[(cmp["table"] == "ohlcv_spot") & (cmp["symbol"] == "BTC")].iloc[0]
    assert row["rows_delta"] == 2


def test_integrity_checks_flags_bad_ohlc(tmp_path):
    db = tmp_path / "bad.db"
    store = DataStore(db)
    # high < close violates the invariant
    store.upsert("ohlcv_spot", pd.DataFrame({
        "symbol": ["BTC"], "date": ["2024-01-01"], "open": [100.0],
        "high": [99.0], "low": [98.0], "close": [101.0], "volume": [1.0],
        "source": ["binance_global"],
    }))
    store.close()
    problems = qc.integrity_checks(db)
    assert any("OHLC invariants" in p for p in problems)


def test_integrity_checks_clean_passes(tmp_path):
    db = tmp_path / "ok.db"
    _seed(db, "BTC", ["2024-01-01"], [100.0])
    assert qc.integrity_checks(db) == []


def test_reconcile_spot_vs_baseline(tmp_path):
    base = tmp_path / "base.db"
    cur = tmp_path / "cur.db"
    _seed(base, "BTC", ["2024-01-01", "2024-01-02"], [100.0, 200.0], source="yfinance")
    _seed(cur, "BTC", ["2024-01-01", "2024-01-02"], [101.0, 200.0])  # 1% then 0% diff
    recon = qc.reconcile_spot_vs_baseline(cur, base, ["BTC"])
    row = recon.iloc[0]
    assert row["overlap_days"] == 2
    assert row["max_abs_pct"] == 1.0
