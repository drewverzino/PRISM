"""Tests for PaperTradeStore (SQLite-backed, uses tmp_path)."""
from __future__ import annotations

import pytest
from src.paper_trading.store import PaperTradeStore


@pytest.fixture
def store(tmp_path) -> PaperTradeStore:
    return PaperTradeStore(tmp_path / "pt_test.db")


def _entry(date: str = "2026-01-09", **kwargs) -> dict:
    base = {
        "rebalance_date": date,
        "regime_state": "Choppy",
        "exposure_scalar": 0.80,
        "tfl_w": 0.15, "tfs_w": 0.08, "ctl_w": 0.45, "cts_w": 0.32,
        "btc_w": 0.12, "eth_w": 0.08, "sol_w": 0.04, "avax_w": 0.0, "link_w": 0.02,
        "btc_forecast": 0.25, "eth_forecast": 0.18, "sol_forecast": 0.12,
        "avax_forecast": 0.0, "link_forecast": 0.06,
        "gross_exposure": 0.26, "net_exposure": 0.26, "dd_scale": 1.0,
        "btc_trade": 0.12, "eth_trade": 0.08, "sol_trade": 0.04,
        "avax_trade": 0.0, "link_trade": 0.02,
        "realized_return": None,
        "nav": 20000.0, "hwm": 20000.0, "drawdown": 0.0,
        "cumulative_return": 0.0, "rolling_13w_sharpe": None,
        "regime_attribution": {"Choppy": 1.0},
    }
    base.update(kwargs)
    return base


def test_has_entry_false_when_empty(store):
    assert store.has_entry("2026-01-09") is False


def test_insert_and_has_entry(store):
    store.insert_entry(_entry("2026-01-09"))
    assert store.has_entry("2026-01-09") is True


def test_get_last_entry_none_when_empty(store):
    assert store.get_last_entry() is None


def test_get_last_entry_returns_most_recent(store):
    store.insert_entry(_entry("2026-01-02"))
    store.insert_entry(_entry("2026-01-09"))
    last = store.get_last_entry()
    assert last is not None
    assert last["rebalance_date"] == "2026-01-09"


def test_update_realized(store):
    store.insert_entry(_entry("2026-01-09"))
    store.update_realized(
        "2026-01-09",
        realized_return=0.02,
        nav=20400.0,
        hwm=20400.0,
        drawdown=0.0,
        cumulative_return=0.02,
        rolling_13w_sharpe=None,
    )
    df = store.get_all()
    row = df[df["rebalance_date"] == "2026-01-09"].iloc[0]
    assert row["realized_return"] == pytest.approx(0.02)
    assert row["nav"] == pytest.approx(20400.0)


def test_get_all_returns_chronological(store):
    for d in ["2026-01-16", "2026-01-02", "2026-01-09"]:
        store.insert_entry(_entry(d))
    df = store.get_all()
    assert list(df["rebalance_date"]) == ["2026-01-02", "2026-01-09", "2026-01-16"]


def test_idempotent_insert_replaces(store):
    store.insert_entry(_entry("2026-01-09", nav=20000.0))
    store.insert_entry(_entry("2026-01-09", nav=21000.0))
    df = store.get_all()
    assert len(df) == 1
    assert df.iloc[0]["nav"] == pytest.approx(21000.0)


def test_regime_attribution_dict_round_trips(store):
    store.insert_entry(_entry("2026-01-09", regime_attribution={"Choppy": 1.0}))
    last = store.get_last_entry()
    assert last is not None
    # stored as JSON string
    import json
    parsed = json.loads(last["regime_attribution"])
    assert parsed == {"Choppy": 1.0}
