"""Tests for the FastAPI dashboard API.

Uses FastAPI TestClient with seeded paper_trade.db and monitor.db.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from src.monitoring.store import MonitorStore
from src.paper_trading.monitor import MonitorFlag, MonitorReport
from src.paper_trading.store import PaperTradeStore


@pytest.fixture
def seeded_stores(tmp_path):
    """Create and seed test databases, returning their paths."""
    paper_db = tmp_path / "paper_trade.db"
    monitor_db = tmp_path / "monitor.db"
    prism_db = tmp_path / "prism.db"

    # Seed paper trade store with v4 fields
    ps = PaperTradeStore(paper_db)
    ps.insert_entry({
        "rebalance_date": "2026-04-04",
        "regime_state": "Trending", "dominant_regime": "Trending",
        "exposure_scalar": 1.0,
        "p_trending": 0.75, "p_choppy": 0.20, "p_stress": 0.05,
        "tf_phi": 1.05, "ct_phi": 0.73, "fc_phi": 0.93,
        "bocpd_pi_t": 0.03,
        "per_asset_ic_json": '{"tf": {"BTC": 0.085, "ETH": 0.072}, "ct": {"BTC": 0.097, "ETH": 0.065}, "fc": {"BTC": 0.060, "ETH": 0.055}}',
        "btc_w": 0.25, "eth_w": 0.18, "sol_w": 0.12, "avax_w": 0.08, "link_w": 0.05,
        "btc_forecast": 0.4, "eth_forecast": 0.3, "sol_forecast": 0.6,
        "avax_forecast": 0.1, "link_forecast": 0.2,
        "gross_exposure": 0.68, "net_exposure": 0.55, "dd_scale": 0.95,
        "btc_trade": 0.03, "eth_trade": -0.02, "sol_trade": 0.0,
        "avax_trade": 0.01, "link_trade": 0.0,
        "realized_return": 0.015,
        "nav": 20300, "hwm": 20300, "drawdown": 0.0,
        "cumulative_return": 0.015, "rolling_13w_sharpe": None,
    })
    ps.insert_entry({
        "rebalance_date": "2026-04-11",
        "regime_state": "Trending", "dominant_regime": "Trending",
        "exposure_scalar": 1.0,
        "p_trending": 0.70, "p_choppy": 0.25, "p_stress": 0.05,
        "tf_phi": 1.01, "ct_phi": 0.76, "fc_phi": 0.92,
        "bocpd_pi_t": 0.05,
        "per_asset_ic_json": '{"tf": {"BTC": 0.090, "ETH": 0.075}, "ct": {"BTC": 0.095, "ETH": 0.060}, "fc": {"BTC": 0.062, "ETH": 0.058}}',
        "btc_w": 0.22, "eth_w": 0.20, "sol_w": 0.10, "avax_w": 0.07, "link_w": 0.06,
        "btc_forecast": 0.35, "eth_forecast": 0.4, "sol_forecast": 0.5,
        "avax_forecast": 0.15, "link_forecast": 0.25,
        "gross_exposure": 0.65, "net_exposure": 0.50, "dd_scale": 0.90,
        "btc_trade": -0.03, "eth_trade": 0.02, "sol_trade": -0.02,
        "avax_trade": -0.01, "link_trade": 0.01,
        "realized_return": None,
        "nav": 20300, "hwm": 20300, "drawdown": 0.0,
        "cumulative_return": 0.015, "rolling_13w_sharpe": None,
    })
    ps.close()

    # Seed monitor store
    ms = MonitorStore(monitor_db)
    report = MonitorReport(
        generated_at="2026-04-12T14:00:00+00:00",
        overall_status="GREEN",
        flags=[
            MonitorFlag(name="drawdown", status="GREEN", value="-5.0%", message="OK"),
            MonitorFlag(name="data_ohlcv_spot_BTC", status="GREEN", value="2026-04-12", message="fresh"),
        ],
        rolling_13w_sharpe=0.62,
        current_drawdown=-0.05,
        current_nav=21000,
        regime_state="Trending",
        weeks_logged=15,
        data_freshness={"ohlcv_spot": {"BTC": "2026-04-12", "ETH": "2026-04-11"}},
        kill_switch_active=False,
    )
    ms.insert_snapshot(report)
    ms.log_alert("regime_change", "regime_change_2026-04-11_12", {"from": "Choppy", "to": "Trending"})
    ms.close()

    return {"paper": paper_db, "monitor": monitor_db, "prism": prism_db}


@pytest.fixture
def client(seeded_stores):
    """Create a TestClient with patched DB paths."""
    with patch("src.dashboard.api.deps._PAPER_DB", seeded_stores["paper"]), \
         patch("src.dashboard.api.deps._MONITOR_DB", seeded_stores["monitor"]), \
         patch("src.dashboard.api.deps._PRISM_DB", seeded_stores["prism"]):

        from src.dashboard.api.main import app
        yield TestClient(app)


class TestPortfolioEndpoints:
    def test_summary(self, client):
        resp = client.get("/api/portfolio/summary")
        assert resp.status_code == 200
        data = resp.json()
        assert data["rebalance_date"] == "2026-04-11"
        assert data["regime_state"] == "Trending"
        assert len(data["positions"]) == 5
        # Positions are sorted alphabetically when read from JSON columns
        symbols = [p["symbol"] for p in data["positions"]]
        assert "BTC" in symbols

    def test_history(self, client):
        resp = client.get("/api/portfolio/history")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data) == 2
        assert data[0]["date"] == "2026-04-04"

    def test_positions(self, client):
        resp = client.get("/api/portfolio/positions")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data) == 5
        btc = next(p for p in data if p["symbol"] == "BTC")
        assert btc["direction"] == "LONG"
        assert btc["weight"] == 0.22


class TestRegimeEndpoints:
    def test_current(self, client):
        resp = client.get("/api/regime/current")
        assert resp.status_code == 200
        data = resp.json()
        assert data["dominant_regime"] == "Trending"
        assert data["p_trending"] == 0.70
        assert data["tf_phi"] == 1.01
        assert data["bocpd_pi_t"] == 0.05

    def test_history(self, client):
        resp = client.get("/api/regime/history")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data) == 2
        assert data[0]["p_trending"] == 0.75
        assert data[0]["tf_phi"] == 1.05


class TestSignalEndpoints:
    def test_latest(self, client):
        resp = client.get("/api/signals/latest")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data) == 5
        btc = next(s for s in data if s["symbol"] == "BTC")
        assert btc["net_forecast"] == 0.35
        assert btc["tf_ic"] == 0.090
        assert btc["ct_ic"] == 0.095

    def test_history(self, client):
        resp = client.get("/api/signals/history?symbol=BTC")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data) == 2
        assert data[0]["forecast"] == 0.4
        assert data[0]["dominant_regime"] == "Trending"


class TestRiskEndpoints:
    def test_status(self, client):
        resp = client.get("/api/risk/status")
        assert resp.status_code == 200
        data = resp.json()
        assert data["overall_status"] == "GREEN"
        assert data["nav"] == 21000
        assert not data["kill_switch_active"]
        assert len(data["flags"]) == 2

    def test_history(self, client):
        resp = client.get("/api/risk/history")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data) == 1

    def test_data_freshness(self, client):
        resp = client.get("/api/risk/data-freshness")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data) >= 2

    def test_alerts(self, client):
        resp = client.get("/api/risk/alerts")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data) == 1
        assert data[0]["alert_type"] == "regime_change"


class TestMetaEndpoints:
    def test_health(self, client):
        resp = client.get("/api/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"

    def test_config(self, client):
        resp = client.get("/api/config")
        assert resp.status_code == 200
        data = resp.json()
        assert "BTC" in data["symbols"]
        assert data["vol_target"] == 0.15
