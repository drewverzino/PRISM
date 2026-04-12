"""Tests for MonitorStore."""
import json
import tempfile
from pathlib import Path

import pytest

from src.monitoring.store import MonitorStore
from src.paper_trading.monitor import MonitorFlag, MonitorReport


def _make_report(status="GREEN", nav=20000, dd=-0.05, sharpe=0.8, regime="Trending"):
    return MonitorReport(
        generated_at="2026-04-12T14:00:00+00:00",
        overall_status=status,
        flags=[
            MonitorFlag(name="drawdown", status="GREEN", value="-5.0%", message="OK"),
        ],
        rolling_13w_sharpe=sharpe,
        current_drawdown=dd,
        current_nav=nav,
        regime_state=regime,
        weeks_logged=15,
        data_freshness={"ohlcv_spot": {"BTC": "2026-04-12"}},
        kill_switch_active=False,
    )


@pytest.fixture
def store(tmp_path):
    db = tmp_path / "test_monitor.db"
    s = MonitorStore(db)
    yield s
    s.close()


class TestMonitorStore:
    def test_insert_and_get_latest(self, store):
        report = _make_report()
        row_id = store.insert_snapshot(report)
        assert row_id >= 1

        latest = store.get_latest_snapshot()
        assert latest is not None
        assert latest["overall_status"] == "GREEN"
        assert latest["nav"] == 20000
        assert latest["drawdown"] == -0.05

    def test_flags_json_roundtrip(self, store):
        report = _make_report()
        store.insert_snapshot(report)
        latest = store.get_latest_snapshot()
        flags = latest["flags_json"]
        assert isinstance(flags, list)
        assert flags[0]["name"] == "drawdown"

    def test_freshness_json_roundtrip(self, store):
        report = _make_report()
        store.insert_snapshot(report)
        latest = store.get_latest_snapshot()
        freshness = latest["data_freshness_json"]
        assert isinstance(freshness, dict)
        assert freshness["ohlcv_spot"]["BTC"] == "2026-04-12"

    def test_get_previous_snapshot(self, store):
        r1 = _make_report(nav=20000)
        r2 = _make_report(nav=21000)
        r2.generated_at = "2026-04-12T15:00:00+00:00"

        store.insert_snapshot(r1)
        store.insert_snapshot(r2)

        prev = store.get_previous_snapshot()
        assert prev is not None
        assert prev["nav"] == 20000

    def test_get_all_snapshots(self, store):
        for i in range(5):
            r = _make_report(nav=20000 + i * 100)
            r.generated_at = f"2026-04-12T{10+i:02d}:00:00+00:00"
            store.insert_snapshot(r)

        all_snaps = store.get_all_snapshots()
        assert len(all_snaps) == 5
        assert all_snaps[0]["nav"] == 20000
        assert all_snaps[-1]["nav"] == 20400

    def test_alert_log(self, store):
        store.log_alert("regime_change", "regime_change_2026-04-12_12", {"from": "Choppy", "to": "Trending"})
        assert store.was_alert_sent("regime_change_2026-04-12_12")
        assert not store.was_alert_sent("regime_change_2026-04-12_18")

    def test_recent_alerts(self, store):
        for i in range(3):
            store.log_alert(f"type_{i}", f"key_{i}", {"index": i})

        alerts = store.get_recent_alerts(limit=10)
        assert len(alerts) == 3
        # Newest first
        assert alerts[0]["alert_type"] == "type_2"

    def test_empty_store(self, store):
        assert store.get_latest_snapshot() is None
        assert store.get_previous_snapshot() is None
        assert store.get_all_snapshots() == []
        assert store.get_recent_alerts() == []
