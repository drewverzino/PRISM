"""Risk endpoints: current status, history, data freshness, alerts."""
from __future__ import annotations

from datetime import date

from fastapi import APIRouter

from src.dashboard.api.deps import get_monitor_store
from src.dashboard.api.models import (
    RiskStatus,
    MonitorFlagOut,
    DataFreshnessItem,
    AlertOut,
)

router = APIRouter(prefix="/risk", tags=["risk"])


@router.get("/status", response_model=RiskStatus)
def get_risk_status():
    """Current monitor report from the latest snapshot."""
    store = get_monitor_store()
    try:
        snap = store.get_latest_snapshot()
        if snap is None:
            return RiskStatus()

        flags = []
        for f in (snap.get("flags_json") or []):
            flags.append(MonitorFlagOut(
                name=f["name"], status=f["status"],
                value=f["value"], message=f["message"],
            ))

        return RiskStatus(
            timestamp=snap.get("timestamp"),
            overall_status=snap.get("overall_status", "GREEN"),
            nav=snap.get("nav"),
            drawdown=snap.get("drawdown"),
            rolling_sharpe=snap.get("rolling_sharpe"),
            regime_state=snap.get("regime_state"),
            kill_switch_active=bool(snap.get("kill_switch_active")),
            weeks_logged=snap.get("weeks_logged", 0),
            flags=flags,
        )
    finally:
        store.close()


@router.get("/history")
def get_risk_history():
    """Monitor status timeline."""
    store = get_monitor_store()
    try:
        snapshots = store.get_all_snapshots()
        return [
            {
                "timestamp": s["timestamp"],
                "overall_status": s["overall_status"],
                "nav": s.get("nav"),
                "drawdown": s.get("drawdown"),
                "rolling_sharpe": s.get("rolling_sharpe"),
                "regime_state": s.get("regime_state"),
                "kill_switch_active": bool(s.get("kill_switch_active")),
            }
            for s in snapshots
        ]
    finally:
        store.close()


@router.get("/data-freshness", response_model=list[DataFreshnessItem])
def get_data_freshness():
    """Per-source data staleness from the latest monitor snapshot."""
    store = get_monitor_store()
    try:
        snap = store.get_latest_snapshot()
        if snap is None:
            return []

        freshness = snap.get("data_freshness_json") or {}
        today = date.today()
        items = []

        for source, symbols in freshness.items():
            for sym_key, last_date_str in symbols.items():
                if last_date_str == "NEVER":
                    days = 999
                    status = "RED"
                else:
                    try:
                        days = (today - date.fromisoformat(last_date_str)).days
                    except ValueError:
                        days = 999
                    if days >= 7:
                        status = "RED"
                    elif days >= 3:
                        status = "YELLOW"
                    else:
                        status = "GREEN"

                items.append(DataFreshnessItem(
                    source=source,
                    symbol=sym_key if sym_key != "_market" else None,
                    last_date=last_date_str,
                    days_stale=days,
                    status=status,
                ))

        return items
    finally:
        store.close()


@router.get("/alerts", response_model=list[AlertOut])
def get_recent_alerts():
    """Recent Discord alerts, newest first."""
    store = get_monitor_store()
    try:
        alerts = store.get_recent_alerts(limit=50)
        return [
            AlertOut(
                timestamp=a["timestamp"],
                alert_type=a["alert_type"],
                payload=a.get("payload_json") or {},
            )
            for a in alerts
        ]
    finally:
        store.close()
