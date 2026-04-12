"""Monitor scheduler: single-cycle entry point for cron/Task Scheduler.

Usage
-----
    uv run python -m src.monitoring.scheduler

Each invocation runs one monitor cycle:
1. Compute MonitorReport (reuses existing paper_trading.monitor)
2. Persist snapshot to monitor.db
3. Compare with previous snapshot → fire Discord alerts on transitions
"""
from __future__ import annotations

import dataclasses
import logging
import sys
from datetime import date, datetime, timezone

from src.data.store import DataStore
from src.monitoring.config import MonitorServiceConfig, load_monitor_config
from src.monitoring.discord import DiscordClient
from src.monitoring.store import MonitorStore
from src.paper_trading.config import PaperTradingConfig, load_config as load_pt_config
from src.paper_trading.monitor import MonitorReport, compute_monitor_report
from src.paper_trading.store import PaperTradeStore

log = logging.getLogger(__name__)


def _make_alert_key(alert_type: str, cooldown_hours: int) -> str:
    """Generate a dedup key scoped to the current cooldown window.

    Keys look like ``regime_change_2026-04-12_14`` for a 6-hour window
    starting at hour 14. This ensures the same alert is not re-sent
    within the cooldown period.
    """
    now = datetime.now(timezone.utc)
    bucket = now.hour // max(cooldown_hours, 1) * max(cooldown_hours, 1)
    return f"{alert_type}_{now.strftime('%Y-%m-%d')}_{bucket:02d}"


def compute_alerts(
    report: MonitorReport,
    prev_snapshot: dict | None,
    monitor_store: MonitorStore,
    cooldown_hours: int,
) -> list[dict]:
    """Compare current report with previous snapshot, return alert payloads.

    Only returns alerts that have not been sent within the cooldown window.
    """
    alerts: list[dict] = []

    def _should_send(alert_type: str) -> bool:
        key = _make_alert_key(alert_type, cooldown_hours)
        return not monitor_store.was_alert_sent(key)

    prev_status = prev_snapshot["overall_status"] if prev_snapshot else "GREEN"
    prev_regime = prev_snapshot.get("regime_state") if prev_snapshot else None

    # Regime change
    if report.regime_state and report.regime_state != prev_regime and prev_regime is not None:
        if _should_send("regime_change"):
            alerts.append({
                "type": "regime_change",
                "old_regime": prev_regime,
                "new_regime": report.regime_state,
                "nav": report.current_nav,
                "drawdown": report.current_drawdown,
                "sharpe": report.rolling_13w_sharpe,
            })

    # Kill switch
    if report.kill_switch_active:
        if _should_send("kill_switch"):
            alerts.append({
                "type": "kill_switch",
                "drawdown": report.current_drawdown,
                "nav": report.current_nav,
            })

    # Drawdown warning (YELLOW, not kill switch)
    elif report.current_drawdown is not None and report.current_drawdown <= -0.15:
        prev_dd = prev_snapshot.get("drawdown") if prev_snapshot else 0
        if prev_dd is None or prev_dd > -0.15:
            if _should_send("dd_warning"):
                alerts.append({
                    "type": "dd_warning",
                    "drawdown": report.current_drawdown,
                    "nav": report.current_nav,
                    "threshold": -0.15,
                })

    # Sharpe warning
    if report.rolling_13w_sharpe is not None and report.rolling_13w_sharpe < 0:
        prev_sharpe = prev_snapshot.get("rolling_sharpe") if prev_snapshot else None
        if prev_sharpe is None or prev_sharpe >= 0:
            if _should_send("sharpe_warning"):
                alerts.append({
                    "type": "sharpe_warning",
                    "sharpe": report.rolling_13w_sharpe,
                })

    # Data staleness
    stale_sources = []
    for flag in report.flags:
        if flag.name.startswith("data_") and flag.status in ("YELLOW", "RED"):
            parts = flag.name.split("_", 2)
            stale_sources.append({
                "source": flag.name,
                "last_date": flag.value,
                "days": flag.message.split("(")[-1].split("d")[0] if "d ago" in flag.message else "?",
            })
    if stale_sources and _should_send("data_stale"):
        alerts.append({
            "type": "data_stale",
            "stale_sources": stale_sources,
        })

    # Recovery (status improved)
    status_order = {"GREEN": 0, "YELLOW": 1, "RED": 2}
    if status_order.get(report.overall_status, 2) < status_order.get(prev_status, 0):
        if _should_send("recovery"):
            alerts.append({
                "type": "recovery",
                "old_status": prev_status,
                "new_status": report.overall_status,
                "nav": report.current_nav,
            })

    return alerts


def fire_alerts(discord: DiscordClient, alerts: list[dict], monitor_store: MonitorStore, cooldown_hours: int) -> None:
    """Send alerts via Discord and log them."""
    for alert in alerts:
        alert_type = alert["type"]
        alert_key = _make_alert_key(alert_type, cooldown_hours)

        sent = False
        if alert_type == "regime_change":
            sent = discord.send_regime_change(
                old_regime=alert["old_regime"],
                new_regime=alert["new_regime"],
                nav=alert.get("nav"),
                drawdown=alert.get("drawdown"),
                sharpe=alert.get("sharpe"),
            )
        elif alert_type == "kill_switch":
            sent = discord.send_kill_switch(
                drawdown=alert["drawdown"],
                nav=alert["nav"],
            )
        elif alert_type == "dd_warning":
            sent = discord.send_drawdown_warning(
                drawdown=alert["drawdown"],
                nav=alert["nav"],
                threshold=alert["threshold"],
            )
        elif alert_type == "sharpe_warning":
            sent = discord.send_sharpe_warning(sharpe=alert["sharpe"])
        elif alert_type == "data_stale":
            sent = discord.send_data_stale(stale_sources=alert["stale_sources"])
        elif alert_type == "recovery":
            sent = discord.send_recovery(
                old_status=alert["old_status"],
                new_status=alert["new_status"],
                nav=alert["nav"],
            )

        if sent:
            monitor_store.log_alert(alert_type, alert_key, alert)
            log.info("Alert sent and logged: %s (%s)", alert_type, alert_key)


def run_monitor_cycle(config: MonitorServiceConfig | None = None) -> MonitorReport:
    """Execute a single monitoring cycle: check → persist → alert.

    Returns the MonitorReport for testing/inspection.
    """
    if config is None:
        config = load_monitor_config()

    pt_config = load_pt_config()
    paper_store = PaperTradeStore(config.paper_trade_db_path)
    data_store = DataStore(config.prism_db_path)
    monitor_store = MonitorStore(config.monitor_db_path)

    try:
        # 1. Compute report
        report = compute_monitor_report(paper_store, data_store, pt_config)
        log.info(
            "Monitor cycle: status=%s nav=%s dd=%s",
            report.overall_status,
            report.current_nav,
            report.current_drawdown,
        )

        # 2. Persist snapshot
        monitor_store.insert_snapshot(report)

        # 3. Compute and fire alerts
        prev = monitor_store.get_previous_snapshot()
        alerts = compute_alerts(report, prev, monitor_store, config.alert_cooldown_hours)

        if alerts and config.discord_webhook_url:
            discord = DiscordClient(config.discord_webhook_url)
            fire_alerts(discord, alerts, monitor_store, config.alert_cooldown_hours)

        return report

    finally:
        paper_store.close()
        data_store.close()
        monitor_store.close()


def main() -> None:
    """CLI entry point."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    report = run_monitor_cycle()

    # Print human-readable summary
    from src.paper_trading.monitor import render_human_readable
    print(render_human_readable(report))

    # Exit 1 on RED (for Task Scheduler / cron alerting)
    if report.overall_status == "RED":
        sys.exit(1)


if __name__ == "__main__":
    main()
