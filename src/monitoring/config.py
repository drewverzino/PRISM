"""Monitor service configuration: Discord webhook, schedule, thresholds."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml

from src.config import PROJECT_ROOT

CONFIG_PATH = PROJECT_ROOT / "config" / "monitor_config.yaml"


@dataclass
class ScheduleConfig:
    start_hour_et: int = 8
    end_hour_et: int = 23
    overnight_hour_et: int = 3
    interval_minutes: int = 60


@dataclass
class MonitorServiceConfig:
    monitor_db_path: Path = field(
        default_factory=lambda: PROJECT_ROOT / "data" / "monitor.db"
    )
    paper_trade_db_path: Path = field(
        default_factory=lambda: PROJECT_ROOT / "data" / "paper_trade.db"
    )
    prism_db_path: Path = field(
        default_factory=lambda: PROJECT_ROOT / "data" / "prism.db"
    )
    discord_webhook_url: Optional[str] = None
    schedule: ScheduleConfig = field(default_factory=ScheduleConfig)
    alert_cooldown_hours: int = 6


def load_monitor_config(path: Path = CONFIG_PATH) -> MonitorServiceConfig:
    """Load MonitorServiceConfig from YAML + environment variables.

    The Discord webhook URL is always read from the ``DISCORD_WEBHOOK_URL``
    environment variable (never stored in YAML).
    """
    cfg = MonitorServiceConfig()

    if path.exists():
        with open(path) as f:
            raw = yaml.safe_load(f) or {}

        monitor = raw.get("monitor", {})
        if monitor.get("db_path"):
            cfg.monitor_db_path = Path(monitor["db_path"])
        if monitor.get("paper_trade_db_path"):
            cfg.paper_trade_db_path = Path(monitor["paper_trade_db_path"])
        if monitor.get("prism_db_path"):
            cfg.prism_db_path = Path(monitor["prism_db_path"])
        cfg.alert_cooldown_hours = int(
            monitor.get("alert_cooldown_hours", cfg.alert_cooldown_hours)
        )

        sched = monitor.get("schedule", {})
        cfg.schedule = ScheduleConfig(
            start_hour_et=int(sched.get("start_hour_et", 8)),
            end_hour_et=int(sched.get("end_hour_et", 23)),
            overnight_hour_et=int(sched.get("overnight_hour_et", 3)),
            interval_minutes=int(sched.get("interval_minutes", 60)),
        )

    # Webhook URL always from env (secrets never in YAML)
    cfg.discord_webhook_url = os.getenv("DISCORD_WEBHOOK_URL") or None

    return cfg
