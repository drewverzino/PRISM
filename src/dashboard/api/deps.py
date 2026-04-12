"""Dependency injection for FastAPI routers.

Provides read-only database connections scoped to each request.
"""
from __future__ import annotations

from src.config import PROJECT_ROOT
from src.data.store import DataStore
from src.monitoring.store import MonitorStore
from src.paper_trading.store import PaperTradeStore

_PAPER_DB = PROJECT_ROOT / "data" / "paper_trade.db"
_PRISM_DB = PROJECT_ROOT / "data" / "prism.db"
_MONITOR_DB = PROJECT_ROOT / "data" / "monitor.db"


def get_paper_store() -> PaperTradeStore:
    return PaperTradeStore(_PAPER_DB)


def get_data_store() -> DataStore:
    return DataStore(_PRISM_DB)


def get_monitor_store() -> MonitorStore:
    return MonitorStore(_MONITOR_DB)
