"""Pydantic response models for the PRISM dashboard API."""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel


# ---------------------------------------------------------------------------
# Portfolio
# ---------------------------------------------------------------------------

class PositionOut(BaseModel):
    symbol: str
    weight: float
    forecast: float
    direction: str  # "LONG" | "SHORT" | "FLAT"
    trade: float    # weight delta from prior week


class PortfolioSummary(BaseModel):
    rebalance_date: Optional[str] = None
    nav: Optional[float] = None
    drawdown: Optional[float] = None
    cumulative_return: Optional[float] = None
    rolling_13w_sharpe: Optional[float] = None
    weekly_return: Optional[float] = None
    gross_exposure: Optional[float] = None
    net_exposure: Optional[float] = None
    regime_state: Optional[str] = None
    positions: list[PositionOut] = []


class PortfolioHistoryPoint(BaseModel):
    date: str
    nav: Optional[float] = None
    drawdown: Optional[float] = None
    weekly_return: Optional[float] = None
    sharpe: Optional[float] = None
    gross_exposure: Optional[float] = None


# ---------------------------------------------------------------------------
# Regime
# ---------------------------------------------------------------------------

class RegimeCurrent(BaseModel):
    dominant_regime: Optional[str] = None
    exposure_scalar: Optional[float] = None
    # v4 blended posterior
    p_trending: Optional[float] = None
    p_choppy: Optional[float] = None
    p_stress: Optional[float] = None
    # v4 book amplitude scalars (phi = SCALAR_MATRIX @ posterior)
    tf_phi: Optional[float] = None
    ct_phi: Optional[float] = None
    fc_phi: Optional[float] = None
    # BOCPD changepoint posterior
    bocpd_pi_t: Optional[float] = None


class RegimeHistoryPoint(BaseModel):
    date: str
    dominant_regime: Optional[str] = None
    p_trending: Optional[float] = None
    p_choppy: Optional[float] = None
    p_stress: Optional[float] = None
    tf_phi: Optional[float] = None
    ct_phi: Optional[float] = None
    fc_phi: Optional[float] = None
    exposure_scalar: Optional[float] = None
    bocpd_pi_t: Optional[float] = None


# ---------------------------------------------------------------------------
# Signals
# ---------------------------------------------------------------------------

class SignalLatest(BaseModel):
    symbol: str
    net_forecast: Optional[float] = None
    # v4 per-asset IC routing weights (from compute_book_ic_weights)
    tf_ic: Optional[float] = None
    ct_ic: Optional[float] = None
    fc_ic: Optional[float] = None


# ---------------------------------------------------------------------------
# Risk
# ---------------------------------------------------------------------------

class MonitorFlagOut(BaseModel):
    name: str
    status: str  # "GREEN" | "YELLOW" | "RED"
    value: str
    message: str


class RiskStatus(BaseModel):
    timestamp: Optional[str] = None
    overall_status: str = "GREEN"
    nav: Optional[float] = None
    drawdown: Optional[float] = None
    rolling_sharpe: Optional[float] = None
    regime_state: Optional[str] = None
    kill_switch_active: bool = False
    weeks_logged: int = 0
    flags: list[MonitorFlagOut] = []


class DataFreshnessItem(BaseModel):
    source: str
    symbol: Optional[str] = None
    last_date: str
    days_stale: int
    status: str  # "GREEN" | "YELLOW" | "RED"


class AlertOut(BaseModel):
    timestamp: str
    alert_type: str
    payload: dict


# ---------------------------------------------------------------------------
# Timeframe history (multi-resolution NAV snapshots)
# ---------------------------------------------------------------------------

class NavSnapshotOut(BaseModel):
    timestamp: str
    nav: Optional[float] = None
    drawdown: Optional[float] = None
    unrealized_pnl: Optional[float] = None


class RegimeSnapshotOut(BaseModel):
    timestamp: str
    regime_state: Optional[str] = None
    p_trending: Optional[float] = None
    p_choppy: Optional[float] = None
    p_stress: Optional[float] = None


class TimeframeResponse(BaseModel):
    timeframe: str
    count: int
    data: list[NavSnapshotOut]


# ---------------------------------------------------------------------------
# Meta
# ---------------------------------------------------------------------------

class HealthCheck(BaseModel):
    status: str = "ok"
    paper_trade_db: bool = False
    monitor_db: bool = False
    prism_db: bool = False


class ConfigOut(BaseModel):
    symbols: list[str]
    starting_nav: float
    vol_target: float = 0.15
    rebalance_day: str = "Friday"
