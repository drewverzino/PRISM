"""Daily monitoring report for PRISM paper trading.

Checks performed
----------------
1. Current drawdown vs HWM — YELLOW at -15%, RED/kill-switch at -25%
2. Rolling 13-week Sharpe — YELLOW if negative
3. Single-week loss breach — RED if any week < ES99 (-11.74%)
4. Current regime state — YELLOW on Stress
5. Data freshness per source / asset — YELLOW at 3 days, RED at 7 days

Output
------
MonitorReport dataclass — fully JSON-serialisable via ``dataclasses.asdict()``.
Human-readable text via ``render_human_readable()``.
"""
from __future__ import annotations

import dataclasses
import logging
from datetime import date, datetime, timezone
from typing import Optional

import pandas as pd

from src.paper_trading.config import PaperTradingConfig
from src.paper_trading.store import PaperTradeStore

log = logging.getLogger(__name__)

# (table, symbol_or_None) pairs checked for data freshness
_FRESHNESS_CHECKS = [
    # OHLCV spot — all 18 universe assets
    ("ohlcv_spot", "BTC"),
    ("ohlcv_spot", "ETH"),
    ("ohlcv_spot", "SOL"),
    ("ohlcv_spot", "AVAX"),
    ("ohlcv_spot", "LINK"),
    ("ohlcv_spot", "XRP"),
    ("ohlcv_spot", "DOT"),
    ("ohlcv_spot", "DOGE"),
    ("ohlcv_spot", "LTC"),
    ("ohlcv_spot", "ADA"),
    ("ohlcv_spot", "BCH"),
    ("ohlcv_spot", "UNI"),
    ("ohlcv_spot", "NEAR"),
    ("ohlcv_spot", "RUNE"),
    ("ohlcv_spot", "ICP"),
    ("ohlcv_spot", "AAVE"),
    ("ohlcv_spot", "FIL"),
    ("ohlcv_spot", "INJ"),
    # Derivatives data — BTC primary (other assets may not have all sources)
    ("funding_rate", "BTC"),
    ("funding_rate", "ETH"),
    ("open_interest", "BTC"),
    ("long_short_ratio", "BTC"),
    ("mvrv", "BTC"),
    ("fear_greed", None),
    ("vix", None),
    ("dxy", None),
]

_STALE_WARN_DAYS = 3
_STALE_RED_DAYS = 7


@dataclasses.dataclass
class MonitorFlag:
    name: str
    status: str   # "GREEN" | "YELLOW" | "RED"
    value: str
    message: str


@dataclasses.dataclass
class MonitorReport:
    generated_at: str
    overall_status: str           # "GREEN" | "YELLOW" | "RED"
    flags: list[MonitorFlag]
    rolling_13w_sharpe: Optional[float]
    current_drawdown: Optional[float]
    current_nav: Optional[float]
    regime_state: Optional[str]
    weeks_logged: int
    data_freshness: dict          # {table: {symbol_or_market: last_date}}
    kill_switch_active: bool


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _rolling_sharpe_13w(returns: list[float]) -> Optional[float]:
    """Annualised Sharpe over the last 13 weekly returns, or None if < 13."""
    if len(returns) < 13:
        return None
    tail = pd.Series(returns[-13:])
    return float(tail.mean() / (tail.std() + 1e-10) * (52 ** 0.5))


def _data_freshness(data_store) -> dict:
    """Query last_date for all monitored tables. Returns nested dict."""
    result: dict = {}
    for table, symbol in _FRESHNESS_CHECKS:
        last = data_store.last_date(table, symbol=symbol)
        key = symbol if symbol else "_market"
        result.setdefault(table, {})[key] = last or "NEVER"
    return result


def _freshness_flags(freshness: dict) -> list[MonitorFlag]:
    """Convert freshness dict into MonitorFlag list."""
    today = date.today()
    flags: list[MonitorFlag] = []
    for table, symbols in freshness.items():
        for sym_key, last in symbols.items():
            name = f"data_{table}_{sym_key}"
            if last == "NEVER":
                flags.append(MonitorFlag(
                    name=name, status="RED", value="NEVER",
                    message=f"{table}/{sym_key}: no data found in database",
                ))
                continue
            days_ago = (today - date.fromisoformat(last)).days
            if days_ago >= _STALE_RED_DAYS:
                status, msg = "RED", f"{table}/{sym_key}: {last} ({days_ago}d ago - stale)"
            elif days_ago >= _STALE_WARN_DAYS:
                status, msg = "YELLOW", f"{table}/{sym_key}: {last} ({days_ago}d ago - warn)"
            else:
                status, msg = "GREEN", f"{table}/{sym_key}: fresh ({last})"
            flags.append(MonitorFlag(name=name, status=status, value=last, message=msg))
    return flags


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compute_monitor_report(
    paper_store: PaperTradeStore,
    data_store,
    config: PaperTradingConfig,
) -> MonitorReport:
    """Compute the full daily monitoring report.

    Parameters
    ----------
    paper_store:
        Open PaperTradeStore with all paper trade history.
    data_store:
        Open DataStore for data freshness checks.
    config:
        PaperTradingConfig for kill switch / alert thresholds.

    Returns
    -------
    MonitorReport
        All flags + summary metrics. Serialisable via dataclasses.asdict().
    """
    df = paper_store.get_all()
    flags: list[MonitorFlag] = []
    current_dd: Optional[float] = None
    current_nav: Optional[float] = None
    regime_state: Optional[str] = None
    rolling_sharpe: Optional[float] = None
    kill_switch = False

    if not df.empty:
        last = df.iloc[-1]
        current_nav = float(last["nav"]) if pd.notna(last.get("nav")) else None
        current_dd = float(last["drawdown"]) if pd.notna(last.get("drawdown")) else None
        regime_state = str(last["regime_state"]) if pd.notna(last.get("regime_state")) else None

        # --- Drawdown ---
        if current_dd is not None:
            if current_dd <= config.risk.kill_switch_max_dd:
                kill_switch = True
                flags.append(MonitorFlag(
                    name="drawdown", status="RED",
                    value=f"{current_dd:.1%}",
                    message=(
                        f"KILL SWITCH ACTIVE: drawdown {current_dd:.1%} reached "
                        f"kill threshold {config.risk.kill_switch_max_dd:.1%}. "
                        "LIQUIDATE ALL POSITIONS."
                    ),
                ))
            elif current_dd <= config.risk.alert_drawdown_warn:
                flags.append(MonitorFlag(
                    name="drawdown", status="YELLOW",
                    value=f"{current_dd:.1%}",
                    message=(
                        f"Drawdown warning: {current_dd:.1%} "
                        f"(threshold: {config.risk.alert_drawdown_warn:.1%})"
                    ),
                ))
            else:
                flags.append(MonitorFlag(
                    name="drawdown", status="GREEN",
                    value=f"{current_dd:.1%}",
                    message=f"Drawdown within normal range: {current_dd:.1%}",
                ))

        # --- Rolling 13-week Sharpe ---
        completed = df[df["realized_return"].notna()]
        rets = [float(r) for r in completed["realized_return"].tolist()]
        rolling_sharpe = _rolling_sharpe_13w(rets)
        if rolling_sharpe is not None:
            if rolling_sharpe < config.risk.alert_rolling_sharpe_below:
                flags.append(MonitorFlag(
                    name="rolling_13w_sharpe", status="YELLOW",
                    value=f"{rolling_sharpe:.3f}",
                    message=f"Rolling 13-week Sharpe negative: {rolling_sharpe:.3f}",
                ))
            else:
                flags.append(MonitorFlag(
                    name="rolling_13w_sharpe", status="GREEN",
                    value=f"{rolling_sharpe:.3f}",
                    message=f"Rolling 13-week Sharpe: {rolling_sharpe:.3f}",
                ))
        else:
            n = len(rets)
            flags.append(MonitorFlag(
                name="rolling_13w_sharpe", status="GREEN",
                value="N/A",
                message=f"Fewer than 13 completed weeks ({n} so far) - Sharpe pending",
            ))

        # --- ES99 breach (worst single week) ---
        if rets:
            worst = min(rets)
            if worst < config.risk.alert_weekly_loss_threshold:
                flags.append(MonitorFlag(
                    name="es99_breach", status="RED",
                    value=f"{worst:.2%}",
                    message=(
                        f"Weekly loss {worst:.2%} exceeds ES99 "
                        f"threshold {config.risk.alert_weekly_loss_threshold:.2%}"
                    ),
                ))
            else:
                flags.append(MonitorFlag(
                    name="es99_breach", status="GREEN",
                    value=f"{worst:.2%}",
                    message=f"Worst weekly return {worst:.2%} - within ES99 bound",
                ))

        # --- Regime ---
        flags.append(MonitorFlag(
            name="regime_state",
            status="YELLOW" if regime_state == "Stress" else "GREEN",
            value=str(regime_state),
            message=f"Current regime: {regime_state}",
        ))

    else:
        flags.append(MonitorFlag(
            name="paper_trade_log", status="YELLOW",
            value="empty",
            message="No paper trade entries yet. Run scripts/paper_trade.py to start.",
        ))

    # --- Data freshness ---
    freshness = _data_freshness(data_store)
    flags += _freshness_flags(freshness)

    # Overall status: worst flag level
    if any(f.status == "RED" for f in flags):
        overall = "RED"
    elif any(f.status == "YELLOW" for f in flags):
        overall = "YELLOW"
    else:
        overall = "GREEN"

    return MonitorReport(
        generated_at=datetime.now(timezone.utc).isoformat(),
        overall_status=overall,
        flags=flags,
        rolling_13w_sharpe=rolling_sharpe,
        current_drawdown=current_dd,
        current_nav=current_nav,
        regime_state=regime_state,
        weeks_logged=len(df),
        data_freshness=freshness,
        kill_switch_active=kill_switch,
    )


def render_human_readable(report: MonitorReport) -> str:
    """Render MonitorReport as formatted terminal text."""
    _ICON = {"GREEN": "[ OK  ]", "YELLOW": "[WARN ]", "RED": "[FAIL ]"}
    lines = [
        "",
        "=" * 62,
        "  PRISM Paper Trading - Daily Monitor",
        f"  {report.generated_at[:19]} UTC",
        f"  Overall status: {report.overall_status}",
        "=" * 62,
        "",
    ]
    if report.current_nav is not None:
        lines.append(f"  NAV:                  ${report.current_nav:>10,.0f}")
    if report.current_drawdown is not None:
        lines.append(f"  Drawdown from HWM:    {report.current_drawdown:>10.1%}")
    sharpe_val = f"{report.rolling_13w_sharpe:.3f}" if report.rolling_13w_sharpe is not None else "N/A (<13w)"
    lines.append(f"  Rolling Sharpe (13w): {sharpe_val:>10s}")
    if report.regime_state:
        lines.append(f"  Regime:               {report.regime_state:>10s}")
    lines.append(f"  Weeks logged:         {report.weeks_logged:>10d}")

    if report.kill_switch_active:
        lines += [
            "",
            "  " + "!" * 58,
            "  !! KILL SWITCH ACTIVE - LIQUIDATE ALL POSITIONS NOW !!",
            "  " + "!" * 58,
        ]

    lines += ["", "  Flags:"]
    # Portfolio flags first, then data-freshness flags
    portfolio_flags = [f for f in report.flags if not f.name.startswith("data_")]
    data_flags = [f for f in report.flags if f.name.startswith("data_")]

    for flag in portfolio_flags:
        icon = _ICON.get(flag.status, "[??? ]")
        lines.append(f"    {icon}  {flag.message}")

    if data_flags:
        lines.append("")
        lines.append("  Data freshness:")
        for flag in data_flags:
            if flag.status != "GREEN":  # only show non-fresh in human output
                icon = _ICON.get(flag.status, "[??? ]")
                lines.append(f"    {icon}  {flag.message}")
        green_count = sum(1 for f in data_flags if f.status == "GREEN")
        if green_count:
            lines.append(f"    [ OK  ]  {green_count} source(s) fresh (omitted)")

    lines += ["", "=" * 62, ""]
    return "\n".join(lines)
