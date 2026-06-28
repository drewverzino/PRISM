"""Paper trading configuration: YAML loader and PaperTradingConfig dataclass."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml

from src.config import PROJECT_ROOT

CONFIG_PATH = PROJECT_ROOT / "config" / "paper_trading_config.yaml"


@dataclass
class RiskConfig:
    kill_switch_max_dd: float = -0.25
    alert_rolling_sharpe_below: float = 0.0
    alert_weekly_loss_threshold: float = -0.1174
    alert_drawdown_warn: float = -0.15


@dataclass
class PaperTradingConfig:
    starting_nav: float = 20000.0
    symbols: list[str] = field(
        default_factory=lambda: ["BTC", "ETH", "SOL", "AVAX", "LINK"]
    )
    rebalance_day: int = 4  # 0=Mon … 4=Fri
    # Idle-cash yield (spec §8.3): idle perp collateral earns DFF − 10bps. Default OFF for
    # bit-exact accounting parity; turn ON in the live config to credit the ~90%+ idle NAV.
    model_idle_cash: bool = False
    margin_rate: float = 0.10  # per-unit-notional perp margin (sets the idle fraction)
    # Weekly no-trade band: keep a prior position when |Δw| < threshold, to cut turnover/cost.
    # Default 0.0 = trade to target every week (bit-exact). ~0.05 captures the cost saving.
    rebal_threshold: float = 0.0
    risk: RiskConfig = field(default_factory=RiskConfig)
    db_path: Optional[Path] = None          # None → PROJECT_ROOT/data/prism.db
    paper_trade_db_path: Optional[Path] = None  # None → PROJECT_ROOT/data/paper_trade.db


def load_config(path: Path = CONFIG_PATH) -> PaperTradingConfig:
    """Load PaperTradingConfig from *path*. Returns defaults if file not found."""
    if not path.exists():
        return PaperTradingConfig()

    with open(path) as f:
        raw = yaml.safe_load(f) or {}

    pt = raw.get("paper_trading", {})
    risk_raw = raw.get("risk", {})

    return PaperTradingConfig(
        starting_nav=float(pt.get("starting_nav", 20000.0)),
        symbols=list(pt.get("symbols", ["BTC", "ETH", "SOL", "AVAX", "LINK"])),
        rebalance_day=int(pt.get("rebalance_day_num", 4)),
        model_idle_cash=bool(pt.get("model_idle_cash", False)),
        margin_rate=float(pt.get("margin_rate", 0.10)),
        rebal_threshold=float(pt.get("rebal_threshold", 0.0)),
        risk=RiskConfig(
            kill_switch_max_dd=float(risk_raw.get("kill_switch_max_dd", -0.25)),
            alert_rolling_sharpe_below=float(
                risk_raw.get("alert_rolling_sharpe_below", 0.0)
            ),
            alert_weekly_loss_threshold=float(
                risk_raw.get("alert_weekly_loss_threshold", -0.1174)
            ),
            alert_drawdown_warn=float(risk_raw.get("alert_drawdown_warn", -0.15)),
        ),
        db_path=Path(pt["db_path"]) if pt.get("db_path") else None,
        paper_trade_db_path=(
            Path(pt["paper_trade_db_path"]) if pt.get("paper_trade_db_path") else None
        ),
    )
