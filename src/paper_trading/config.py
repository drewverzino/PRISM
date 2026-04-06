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
