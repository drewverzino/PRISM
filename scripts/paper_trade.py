#!/usr/bin/env python
"""PRISM weekly paper trading rebalance script.

Run every Friday 16:00–18:00 ET after data is fresh.

Usage
-----
    uv run python scripts/paper_trade.py
    uv run python scripts/paper_trade.py --nav 25000
    uv run python scripts/paper_trade.py --force       # overwrite today's entry
    uv run python scripts/paper_trade.py --date 2026-01-09   # back-fill a date

The script is IDEMPOTENT: running it twice on the same day prints a
"Skipping" message and returns 0.  Use --force to overwrite.

After running, review the printed trades and execute them manually:
  - Long positions: Coinbase Advanced (spot)
  - Short positions: Coinbase Financial Markets (CFM nano perps)
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import PROJECT_ROOT
from src.paper_trading.config import load_config
from src.paper_trading.runner import AlreadyRebalancedError, run_weekly_rebalance
from src.paper_trading.store import PaperTradeStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("prism.paper_trade")


def _print_summary(summary: dict, symbols: list[str], nav: float) -> None:
    print(f"\n{'='*62}")
    print(f"  PRISM Paper Trade - {summary['rebalance_date']}")
    print(f"{'='*62}")
    print(f"  Regime:          {summary['regime_state']}")
    print(f"  Exposure scalar: {summary['exposure_scalar']:.2f}")
    print(f"  DD scale:        {summary['dd_scale']:.2f}")
    print(f"  NAV:             ${summary['nav']:,.0f}")
    print(f"  Drawdown:        {summary['drawdown']:.1%}")
    print()
    print(f"  {'Asset':6s}  {'Weight':>8s}  {'Notional':>11s}  {'Dir':>5s}  {'Trade':>9s}")
    print(f"  {'-'*6}  {'-'*8}  {'-'*11}  {'-'*5}  {'-'*9}")
    for sym in symbols:
        w = summary["weights"].get(sym, 0.0)
        notional = w * summary["nav"]
        direction = "LONG" if w > 0.001 else ("SHORT" if w < -0.001 else "FLAT")
        trade = summary["trades"].get(sym, 0.0)
        trade_str = f"{trade:+.4f}" if abs(trade) > 1e-4 else "  (none)"
        print(f"  {sym:6s}  {w:+8.4f}  ${notional:+10,.0f}  {direction:>5s}  {trade_str}")
    print()
    print(f"  Gross leverage:  {summary['gross_exposure']:.3f}x")
    print(f"  Net exposure:    {summary['net_exposure']:+.3f}")
    print()
    print(f"  Net forecasts (signal strength driving sizing):")
    for sym in symbols:
        f_val = summary["forecasts"].get(sym, 0.0)
        bar = "#" * int(abs(f_val) * 20)
        direction = "+" if f_val >= 0 else "-"
        print(f"    {sym:6s}: {f_val:+.4f}  {direction}{bar}")
    print()
    print("  Action required: execute the non-zero TRADE column in Coinbase.")
    print(f"{'='*62}\n")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="PRISM weekly paper trade rebalance",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--nav", type=float, default=None,
                        help="Override starting NAV (default: from config)")
    parser.add_argument("--force", action="store_true",
                        help="Overwrite existing entry for today's date")
    parser.add_argument("--date", metavar="YYYY-MM-DD", default=None,
                        help="Override rebalance date (default: last Friday)")
    parser.add_argument("--config", metavar="PATH", default=None,
                        help="Path to paper_trading_config.yaml")
    args = parser.parse_args()

    cfg = load_config(Path(args.config)) if args.config else load_config()
    if args.nav is not None:
        cfg.starting_nav = args.nav

    db_path = cfg.paper_trade_db_path or (PROJECT_ROOT / "data" / "paper_trade.db")
    paper_store = PaperTradeStore(db_path)

    try:
        summary = run_weekly_rebalance(
            cfg,
            paper_store,
            force=args.force,
            rebalance_date=args.date,
        )
    except AlreadyRebalancedError as exc:
        log.warning("%s", exc)
        print(f"\nSkipping: {exc}")
        print("Use --force to overwrite.\n")
        return 0
    finally:
        paper_store.close()

    _print_summary(summary, cfg.symbols, cfg.starting_nav)
    return 0


if __name__ == "__main__":
    sys.exit(main())
