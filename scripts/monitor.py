#!/usr/bin/env python
"""PRISM daily paper trading monitor.

Run each morning to check portfolio health, data freshness, and risk limits.
Produces a GREEN / YELLOW / RED status report and saves JSON to
``data/monitor_latest.json``.

Usage
-----
    uv run python scripts/monitor.py
    uv run python scripts/monitor.py --json-only      # machine-readable only
    uv run python scripts/monitor.py --no-save        # skip JSON write
    uv run python scripts/monitor.py --config path/to/config.yaml

Exit codes
----------
    0 — GREEN or YELLOW (normal operation)
    1 — RED (action required; kill switch may be active)

This makes the script usable in cron / CI::

    uv run python scripts/monitor.py || notify_oncall.sh
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DB_PATH, PROJECT_ROOT
from src.data.store import DataStore
from src.paper_trading.config import load_config
from src.paper_trading.monitor import compute_monitor_report, render_human_readable
from src.paper_trading.store import PaperTradeStore

logging.basicConfig(
    level=logging.WARNING,  # quiet by default; report goes to stdout
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="PRISM daily paper trading monitor",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--json-only", action="store_true",
                        help="Print JSON report only (no human-readable output)")
    parser.add_argument("--no-save", action="store_true",
                        help="Do not write JSON to data/monitor_latest.json")
    parser.add_argument("--config", metavar="PATH", default=None,
                        help="Path to paper_trading_config.yaml")
    args = parser.parse_args()

    cfg = load_config(Path(args.config)) if args.config else load_config()

    db_path = cfg.paper_trade_db_path or (PROJECT_ROOT / "data" / "paper_trade.db")
    paper_store = PaperTradeStore(db_path)
    data_store = DataStore(DB_PATH)

    try:
        report = compute_monitor_report(paper_store, data_store, cfg)
    finally:
        paper_store.close()
        data_store.close()

    # Save JSON
    if not args.no_save:
        out_path = PROJECT_ROOT / "data" / "monitor_latest.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(dataclasses.asdict(report), f, indent=2)

    # Print
    if args.json_only:
        print(json.dumps(dataclasses.asdict(report), indent=2))
    else:
        print(render_human_readable(report))
        if not args.no_save:
            print(f"  JSON saved -> data/monitor_latest.json")

    return 1 if report.overall_status == "RED" else 0


if __name__ == "__main__":
    sys.exit(main())
