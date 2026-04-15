"""CLI handler functions for execution subcommands."""
from __future__ import annotations

import asyncio
import json
import logging
from datetime import date
from pathlib import Path

logger = logging.getLogger(__name__)


def handle_shadow_run(args) -> int:
    from src.execution.config import load_execution_config
    from src.execution.store import ExecutionStore
    from src.execution.engine import ExecutionEngine
    from src.execution.venues.coinbase import CoinbaseClient
    from src.execution.venues.kraken import KrakenClient

    config = load_execution_config()
    # Force shadow mode regardless of config
    from dataclasses import replace
    config = replace(config, mode="shadow")

    store = ExecutionStore()
    coinbase = CoinbaseClient(api_key=config.coinbase.api_key, api_secret=config.coinbase.api_secret)
    kraken = KrakenClient(api_key=config.kraken.api_key, api_secret=config.kraken.api_secret)
    engine = ExecutionEngine(config=config, store=store, coinbase=coinbase, kraken=kraken)

    # Get target weights from paper trading
    from src.paper_trading.store import PaperTradeStore
    paper_store = PaperTradeStore()
    last = paper_store.get_last_entry()
    if not last:
        print("No paper trading entries found. Run a rebalance first.")
        return 1

    import pandas as pd
    weights_json = last.get("weights_json")
    if weights_json:
        weights = pd.Series(json.loads(weights_json))
    else:
        weights = pd.Series({
            sym: last.get(f"{sym.lower()}_w", 0)
            for sym in ["BTC", "ETH", "SOL", "AVAX", "LINK"]
        })

    nav = args.nav or last.get("nav", 20000)
    rebalance_date = date.fromisoformat(args.date) if args.date else date.today()
    result = asyncio.run(engine.run(weights, nav=nav, rebalance_date=rebalance_date))

    print(f"\nShadow execution complete:")
    print(f"  Plan ID: {result.plan.plan_id}")
    print(f"  Trades:  {len(result.plan.trades)}")
    print(f"  Duration: {result.duration_seconds:.1f}s")
    for t in result.plan.trades:
        print(f"    {t.side.value.upper()} {t.symbol} @ {t.venue.value}: ${t.notional_usd}")

    store.close()
    paper_store.close()
    return 0


def handle_status(args) -> int:
    from src.execution.store import ExecutionStore
    store = ExecutionStore()
    plan = store.get_latest_plan()
    recon = store.get_latest_reconciliation()

    if plan:
        print(f"Last plan: {plan['plan_id'][:8]}... ({plan['status']}) on {plan['rebalance_date']}")
        print(f"  Mode: {plan['mode']}, NAV: ${plan['nav']:,.0f}")
    else:
        print("No execution plans found.")

    if recon:
        print(f"Last reconciliation: {recon['status'].upper()} at {recon['timestamp']}")
    else:
        print("No reconciliation snapshots.")

    store.close()
    return 0


def handle_emergency_close(args) -> int:
    from src.execution.config import load_execution_config
    from src.execution.store import ExecutionStore
    from src.execution.engine import ExecutionEngine
    from src.execution.venues.coinbase import CoinbaseClient
    from src.execution.venues.kraken import KrakenClient

    config = load_execution_config()
    store = ExecutionStore()
    coinbase = CoinbaseClient(api_key=config.coinbase.api_key, api_secret=config.coinbase.api_secret)
    kraken = KrakenClient(api_key=config.kraken.api_key, api_secret=config.kraken.api_secret)
    engine = ExecutionEngine(config=config, store=store, coinbase=coinbase, kraken=kraken)

    print("EMERGENCY CLOSE: Cancelling all orders and closing all positions...")
    asyncio.run(engine.emergency_close())
    print("Done. All positions should be flat. Verify manually.")
    store.close()
    return 0


def handle_history(args) -> int:
    from src.execution.store import ExecutionStore
    store = ExecutionStore()
    rows = store._conn.execute(
        "SELECT plan_id, rebalance_date, mode, status, nav, created_at FROM execution_plans ORDER BY created_at DESC LIMIT ?",
        (args.last,),
    ).fetchall()

    if not rows:
        print("No execution history.")
    else:
        for row in rows:
            r = dict(row)
            print(f"  {r['rebalance_date']} | {r['status']:10s} | {r['mode']:7s} | NAV ${r['nav']:,.0f} | {r['plan_id'][:8]}...")

    store.close()
    return 0


def handle_set_mode(args) -> int:
    import yaml
    config_path = Path(__file__).resolve().parents[2] / "config" / "execution_config.yaml"
    with open(config_path) as f:
        raw = yaml.safe_load(f)
    raw["execution"]["mode"] = args.mode
    with open(config_path, "w") as f:
        yaml.dump(raw, f, default_flow_style=False)
    print(f"Execution mode set to: {args.mode}")
    return 0
