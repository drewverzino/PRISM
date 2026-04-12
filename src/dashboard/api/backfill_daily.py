"""Backfill daily NAV snapshots from historical OHLCV closes + weekly weights.

For each weekly interval [rebalance_w, rebalance_w+1), computes daily
mark-to-market NAV using the position weights from that rebalance and
daily close prices from ohlcv_spot.

Usage
-----
    uv run python -m src.dashboard.api.backfill_daily
    uv run python -m src.dashboard.api.backfill_daily --force  # overwrite existing
"""
from __future__ import annotations

import argparse
import logging
import sys

import pandas as pd

from src.config import PROJECT_ROOT
from src.dashboard.api.nav_store import NavSnapshotStore
from src.data.store import DataStore
from src.paper_trading.store import PaperTradeStore

log = logging.getLogger(__name__)

_SYMBOLS = ["BTC", "ETH", "SOL", "AVAX", "LINK"]
_PRISM_DB = PROJECT_ROOT / "data" / "prism.db"
_PAPER_DB = PROJECT_ROOT / "data" / "paper_trade.db"


def backfill_daily_nav(force: bool = False) -> int:
    """Compute and insert daily NAV snapshots. Returns rows inserted."""
    paper = PaperTradeStore(_PAPER_DB)
    ds = DataStore(_PRISM_DB)
    nav_store = NavSnapshotStore(_PAPER_DB)

    try:
        df_log = paper.get_all()
        if df_log.empty:
            log.warning("No paper_trade_log entries — nothing to backfill.")
            return 0

        # Only include rows that have a realized NAV (skip the latest unfilled row)
        df_log = df_log.dropna(subset=["nav"])
        if df_log.empty:
            log.warning("No rows with NAV values — nothing to backfill.")
            return 0

        # Load daily closes for all symbols
        closes: dict[str, pd.Series] = {}
        for sym in _SYMBOLS:
            ohlcv = ds.query("ohlcv_spot", symbol=sym)
            if ohlcv.empty:
                log.warning("No OHLCV data for %s", sym)
                continue
            # DataStore returns date as the index; ensure it's a DatetimeIndex
            ohlcv.index = pd.to_datetime(ohlcv.index)
            closes[sym] = ohlcv["close"].sort_index()

        if not closes:
            log.error("No OHLCV data available — cannot backfill.")
            return 0

        # Check existing daily snapshots to skip them (unless --force)
        existing_count = nav_store.count("1d")
        if existing_count > 0 and not force:
            log.info(
                "Found %d existing daily snapshots. Use --force to overwrite.",
                existing_count,
            )

        rows_to_insert: list[dict] = []

        for i in range(len(df_log)):
            row = df_log.iloc[i]
            rebal_date = pd.Timestamp(row["rebalance_date"])
            base_nav = float(row["nav"])

            # Determine end of this interval
            if i + 1 < len(df_log):
                next_rebal = pd.Timestamp(df_log.iloc[i + 1]["rebalance_date"])
            else:
                # Last row — extend to today or the next natural boundary
                next_rebal = pd.Timestamp.now().normalize()

            # Extract weights
            weights: dict[str, float] = {}
            for sym in _SYMBOLS:
                w = row.get(f"{sym.lower()}_w")
                if w is not None and abs(float(w)) > 0.001:
                    weights[sym] = float(w)

            if not weights:
                continue

            # Get reference prices on the rebalance date
            ref_prices: dict[str, float] = {}
            for sym in weights:
                if sym not in closes:
                    continue
                # Find closest available close on or before rebalance date
                mask = closes[sym].index <= rebal_date
                if mask.any():
                    ref_prices[sym] = float(closes[sym][mask].iloc[-1])

            if not ref_prices:
                continue

            # Forward-filled regime state from the rebalance
            regime_state = row.get("dominant_regime") or row.get("regime_state")
            p_trending = row.get("p_trending")
            p_choppy = row.get("p_choppy")
            p_stress = row.get("p_stress")

            # Track HWM for drawdown within this interval
            hwm = float(row.get("hwm") or base_nav)

            # Generate daily snapshots for each day in [rebal_date, next_rebal)
            day = rebal_date
            while day < next_rebal:
                total_pnl = 0.0
                has_data = False
                for sym, w in weights.items():
                    if sym not in closes or sym not in ref_prices:
                        continue
                    mask = closes[sym].index <= day
                    if not mask.any():
                        continue
                    day_close = float(closes[sym][mask].iloc[-1])
                    ref_px = ref_prices[sym]
                    if ref_px > 0:
                        total_pnl += w * (day_close / ref_px - 1.0)
                        has_data = True

                if has_data:
                    daily_nav = base_nav * (1.0 + total_pnl)
                    hwm = max(hwm, daily_nav)
                    dd = (daily_nav / hwm) - 1.0 if hwm > 0 else 0.0

                    ts = day.strftime("%Y-%m-%d")
                    rows_to_insert.append({
                        "timestamp": ts,
                        "resolution": "1d",
                        "nav": round(daily_nav, 2),
                        "drawdown": round(dd, 6),
                        "base_nav": base_nav,
                        "unrealized_pnl": round(daily_nav - base_nav, 2),
                        "position_pnl_json": None,
                        "regime_state": regime_state,
                        "p_trending": p_trending,
                        "p_choppy": p_choppy,
                        "p_stress": p_stress,
                    })

                day += pd.Timedelta(days=1)

        if not rows_to_insert:
            log.info("No daily rows to insert.")
            return 0

        if force:
            # Clear existing daily snapshots before re-inserting
            nav_store._conn.execute(
                "DELETE FROM nav_snapshots WHERE resolution = '1d'"
            )
            nav_store._conn.commit()

        nav_store.insert_batch(rows_to_insert)
        log.info("Inserted %d daily NAV snapshots.", len(rows_to_insert))
        return len(rows_to_insert)

    finally:
        paper.close()
        ds.close()
        nav_store.close()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Backfill daily NAV snapshots")
    parser.add_argument("--force", action="store_true", help="Overwrite existing daily data")
    args = parser.parse_args()

    n = backfill_daily_nav(force=args.force)
    print(f"Done. {n} daily snapshots inserted.")


if __name__ == "__main__":
    main()
