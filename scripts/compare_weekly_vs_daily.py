"""Diagnostic: compare weekly-mode vs daily-mode outputs head-by-head.

Temporary script to diagnose the Phase 4 v5 daily-mode regression.
Delete after the bug is fixed.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DB_PATH, DEFAULT_SYMBOLS
from src.data.features import FeatureStore
from src.data.store import DataStore
from src.portfolio.pipeline_v4 import run_v4_pipeline


def main() -> None:
    store = DataStore(DB_PATH)
    try:
        ohlcv = store.query("ohlcv_spot", symbol="BTC", start="2020-01-01", end="2030-01-01")
        all_dates = sorted(ohlcv.index.unique())
        is_cutoff = int(len(all_dates) * 0.80)
        is_start = str(all_dates[0].date()) if hasattr(all_dates[0], "date") else str(all_dates[0])
        is_end = str(all_dates[is_cutoff].date()) if hasattr(all_dates[is_cutoff], "date") else str(all_dates[is_cutoff])
        fs = FeatureStore(store, DEFAULT_SYMBOLS, is_start, is_end)
        symbols = list(DEFAULT_SYMBOLS)

        print("WEEKLY MODE (legacy)")
        r_weekly = run_v4_pipeline(fs, symbols, enable_daily_mode=False, enable_risk_manager=False, enable_cusum_gating=False)

        print("DAILY MODE weekly-fallback")
        r_daily = run_v4_pipeline(fs, symbols, enable_daily_mode=True, enable_risk_manager=False, enable_cusum_gating=False)
    finally:
        store.close()

    w_arr = np.asarray(r_weekly.weekly_returns.values, dtype=float)
    d_arr = np.asarray(r_daily.weekly_returns.values, dtype=float)
    daily_arr = np.asarray(r_daily.daily_returns.values, dtype=float)

    def stats(arr, label):
        m = float(np.mean(arr))
        s = float(np.std(arr))
        sh = m / s * np.sqrt(52.0) if s > 1e-10 else 0.0
        t = float(np.sum(arr))
        return m, s, sh, t

    wm, ws, wsh, wt = stats(w_arr, "weekly")
    dm, ds, dsh, dt = stats(d_arr, "daily")
    daily_total = float(np.sum(daily_arr))

    print(f"\n=== WEEKLY MODE ===")
    print(f"n_weeks: {len(w_arr)}")
    print(f"mean: {wm:.6f}, std: {ws:.6f}")
    print(f"Sharpe: {wsh:.4f}")
    print(f"sum (total log return): {wt:.4f}")
    print(f"exp(total) = NAV multiplier: {float(np.exp(wt)):.4f}")

    print(f"\n=== DAILY MODE (weekly fallback) ===")
    print(f"n_weeks (resampled): {len(d_arr)}")
    print(f"n_daily: {len(daily_arr)}")
    print(f"mean: {dm:.6f}, std: {ds:.6f}")
    print(f"Sharpe: {dsh:.4f}")
    print(f"sum weekly: {dt:.4f}")
    print(f"sum daily:  {daily_total:.4f}")
    print(f"exp(total) = NAV multiplier: {float(np.exp(dt)):.4f}")
    print(f"daily_nav.iloc[-1] / nav_start: {float(r_daily.daily_nav.iloc[-1]) / 20000:.4f}")

    print(f"\n=== DELTA ===")
    print(f"weekly_total - daily_total: {wt - dt:.4f} ({(wt - dt) * 100:.2f}pp)")
    print(f"weekly_sharpe - daily_sharpe: {wsh - dsh:.4f}")
    print(f"weekly n_weeks - daily n_weeks: {len(w_arr) - len(d_arr)}")

    print(f"\n=== FIRST 10 WEEKLY RETURNS ===")
    print("Weekly mode:")
    print(r_weekly.weekly_returns.head(10))
    print("\nDaily mode:")
    print(r_daily.weekly_returns.head(10))

    print(f"\n=== LAST 5 WEEKLY RETURNS ===")
    print("Weekly mode:")
    print(r_weekly.weekly_returns.tail(5))
    print("\nDaily mode:")
    print(r_daily.weekly_returns.tail(5))

    print(f"\n=== REBAL DATES ===")
    print(f"Weekly: len(weekly_weights) = {len(r_weekly.weekly_weights)}")
    print(f"Daily:  len(rebal_dates)    = {len(r_daily.rebal_dates)}")
    if r_daily.rebal_dates:
        print(f"Daily first 5 rebal: {list(r_daily.rebal_dates[:5])}")

    if r_weekly.weekly_weights:
        print(f"\n=== FIRST REBAL WEIGHTS ===")
        w0 = r_weekly.weekly_weights[0]
        nz = {k: round(v, 6) for k, v in dict(w0).items() if abs(v) > 1e-9}
        print(f"Weekly first weights (nonzero): {nz}")

    if r_daily.rebal_dates and r_daily.daily_weights is not None:
        first_rd = r_daily.rebal_dates[0]
        if first_rd in r_daily.daily_weights.index:
            d0 = r_daily.daily_weights.loc[first_rd]
            nz = {k: round(v, 6) for k, v in dict(d0).items() if abs(v) > 1e-9}
            print(f"Daily first weights at {first_rd}: {nz}")


if __name__ == "__main__":
    main()
