#!/usr/bin/env python
"""S32: Daily CPCV comparison — daily vs weekly return granularity."""
from __future__ import annotations
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
from src.config import DB_PATH, DEFAULT_SYMBOLS
from src.data.store import DataStore
from src.data.features import FeatureStore
from src.portfolio.pipeline_v4 import run_v4_pipeline
from src.validation.cpcv import run_cpcv
from src.validation.pbo import compute_pbo

def main():
    store = DataStore(DB_PATH)
    ohlcv = store.query("ohlcv_spot", symbol="BTC", start="2020-01-01", end="2030-01-01")
    all_dates = sorted(ohlcv.index.unique())
    is_cutoff = int(len(all_dates) * 0.80)
    is_start = str(all_dates[0])
    is_end = str(all_dates[is_cutoff])

    fs = FeatureStore(store, DEFAULT_SYMBOLS, start=is_start, end=is_end)
    result = run_v4_pipeline(
        fs, DEFAULT_SYMBOLS,
        base_vol_target=0.26,
        regime_conditional_cusum={"trending": 0.06, "choppy": 0.06, "stress": 0.08},
        max_rebal_interval_days=14,
        enable_cusum_gating=True,
        enable_daily_mode=True,
        enable_risk_manager=False,
    )
    store.close()

    weekly = result.weekly_returns
    daily = result.daily_returns

    # Weekly CPCV (standard)
    weekly_cpcv = run_cpcv(weekly, purge=1, embargo=2, periods_per_year=52.0)
    weekly_pbo = compute_pbo(weekly)
    weekly_pbo_val = weekly_pbo["pbo"] if isinstance(weekly_pbo, dict) else float(weekly_pbo)

    # Daily CPCV
    daily_cpcv = run_cpcv(daily, purge=5, embargo=10, periods_per_year=252.0)
    daily_pbo = compute_pbo(daily)
    daily_pbo_val = daily_pbo["pbo"] if isinstance(daily_pbo, dict) else float(daily_pbo)

    w_sharpe = float(weekly.mean() / weekly.std() * np.sqrt(52)) if weekly.std() > 1e-10 else 0.0
    d_sharpe = float(daily.mean() / daily.std() * np.sqrt(252)) if daily.std() > 1e-10 else 0.0

    print("=" * 70)
    print("  Daily vs Weekly CPCV Comparison")
    print(f"  Universe: {len(DEFAULT_SYMBOLS)} assets, IS: {is_start} to {is_end}")
    print("=" * 70)
    print(f"  {'Metric':<28} {'Weekly':>12} {'Daily':>12}")
    print(f"  {'-'*28} {'-'*12} {'-'*12}")
    print(f"  {'N observations':<28} {len(weekly):>12d} {len(daily):>12d}")
    print(f"  {'IS Sharpe (ann.)':<28} {w_sharpe:>12.4f} {d_sharpe:>12.4f}")
    print(f"  {'CPCV mean Sharpe':<28} {weekly_cpcv['mean_sharpe']:>12.4f} {daily_cpcv['mean_sharpe']:>12.4f}")
    print(f"  {'CPCV std Sharpe':<28} {weekly_cpcv['std_sharpe']:>12.4f} {daily_cpcv['std_sharpe']:>12.4f}")
    print(f"  {'CPCV % positive':<28} {weekly_cpcv['pass_rate']:>12.2%} {daily_cpcv['pass_rate']:>12.2%}")
    print(f"  {'PBO':<28} {weekly_pbo_val:>12.4f} {daily_pbo_val:>12.4f}")
    print(f"  {'Purge (obs)':<28} {'1':>12} {'5':>12}")
    print(f"  {'Embargo (obs)':<28} {'2':>12} {'10':>12}")

    # Per-path comparison
    print(f"\n  {'Path Sharpes (weekly)':}")
    for i, s in enumerate(weekly_cpcv["path_sharpes"]):
        print(f"    Path {i+1:2d}: {s:+.4f}")
    print(f"\n  {'Path Sharpes (daily)':}")
    for i, s in enumerate(daily_cpcv["path_sharpes"]):
        print(f"    Path {i+1:2d}: {s:+.4f}")
    print("=" * 70)


if __name__ == "__main__":
    main()
