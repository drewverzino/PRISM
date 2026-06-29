"""Canonical books (combined_e2_bv26) WITH idle-cash yield overlay, 2020-2026, retail/$1M.

Applies src.portfolio.idle_cash.add_idle_cash (real backfilled FRED DFF) on top of the
pure-alpha pipeline return, and reports the honest decomposition:

  - strategy-only (pure alpha)            : the trading edge
  - + idle-cash yield (total economic)    : what a real account earns on idle collateral
  - Sharpe shown THREE ways to avoid the carry artifact:
      * naive rf=0      mean/std         (this is where idle yield 'inflates' Sharpe)
      * EXCESS over DFF  mean(R-rf)/std   (the honest edge metric; idle yield ~cancels)

Idle yield is a cash-accounting overlay, NOT strategy alpha (spec sec 8.3 / idle_cash.py).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.data.features import FeatureStore
from src.data.store import DataStore
from src.portfolio.pipeline_v4 import run_v4_pipeline
from src.portfolio.idle_cash import idle_yield, idle_fraction

SYMBOLS = ["BTC", "ETH", "SOL", "AVAX", "LINK", "XRP", "DOT", "DOGE", "LTC", "ADA",
           "BCH", "UNI", "NEAR", "RUNE", "ICP", "AAVE", "FIL", "INJ"]
FS_START, FS_END = "2020-01-01", "2026-06-30"
GATE = [2022, 2023, 2024]
DAY = 365.0


def sharpe(r, rf_daily=None):
    x = r if rf_daily is None else (r - rf_daily)
    return float(x.mean() / x.std() * math.sqrt(DAY)) if x.std() else float("nan")


def cagr(r):
    nav = (1 + r).cumprod(); n = len(r)
    return float(nav.iloc[-1] ** (DAY / n) - 1)


def maxdd(r):
    nav = (1 + r).cumprod(); return float((nav / nav.cummax() - 1).min())


def main() -> None:
    store = DataStore("data/prism.db")
    fs = FeatureStore(store, SYMBOLS, FS_START, FS_END)
    rf_ann = fs.risk_free_rate()  # real DFF (decimal, annualised), daily
    rf_ann.index = pd.to_datetime(rf_ann.index)  # DB returns string dates; align to Timestamp index
    print(f"DFF series: {len(rf_ann.dropna())} obs, "
          f"{float(rf_ann.dropna().iloc[0]):.4f} .. {float(rf_ann.dropna().iloc[-1]):.4f}", flush=True)

    print("running canonical books, flat retail bps (= $1M) ...", flush=True)
    res = run_v4_pipeline(fs, SYMBOLS)  # canonical defaults, flat bps

    r = res.daily_returns.copy(); r.index = pd.to_datetime(r.index); r = r.dropna()
    w = res.daily_weights.copy(); w.index = pd.to_datetime(w.index)

    iy = idle_yield(w, rf_ann).reindex(r.index).fillna(0.0)          # daily idle-cash contribution
    r_tot = r.add(iy, fill_value=0.0)                                 # total economic daily return
    rf_daily = (rf_ann.reindex(r.index, method="ffill").bfill() / DAY)  # risk-free daily for excess Sharpe

    gross = w.abs().sum(axis=1).reindex(r.index).ffill()
    idle_frac = idle_fraction(gross)
    print(f"mean gross leverage {gross.mean():.3f}x  ->  mean idle fraction {idle_frac.mean():.3f}  "
          f"(margin_rate=0.10)\n", flush=True)

    rows = [
        ("strategy-only (pure alpha)", r),
        ("+ idle cash (total econ.)",  r_tot),
    ]
    yrs = sorted(set(r.index.year))

    print("=" * 104)
    print("CANONICAL BOOKS + IDLE-CASH YIELD — real DFF, net-of-cost flat bps (=$1M), 2020-2026")
    print("=" * 104)
    print(f"{'series':30} {'CAGR':>7} {'maxDD':>7} {'realVol':>7} {'Shrp(rf=0)':>11} {'Shrp(excess)':>13} {'gateShr(rf0)':>13}")
    for name, s in rows:
        gmask = s.index.year.isin(GATE)
        print(f"{name:30} {cagr(s):>7.3f} {maxdd(s):>7.3f} {float(s.std()*math.sqrt(DAY)):>7.3f} "
              f"{sharpe(s):>11.3f} {sharpe(s, rf_daily):>13.3f} {sharpe(s[gmask]):>13.3f}")

    print("\nper-year total return (strategy-only vs +idle):")
    print(f"{'series':30} " + " ".join(f"{y:>7}" for y in yrs))
    for name, s in rows:
        print(f"{name:30} " + " ".join(f"{float((1+s[s.index.year==y]).prod()-1):>7.3f}" for y in yrs))

    print("\nidle-cash uplift (real money, NOT alpha):")
    print(f"  CAGR  {cagr(r):.3f} -> {cagr(r_tot):.3f}  (+{(cagr(r_tot)-cagr(r))*100:.2f}pp)")
    print(f"  Sharpe(rf=0)    {sharpe(r):.3f} -> {sharpe(r_tot):.3f}   (+{sharpe(r_tot)-sharpe(r):.3f}  <- carry artifact)")
    print(f"  Sharpe(EXCESS)  {sharpe(r, rf_daily):.3f} -> {sharpe(r_tot, rf_daily):.3f}   "
          f"(Δ{sharpe(r_tot, rf_daily)-sharpe(r, rf_daily):+.3f}  <- ~0: idle yield is NOT edge)")
    print("=" * 104)
    print("READ: idle cash adds real dollars (CAGR up) but on an EXCESS-over-rf basis adds ~0 Sharpe —")
    print("it is collateral earning the risk-free rate, not trading skill. Report total CAGR honestly;")
    print("do NOT quote the rf=0 Sharpe uplift as improved edge.")
    print("=" * 104)


if __name__ == "__main__":
    main()
