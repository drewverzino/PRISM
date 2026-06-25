"""WS5 Script 1: Conditional performance under macro states (Ilmanen style).

Conditions PRISM's weekly performance on:
  - VIX level terciles (low / mid / high equity vol)
  - DXY weekly direction (up vs down week)
  - Recession probability high vs low (split at median)
  - 10y real yield rising vs falling (weekly diff sign)
  - Own regime (trending / choppy / stress)

For each bucket: annualised return, Sharpe, n observations.
Buckets with n < 15 are flagged as low-confidence.

Reference: Ilmanen, *Expected Returns*, Ch. 9 (conditional performance).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analysis.seminar._common import (
    load_state,
    ann_sharpe,
    dominant_regime,
    to_weekly_simple,
    OUT,
    get_store_fs,
)

import numpy as np
import pandas as pd

RULE = "W-SUN"
LOW_N = 15  # flag buckets below this count


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _bucket_stats(weekly: pd.Series, mask: pd.Series, label: str) -> dict:
    """Return ann_ret, sharpe, n for the masked subset of weekly returns."""
    aligned = weekly.loc[weekly.index.intersection(mask.index)]
    m = mask.reindex(aligned.index).fillna(False)
    sub = aligned[m].dropna()
    n = int(len(sub))
    if n < 4:
        return {"ann_ret": None, "sharpe": None, "n": n, "low_confidence": True}
    # CAGR from weekly simple returns
    total = float(np.prod(1 + sub.values) - 1)
    years = n * 7 / 365
    ann_ret = float((1 + total) ** (1 / max(years, 1e-6)) - 1) if (1 + total) > 0 else float("nan")
    sharpe = ann_sharpe(sub)
    return {
        "ann_ret": round(ann_ret, 4),
        "sharpe": round(sharpe, 3),
        "n": n,
        "low_confidence": n < LOW_N,
    }


def _macro_to_weekly(daily: pd.Series, weekly_index: pd.DatetimeIndex) -> pd.Series:
    """Resample daily macro series to the strategy's weekly grid (last value, ffill)."""
    daily.index = pd.to_datetime(daily.index)
    # Forward-fill gaps up to 5 business days, then resample to weekly grid
    daily_ff = daily.ffill(limit=5)
    weekly = daily_ff.reindex(
        pd.date_range(daily_ff.index.min(), daily_ff.index.max(), freq="D"),
        method="ffill",
    )
    # Take last value in each week ending on the weekly index
    result = weekly.resample(RULE).last().reindex(weekly_index, method="ffill")
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(state, store, fs) -> dict:
    weekly = state.weekly.dropna()
    weekly.index = pd.to_datetime(weekly.index)
    widx = weekly.index

    # ------------------------------------------------------------------
    # 1. VIX level terciles
    # ------------------------------------------------------------------
    vix_daily = fs.vix()
    vix_daily.index = pd.to_datetime(vix_daily.index)
    vix_w = _macro_to_weekly(vix_daily, widx).dropna()

    t33 = float(vix_w.quantile(1 / 3))
    t67 = float(vix_w.quantile(2 / 3))

    vix_results = {
        "low": _bucket_stats(weekly, vix_w < t33, "VIX low"),
        "mid": _bucket_stats(weekly, (vix_w >= t33) & (vix_w < t67), "VIX mid"),
        "high": _bucket_stats(weekly, vix_w >= t67, "VIX high"),
        "thresholds": {"t33": round(t33, 2), "t67": round(t67, 2)},
    }

    # ------------------------------------------------------------------
    # 2. DXY weekly direction (up = positive weekly return, down = negative)
    # ------------------------------------------------------------------
    dxy_daily = fs.dxy()
    dxy_daily.index = pd.to_datetime(dxy_daily.index)
    dxy_w = _macro_to_weekly(dxy_daily, widx)
    dxy_ret = dxy_w.pct_change()  # weekly return of DXY

    dxy_results = {
        "up": _bucket_stats(weekly, dxy_ret > 0, "DXY up"),
        "down": _bucket_stats(weekly, dxy_ret <= 0, "DXY down"),
    }

    # ------------------------------------------------------------------
    # 3. Recession probability high vs low (split at median)
    # ------------------------------------------------------------------
    rec_daily = fs.recession_prob()
    rec_daily.index = pd.to_datetime(rec_daily.index)
    rec_w = _macro_to_weekly(rec_daily, widx).dropna()
    rec_median = float(rec_w.median())

    rec_results = {
        "low": _bucket_stats(weekly, rec_w <= rec_median, "Recession low"),
        "high": _bucket_stats(weekly, rec_w > rec_median, "Recession high"),
        "split_at_median": round(rec_median, 2),
    }

    # ------------------------------------------------------------------
    # 4. 10y real yield rising vs falling (weekly diff sign)
    # ------------------------------------------------------------------
    tips_daily = fs.tips_10y()
    tips_daily.index = pd.to_datetime(tips_daily.index)
    tips_w = _macro_to_weekly(tips_daily, widx)
    tips_diff = tips_w.diff()

    tips_results = {
        "rising": _bucket_stats(weekly, tips_diff > 0, "10y real yield rising"),
        "falling": _bucket_stats(weekly, tips_diff <= 0, "10y real yield falling"),
    }

    # ------------------------------------------------------------------
    # 5. Own regime (dominant_regime mapped to weekly)
    # ------------------------------------------------------------------
    dr_daily = dominant_regime(state.blended_posterior)
    dr_daily.index = pd.to_datetime(dr_daily.index)
    # Map daily regime to weekly: take the mode of each week
    dr_daily_num = dr_daily.map({"trending": 0, "choppy": 1, "stress": 2})
    dr_w_num = dr_daily_num.resample(RULE).apply(lambda x: x.mode()[0] if len(x) > 0 else np.nan)
    dr_w = dr_w_num.map({0: "trending", 1: "choppy", 2: "stress"})
    dr_w = dr_w.reindex(widx)

    regime_results = {
        "trending": _bucket_stats(weekly, dr_w == "trending", "trending"),
        "choppy": _bucket_stats(weekly, dr_w == "choppy", "choppy"),
        "stress": _bucket_stats(weekly, dr_w == "stress", "stress"),
    }

    # ------------------------------------------------------------------
    # Summary: where does PRISM do best/worst?
    # ------------------------------------------------------------------
    def _best_worst(d: dict) -> dict:
        """Find best and worst bucket by Sharpe across a conditioning variable."""
        valid = {k: v for k, v in d.items()
                 if isinstance(v, dict) and v.get("sharpe") is not None}
        if not valid:
            return {"best": None, "worst": None}
        best = max(valid, key=lambda k: valid[k]["sharpe"])
        worst = min(valid, key=lambda k: valid[k]["sharpe"])
        return {
            "best": {"bucket": best, "sharpe": valid[best]["sharpe"]},
            "worst": {"bucket": worst, "sharpe": valid[worst]["sharpe"]},
        }

    summary = {
        "vix": _best_worst(vix_results),
        "dxy": _best_worst(dxy_results),
        "recession": _best_worst(rec_results),
        "real_yield": _best_worst(tips_results),
        "own_regime": _best_worst(regime_results),
        "overall_sharpe": round(ann_sharpe(weekly), 3),
        "note": (
            "Buckets with n<15 are flagged low_confidence=True. "
            "Weekly macro state is last value in each W-SUN period, ffill. "
            "Regime is mode of daily dominant-regime within the week."
        ),
    }

    return {
        "vix_terciles": vix_results,
        "dxy_direction": dxy_results,
        "recession": rec_results,
        "real_yield": tips_results,
        "own_regime": regime_results,
        "summary": summary,
    }


def print_table(out: dict) -> None:
    print()
    print("=" * 65)
    print("  CONDITIONAL PERFORMANCE — MACRO STATE CONDITIONING")
    print("=" * 65)

    def _row(label: str, d: dict) -> None:
        ar = d.get("ann_ret")
        sh = d.get("sharpe")
        n = d.get("n", 0)
        lc = "⚠" if d.get("low_confidence") else " "
        ar_s = f"{ar:+.1%}" if ar is not None else "  N/A "
        sh_s = f"{sh:.3f}" if sh is not None else "  N/A"
        print(f"  {lc} {label:<32} n={n:3d}  Ann Ret={ar_s}  Sharpe={sh_s}")

    def _section(title: str, data: dict) -> None:
        print(f"\n  [{title}]")
        for k, v in data.items():
            if isinstance(v, dict) and "n" in v:
                _row(k, v)

    _section("VIX Terciles", out["vix_terciles"])
    _section("DXY Direction (weekly)", out["dxy_direction"])
    _section("Recession Probability (median split)", out["recession"])
    _section("10y Real Yield Direction (weekly diff)", out["real_yield"])
    _section("Own Regime (dominant daily mode per week)", out["own_regime"])

    print()
    s = out["summary"]
    print(f"  Overall Sharpe: {s['overall_sharpe']:.3f}")
    print()
    for var, bw in [(k, v) for k, v in s.items() if isinstance(v, dict) and "best" in v]:
        best = bw["best"]
        worst = bw["worst"]
        if best and worst:
            print(f"  {var:<14}  best={best['bucket']}({best['sharpe']:.2f})  "
                  f"worst={worst['bucket']}({worst['sharpe']:.2f})")
    print()
    print("  ⚠ = low-confidence bucket (n < 15)")
    print()


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.ERROR)

    state = load_state()
    store, fs = get_store_fs()
    try:
        result = run(state, store, fs)
    finally:
        store.close()

    print_table(result)

    out_path = OUT / "conditional_performance.json"
    with open(out_path, "w") as fh:
        json.dump(result, fh, indent=2, default=str)
    print(f"  Wrote {out_path}")
