"""WS5 Script 2: Tail risk and drawdown analysis (Ilmanen — tail/drawdown focus).

Surfaces:
  - Full benchmark metric suite (Sharpe, Sortino, Calmar, Max DD, VaR/CVaR, skew,
    kurtosis, Tail Ratio, Ulcer Index) via compute_strategy_metrics
  - Full drawdown episode distribution from daily_nav (depth, duration, recovery)
  - Conditional Drawdown at Risk (CDaR 95%)
  - Downside deviation (annualised, MAR=0)
  - PRISM return in its own 5 worst weeks
  - PRISM return in BTC's 5 worst weeks (shows uncorrelated losses)

Reference: Ilmanen, *Expected Returns*, Ch. 3 (tail risk);
           Rockafellar & Uryasev (2002) for CDaR.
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
from src.validation.benchmarks import compute_strategy_metrics

RULE = "W-SUN"


# ---------------------------------------------------------------------------
# Drawdown episode detection on daily NAV
# ---------------------------------------------------------------------------

def _daily_drawdown_series(nav: pd.Series) -> pd.Series:
    """Return daily drawdown series (negative values) from NAV."""
    return nav / nav.cummax() - 1.0


def _find_episodes(nav: pd.Series, threshold: float = 0.005) -> list[dict]:
    """Identify every drawdown episode: peak -> trough -> recovery (or still open).

    Parameters
    ----------
    threshold:
        Minimum depth to count as a drawdown episode (default 0.5%).
    """
    dd = _daily_drawdown_series(nav)
    episodes = []
    in_dd = False
    start_i = 0

    vals = dd.values
    dates = dd.index

    for i, d in enumerate(vals):
        if not in_dd and d < -threshold:
            in_dd = True
            start_i = i
        elif in_dd and d >= -threshold:
            seg = dd.iloc[start_i:i]
            trough_i = int(seg.values.argmin())
            episodes.append({
                "start": str(dates[start_i].date()),
                "trough": str(dates[start_i + trough_i].date()),
                "end": str(dates[i].date()),
                "depth": float(seg.min()),
                "duration_days": int(i - start_i),
                "recovery_days": int(i - (start_i + trough_i)),
                "recovered": True,
            })
            in_dd = False

    if in_dd:
        seg = dd.iloc[start_i:]
        trough_i = int(seg.values.argmin())
        episodes.append({
            "start": str(dates[start_i].date()),
            "trough": str(dates[start_i + trough_i].date()),
            "end": str(dates[-1].date()),
            "depth": float(seg.min()),
            "duration_days": int(len(dd) - start_i),
            "recovery_days": None,
            "recovered": False,
        })

    return episodes


# ---------------------------------------------------------------------------
# CDaR 95%: mean of worst 5% of daily drawdown values
# ---------------------------------------------------------------------------

def _cdar(dd_series: pd.Series, level: float = 0.95) -> float:
    """Conditional Drawdown at Risk at given confidence level.

    CDaR_alpha = E[ DD | DD <= VaR_alpha(DD) ]
    Since drawdowns are negative, we take the worst (most negative) tail.
    """
    dd_neg = dd_series[dd_series < 0].dropna()
    if len(dd_neg) == 0:
        return 0.0
    cutoff = float(np.percentile(dd_neg, (1 - level) * 100))
    tail = dd_neg[dd_neg <= cutoff]
    return float(tail.mean()) if len(tail) > 0 else cutoff


# ---------------------------------------------------------------------------
# Downside deviation (MAR = 0, annualised)
# ---------------------------------------------------------------------------

def _downside_deviation(weekly: pd.Series, mar: float = 0.0) -> float:
    """Annualised downside deviation with minimum acceptable return = MAR."""
    excess = weekly - mar
    below = excess[excess < 0]
    if len(below) == 0:
        return 0.0
    return float(np.sqrt((below ** 2).mean()) * np.sqrt(52))


# ---------------------------------------------------------------------------
# Worst-N weeks analysis
# ---------------------------------------------------------------------------

def _worst_n_weeks(returns: pd.Series, n: int = 5) -> pd.Series:
    """Return the n worst weeks (by magnitude) of a return series."""
    return returns.nsmallest(n)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(state) -> dict:
    weekly = state.weekly.dropna()
    weekly.index = pd.to_datetime(weekly.index)
    nav = state.daily_nav.dropna()
    nav.index = pd.to_datetime(nav.index)

    # ------------------------------------------------------------------
    # 1. Standard metric suite
    # ------------------------------------------------------------------
    metrics_raw = compute_strategy_metrics(weekly, rf_annual=0.05)

    # Surface the key tail-relevant metrics
    key_metrics = {
        "Sharpe Ratio": metrics_raw.get("Sharpe Ratio"),
        "Sortino Ratio": metrics_raw.get("Sortino Ratio"),
        "Calmar Ratio": metrics_raw.get("Calmar Ratio"),
        "Max Drawdown": metrics_raw.get("Max Drawdown"),
        "VaR 95% (weekly)": metrics_raw.get("VaR 95% (weekly)"),
        "VaR 99% (weekly)": metrics_raw.get("VaR 99% (weekly)"),
        "CVaR 95% (weekly)": metrics_raw.get("CVaR 95% (weekly)"),
        "CVaR 99% (weekly)": metrics_raw.get("CVaR 99% (weekly)"),
        "Skewness": metrics_raw.get("Skewness"),
        "Excess Kurtosis": metrics_raw.get("Excess Kurtosis"),
        "Tail Ratio": metrics_raw.get("Tail Ratio"),
        "Ulcer Index": metrics_raw.get("Ulcer Index"),
        "CAGR": metrics_raw.get("CAGR"),
        "Ann Vol": metrics_raw.get("Ann Vol"),
        "% Positive Weeks": metrics_raw.get("% Positive Weeks"),
        "Omega Ratio": metrics_raw.get("Omega Ratio"),
    }
    # Round for cleanliness
    metrics_out = {k: round(v, 6) if v is not None and np.isfinite(v) else v
                   for k, v in key_metrics.items()}

    # ------------------------------------------------------------------
    # 2. Full drawdown episode distribution from daily NAV
    # ------------------------------------------------------------------
    episodes = _find_episodes(nav, threshold=0.005)

    depths = [ep["depth"] for ep in episodes]
    durations = [ep["duration_days"] for ep in episodes]
    recovery_days = [ep["recovery_days"] for ep in episodes if ep["recovery_days"] is not None]

    # Worst 5 by depth
    sorted_eps = sorted(episodes, key=lambda x: x["depth"])
    worst5 = sorted_eps[:5]

    drawdown_summary = {
        "episode_count": len(episodes),
        "mean_depth": round(float(np.mean(depths)), 4) if depths else None,
        "median_depth": round(float(np.median(depths)), 4) if depths else None,
        "worst5": [
            {
                "depth": round(ep["depth"], 4),
                "start": ep["start"],
                "trough": ep["trough"],
                "end": ep["end"],
                "duration_days": ep["duration_days"],
                "recovery_days": ep["recovery_days"],
                "recovered": ep["recovered"],
            }
            for ep in worst5
        ],
        "mean_duration_days": round(float(np.mean(durations)), 1) if durations else None,
        "median_duration_days": round(float(np.median(durations)), 1) if durations else None,
        "mean_recovery_days": round(float(np.mean(recovery_days)), 1) if recovery_days else None,
        "median_recovery_days": round(float(np.median(recovery_days)), 1) if recovery_days else None,
        "open_episodes": sum(1 for ep in episodes if not ep["recovered"]),
    }

    # ------------------------------------------------------------------
    # 3. Conditional Drawdown at Risk (CDaR 95%) from daily DD series
    # ------------------------------------------------------------------
    dd_series = _daily_drawdown_series(nav)
    cdar_95 = _cdar(dd_series, level=0.95)

    # ------------------------------------------------------------------
    # 4. Downside deviation (MAR = 0)
    # ------------------------------------------------------------------
    dd_ann = _downside_deviation(weekly, mar=0.0)
    # Cross-check: Sortino from scratch
    cagr_val = metrics_raw.get("CAGR", float("nan"))
    sortino_check = float((cagr_val - 0.05) / max(dd_ann, 1e-10)) if dd_ann > 0 else float("nan")

    # ------------------------------------------------------------------
    # 5. Worst-N weeks analysis
    # ------------------------------------------------------------------
    # PRISM's own 5 worst weeks
    prism_worst5 = _worst_n_weeks(weekly, 5)
    own5_mean = float(prism_worst5.mean())
    own5_median = float(prism_worst5.median())

    # BTC weekly returns (resample returns_panel to W-SUN simple)
    btc_log = state.returns_panel["BTC"].dropna()
    btc_log.index = pd.to_datetime(btc_log.index)
    btc_weekly = to_weekly_simple(btc_log, rule=RULE).dropna()

    # BTC's 5 worst weeks
    btc_worst5_dates = btc_weekly.nsmallest(5).index

    # PRISM's return during BTC's worst 5 weeks
    common = weekly.index.intersection(btc_worst5_dates)
    prism_during_btc_worst = weekly.reindex(common)
    btc5_prism_mean = float(prism_during_btc_worst.mean()) if len(prism_during_btc_worst) > 0 else float("nan")
    btc5_btc_mean = float(btc_weekly.reindex(btc_worst5_dates).mean())

    worst_weeks = {
        "prism_own5_mean": round(own5_mean, 4),
        "prism_own5_median": round(own5_median, 4),
        "prism_own5_weeks": [
            {"date": str(d.date()), "return": round(float(v), 4)}
            for d, v in prism_worst5.items()
        ],
        "btc_worst5_mean_return": round(btc5_btc_mean, 4),
        "prism_return_during_btc_worst5_mean": round(btc5_prism_mean, 4),
        "interpretation": (
            "prism_return_during_btc_worst5_mean shows how PRISM behaves "
            "in BTC's worst crashes — negative but shallower than BTC indicates "
            "downside protection."
        ),
    }

    summary = {
        "sharpe": round(metrics_out.get("Sharpe Ratio", float("nan")), 3),
        "max_drawdown": round(metrics_out.get("Max Drawdown", float("nan")), 4),
        "cdar_95_daily": round(cdar_95, 4),
        "downside_deviation_ann": round(dd_ann, 4),
        "sortino_crosscheck": round(sortino_check, 3),
        "skewness": round(metrics_out.get("Skewness", float("nan")), 3),
        "excess_kurtosis": round(metrics_out.get("Excess Kurtosis", float("nan")), 3),
        "ulcer_index": round(metrics_out.get("Ulcer Index", float("nan")), 5),
        "tail_ratio": round(metrics_out.get("Tail Ratio", float("nan")), 3),
        "drawdown_episode_count": drawdown_summary["episode_count"],
        "note": (
            "CDaR 95% is the mean of the worst 5% of daily drawdown values "
            "(Rockafellar & Uryasev 2002). Drawdown episodes detected from daily NAV "
            "with 0.5% threshold."
        ),
    }

    return {
        "metrics": metrics_out,
        "drawdowns": drawdown_summary,
        "cdar_95_daily": round(cdar_95, 4),
        "downside_deviation_ann": round(dd_ann, 4),
        "worst_weeks": worst_weeks,
        "summary": summary,
    }


def print_table(out: dict) -> None:
    print()
    print("=" * 65)
    print("  TAIL RISK & DRAWDOWN ANALYSIS")
    print("=" * 65)

    print("\n  [Core Risk-Return Metrics]")
    m = out["metrics"]
    for k in [
        "Sharpe Ratio", "Sortino Ratio", "Calmar Ratio", "CAGR", "Ann Vol",
        "Max Drawdown", "VaR 95% (weekly)", "CVaR 95% (weekly)",
        "VaR 99% (weekly)", "CVaR 99% (weekly)",
        "Skewness", "Excess Kurtosis", "Tail Ratio", "Ulcer Index",
        "Omega Ratio", "% Positive Weeks",
    ]:
        v = m.get(k)
        if v is not None and np.isfinite(v):
            pct = k in ("CAGR", "Ann Vol", "Max Drawdown",
                        "VaR 95% (weekly)", "CVaR 95% (weekly)",
                        "VaR 99% (weekly)", "CVaR 99% (weekly)",
                        "% Positive Weeks")
            vs = f"{v:+.2%}" if pct else f"{v:.4f}"
            print(f"  {k:<34} {vs:>10}")

    print(f"\n  Downside Deviation (ann, MAR=0)     {out['downside_deviation_ann']:+.4f}")
    print(f"  CDaR 95% (daily drawdown)           {out['cdar_95_daily']:+.4f}")

    print("\n  [Drawdown Episodes (daily NAV, threshold 0.5%)]")
    dd = out["drawdowns"]
    print(f"  Total episodes:   {dd['episode_count']}")
    print(f"  Open (not yet recovered): {dd['open_episodes']}")
    print(f"  Mean depth:       {dd['mean_depth']:+.2%}")
    print(f"  Median depth:     {dd['median_depth']:+.2%}")
    print(f"  Mean duration:    {dd['mean_duration_days']:.0f} days")
    print(f"  Median duration:  {dd['median_duration_days']:.0f} days")
    print(f"  Mean recovery:    {dd['mean_recovery_days']:.0f} days" if dd['mean_recovery_days'] else "  Mean recovery:    N/A")

    print("\n  Top-5 Worst Drawdowns:")
    print(f"  {'Start':<12} {'Trough':<12} {'End':<12} {'Depth':>8} {'Dur(d)':>7} {'Rec(d)':>7}")
    print(f"  {'-'*12} {'-'*12} {'-'*12} {'-'*8} {'-'*7} {'-'*7}")
    for ep in dd["worst5"]:
        rec = str(ep["recovery_days"]) if ep["recovery_days"] is not None else "open"
        print(f"  {ep['start']:<12} {ep['trough']:<12} {ep['end']:<12} "
              f"{ep['depth']:>+8.2%} {ep['duration_days']:>7d} {rec:>7}")

    print("\n  [Worst-Week Analysis]")
    ww = out["worst_weeks"]
    print(f"  PRISM own 5 worst weeks  — mean: {ww['prism_own5_mean']:+.2%}")
    print(f"  BTC worst 5 weeks        — mean: {ww['btc_worst5_mean_return']:+.2%}")
    print(f"  PRISM during BTC's worst5— mean: {ww['prism_return_during_btc_worst5_mean']:+.2%}")
    print()


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.ERROR)

    state = load_state()
    result = run(state)
    print_table(result)

    out_path = OUT / "tail_risk.json"
    with open(out_path, "w") as fh:
        json.dump(result, fh, indent=2, default=str)
    print(f"  Wrote {out_path}")
