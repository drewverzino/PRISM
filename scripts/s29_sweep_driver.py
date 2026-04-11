"""S29 Sweep Driver — parameter sweep harness for v5 pipeline characterization.

Purpose
-------
Autoresearch Session 29 is a behavior-characterization study of the new v5
daily-iteration + CUSUM-cadence pipeline. This driver constructs the IS
FeatureStore once and calls `run_v4_pipeline` with different keyword
arguments, logging IS backtest metrics + CPCV/PBO per experiment.

This is deliberately SEPARATE from autoresearch/evaluate_portfolio.py which
writes to results_detail.jsonl and calls the wiki ingest — those harnesses
are for "real" autoresearch experiments that change the signal/validation
layer. S29 is a portfolio-layer parameter sweep and logs to
autoresearch/notes/session29_sweeps/ instead.

Usage
-----
    uv run python scripts/s29_sweep_driver.py --track baseline
    uv run python scripts/s29_sweep_driver.py --track t1     # CUSUM threshold
    uv run python scripts/s29_sweep_driver.py --track t2     # max_rebal_interval_days
    uv run python scripts/s29_sweep_driver.py --track t6     # rebal_threshold
    uv run python scripts/s29_sweep_driver.py --track t7     # base_vol_target
    uv run python scripts/s29_sweep_driver.py --track t3     # 2D grid
    uv run python scripts/s29_sweep_driver.py --track t4     # regime decomposition
    uv run python scripts/s29_sweep_driver.py --track t5     # max DD attribution
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DB_PATH, DEFAULT_SYMBOLS  # noqa: E402
from src.data.features import FeatureStore  # noqa: E402
from src.data.store import DataStore  # noqa: E402
from src.portfolio.pipeline_v4 import run_v4_pipeline, PipelineResult  # noqa: E402
from src.validation.cpcv import run_cpcv  # noqa: E402
from src.validation.pbo import compute_pbo  # noqa: E402

# Constants — match evaluate_portfolio.py exactly
IS_FRACTION = 0.80
PERIODS_PER_YEAR = 52.0

OUTPUT_DIR = PROJECT_ROOT / "autoresearch" / "notes" / "session29_sweeps"

# Hard stop thresholds (from session brief)
PBO_HARD_STOP = 0.85
CPCV_POS_HARD_STOP = 11.0 / 15.0   # 70% of paths


# ---------------------------------------------------------------------------
# Metric helpers (duplicated from evaluate_portfolio.py to keep this
# module self-contained and decoupled from the wiki-ingesting harness)
# ---------------------------------------------------------------------------

def _annualized_sharpe(r: np.ndarray) -> float:
    if len(r) < 2 or np.std(r) < 1e-10:
        return 0.0
    return float(np.mean(r) / np.std(r) * np.sqrt(PERIODS_PER_YEAR))


def _cagr(r: np.ndarray) -> float:
    if len(r) == 0:
        return 0.0
    n_years = len(r) / PERIODS_PER_YEAR
    cum = float(np.exp(np.sum(r)))
    if cum <= 0 or n_years <= 0:
        return 0.0
    return float(cum ** (1.0 / n_years) - 1.0)


def _max_drawdown(r: np.ndarray) -> float:
    if len(r) == 0:
        return 0.0
    cum = np.exp(np.cumsum(r))
    rm = np.maximum.accumulate(cum)
    dd = cum / rm - 1.0
    return float(np.min(dd))


def _realized_vol(r: np.ndarray) -> float:
    if len(r) < 2:
        return 0.0
    return float(np.std(r) * np.sqrt(PERIODS_PER_YEAR))


# ---------------------------------------------------------------------------
# FeatureStore setup — mirrors evaluate_portfolio.py exactly
# ---------------------------------------------------------------------------

def setup_feature_store(store: DataStore) -> tuple[FeatureStore, list[str], str, str]:
    """Construct the IS FeatureStore.

    Mirrors evaluate_portfolio.py: first 80% of BTC ohlcv_spot dates from
    2020-01-01 to 2030-01-01.
    """
    ohlcv = store.query("ohlcv_spot", symbol="BTC", start="2020-01-01", end="2030-01-01")
    if ohlcv.empty:
        raise RuntimeError("No OHLCV data found in database. Run data backfill first.")
    all_dates = sorted(ohlcv.index.unique())
    is_cutoff_idx = int(len(all_dates) * IS_FRACTION)
    is_start = (
        str(all_dates[0].date())
        if hasattr(all_dates[0], "date")
        else str(all_dates[0])
    )
    is_end = (
        str(all_dates[is_cutoff_idx].date())
        if hasattr(all_dates[is_cutoff_idx], "date")
        else str(all_dates[is_cutoff_idx])
    )
    fs = FeatureStore(store, DEFAULT_SYMBOLS, is_start, is_end)
    symbols = list(DEFAULT_SYMBOLS)
    return fs, symbols, is_start, is_end


# ---------------------------------------------------------------------------
# Core experiment runner
# ---------------------------------------------------------------------------

def run_experiment(
    fs: FeatureStore,
    symbols: list[str],
    label: str,
    capture_result: bool = False,
    **kwargs,
) -> tuple[dict, PipelineResult | None]:
    """Run one pipeline experiment and return (metrics_dict, result_or_None).

    Setting capture_result=True keeps the full PipelineResult in memory so
    the caller can inspect daily_nav, cusum_events, blended_posterior, etc.
    Tracks 4 and 5 need this; the pure-sweep tracks (1,2,3,6,7) don't.
    """
    t0 = time.time()
    result = run_v4_pipeline(fs, symbols, **kwargs)
    wr = result.weekly_returns
    rets = wr.values.astype(float)

    sharpe = _annualized_sharpe(rets)
    cagr = _cagr(rets)
    max_dd = _max_drawdown(rets)
    vol = _realized_vol(rets)
    calmar = cagr / abs(max_dd) if abs(max_dd) > 1e-9 else 0.0

    cpcv = run_cpcv(wr, cost_per_period=0.0)
    pbo_d = compute_pbo(cpcv["path_sharpes"])

    elapsed = time.time() - t0

    metrics = {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S"),
        "label": label,
        "config": {k: (v if not isinstance(v, (np.floating, np.integer)) else float(v)) for k, v in kwargs.items()},
        "sharpe": round(sharpe, 6),
        "cagr": round(cagr, 6),
        "max_dd": round(max_dd, 6),
        "realized_vol": round(vol, 6),
        "calmar": round(calmar, 6),
        "cpcv_mean_sharpe": round(float(cpcv["mean_sharpe"]), 6),
        "cpcv_pct_positive": round(float(cpcv["pass_rate"]), 4),
        "pbo": round(float(pbo_d["pbo"]), 4),
        "pbo_passed": bool(pbo_d["passed"]),
        "n_rebals": len(result.rebal_dates),
        "n_weeks": int(len(rets)),
        "elapsed_sec": round(elapsed, 2),
    }
    return metrics, (result if capture_result else None)


def check_hard_stops(metrics: dict) -> list[str]:
    """Return a list of hard-stop warning strings (empty if no stops tripped)."""
    warnings: list[str] = []
    if metrics["pbo"] > PBO_HARD_STOP:
        warnings.append(f"HARD_STOP_PBO_HIGH pbo={metrics['pbo']:.4f} > {PBO_HARD_STOP}")
    if metrics["cpcv_pct_positive"] < CPCV_POS_HARD_STOP:
        warnings.append(
            f"HARD_STOP_CPCV_LOW pct_positive={metrics['cpcv_pct_positive']:.4f} "
            f"< {CPCV_POS_HARD_STOP:.4f}"
        )
    return warnings


def log_experiment(output_path: Path, metrics: dict) -> None:
    """Append one metrics dict as a JSON line to output_path."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(metrics) + "\n")


def print_experiment(metrics: dict) -> None:
    """Human-readable one-line + config summary."""
    cfg = metrics["config"]
    cfg_str = " ".join(f"{k}={v}" for k, v in cfg.items()) or "(defaults)"
    print(
        f"[{metrics['label']:<32}] "
        f"Sharpe={metrics['sharpe']:.4f}  "
        f"CAGR={metrics['cagr']:+.4f}  "
        f"MaxDD={metrics['max_dd']:+.4f}  "
        f"Vol={metrics['realized_vol']:.4f}  "
        f"CPCV={metrics['cpcv_mean_sharpe']:.3f}/{int(metrics['cpcv_pct_positive']*15)}"
        f"  PBO={metrics['pbo']:.3f}  "
        f"nRebal={metrics['n_rebals']}  "
        f"({metrics['elapsed_sec']:.1f}s)"
    )
    if cfg:
        print(f"    cfg: {cfg_str}")
    warnings = check_hard_stops(metrics)
    for w in warnings:
        print(f"    WARNING: {w}")


# ---------------------------------------------------------------------------
# Track runners — each returns list of metrics dicts
# ---------------------------------------------------------------------------

def track_baseline(fs, symbols, output_path) -> list[dict]:
    """Sanity: reproduce v5 default baseline exactly."""
    print("=== Track: baseline (v5 default reproduction) ===")
    all_metrics: list[dict] = []
    metrics, _ = run_experiment(fs, symbols, "v5_default")
    print_experiment(metrics)
    log_experiment(output_path, metrics)
    all_metrics.append(metrics)
    # Also run the weekly-mode opt-out for cross-check
    metrics, _ = run_experiment(
        fs, symbols, "weekly_mode_fallback",
        enable_daily_mode=False, enable_risk_manager=False, enable_cusum_gating=False,
    )
    print_experiment(metrics)
    log_experiment(output_path, metrics)
    all_metrics.append(metrics)
    return all_metrics


def track_1(fs, symbols, output_path) -> list[dict]:
    """Track 1: CUSUM threshold sweep."""
    print("=== Track 1: CUSUM threshold sweep ===")
    all_metrics: list[dict] = []
    for thresh in [0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.10]:
        metrics, _ = run_experiment(
            fs, symbols, f"t1_cusum_{thresh:.2f}",
            cusum_threshold=thresh,
        )
        print_experiment(metrics)
        log_experiment(output_path, metrics)
        all_metrics.append(metrics)
    return all_metrics


def track_2(fs, symbols, output_path) -> list[dict]:
    """Track 2: max_rebal_interval_days sweep."""
    print("=== Track 2: max_rebal_interval_days sweep ===")
    all_metrics: list[dict] = []
    for days in [7, 10, 14, 21, 28, 42]:
        metrics, _ = run_experiment(
            fs, symbols, f"t2_maxrebal_{days}d",
            max_rebal_interval_days=days,
        )
        print_experiment(metrics)
        log_experiment(output_path, metrics)
        all_metrics.append(metrics)
    return all_metrics


def track_3(fs, symbols, output_path) -> list[dict]:
    """Track 3: 2D grid cusum_threshold x max_rebal_interval_days.

    Grid selection informed by Tracks 1 and 2 findings:
    - Track 1 ordering (best Sharpe + PBO): 0.08 > 0.06 > 0.04 > 0.10 > 0.07
    - Track 2 showed 14 is the PBO pessimum; 10 and 21 are substantially better
    - The default (0.05, 14) is specifically a local pessimum, so we want to
      test whether the good cusum_thresholds (0.04, 0.06, 0.08) stay good
      at other max_intervals, and whether 14 stays bad across cusum_thresholds.
    """
    print("=== Track 3: 2D grid cusum_threshold x max_rebal_interval_days ===")
    all_metrics: list[dict] = []
    cusum_thresholds = [0.04, 0.05, 0.06, 0.08]  # includes the default (0.05) as a reference
    max_intervals = [10, 14, 21]                  # the brief's suggestion
    for ct in cusum_thresholds:
        for mi in max_intervals:
            metrics, _ = run_experiment(
                fs, symbols, f"t3_cusum_{ct:.2f}_mi_{mi}d",
                cusum_threshold=ct, max_rebal_interval_days=mi,
            )
            print_experiment(metrics)
            log_experiment(output_path, metrics)
            all_metrics.append(metrics)
    return all_metrics


def track_6(fs, symbols, output_path) -> list[dict]:
    """Track 6: rebal_threshold sensitivity under daily mode."""
    print("=== Track 6: rebal_threshold sensitivity under daily mode ===")
    all_metrics: list[dict] = []
    for rt in [0.00, 0.01, 0.02, 0.03, 0.04]:
        metrics, _ = run_experiment(
            fs, symbols, f"t6_rebal_{rt:.2f}",
            rebal_threshold=rt,
        )
        print_experiment(metrics)
        log_experiment(output_path, metrics)
        all_metrics.append(metrics)
    return all_metrics


def track_7(fs, symbols, output_path) -> list[dict]:
    """Track 7: base_vol_target sensitivity (low priority)."""
    print("=== Track 7: base_vol_target sensitivity ===")
    all_metrics: list[dict] = []
    for bvt in [0.25, 0.30, 0.35, 0.40]:
        metrics, _ = run_experiment(
            fs, symbols, f"t7_bvt_{bvt:.2f}",
            base_vol_target=bvt,
        )
        print_experiment(metrics)
        log_experiment(output_path, metrics)
        all_metrics.append(metrics)
    return all_metrics


def track_4(fs, symbols, output_path) -> list[dict]:
    """Track 4: CUSUM event regime decomposition.

    Runs the v5 default pipeline, captures cusum_events and blended_posterior,
    tabulates {regime: event count, % of events} against {regime: % of time}
    to compute over/under-representation ratio.
    """
    print("=== Track 4: CUSUM event regime decomposition ===")
    metrics, result = run_experiment(
        fs, symbols, "t4_regime_decomp", capture_result=True,
    )
    print_experiment(metrics)
    log_experiment(output_path, metrics)

    assert result is not None
    assert result.cusum_events is not None
    assert result.blended_posterior is not None

    # Dominant regime by argmax of {p_trending, p_choppy, p_stress}
    bp = result.blended_posterior
    prob_cols = ["p_trending", "p_choppy", "p_stress"]
    dominant = bp[prob_cols].idxmax(axis=1).str.replace("p_", "")
    # Normalize the dominant index to a canonical tz-naive DatetimeIndex with
    # day-level precision so asof alignment below is robust against tz/time-of-day
    # mismatches between the regime state index (which comes from rule_states)
    # and the cusum events index (which comes from fs.log_returns('BTC')).
    dominant.index = pd.DatetimeIndex(pd.to_datetime(dominant.index)).tz_localize(None).normalize()
    dominant = dominant.sort_index()
    dominant = dominant[~dominant.index.duplicated(keep="last")]
    regime_time_counts = dominant.value_counts()
    total_days = int(len(dominant))
    time_share = (regime_time_counts / total_days).to_dict()

    # Align cusum_events with dominant regime index via asof (forward-fill).
    # Using reindex(method='ffill') means each event date picks up the most
    # recent regime state strictly on-or-before the event, which is the
    # causally correct alignment.
    cusum_events_raw = pd.DatetimeIndex(pd.to_datetime(result.cusum_events))
    cusum_events = cusum_events_raw.tz_localize(None).normalize().unique().sort_values()
    # Restrict to events that fall within [dominant.index.min(), dominant.index.max()]
    events_in_range = cusum_events[
        (cusum_events >= dominant.index.min())
        & (cusum_events <= dominant.index.max())
    ]
    event_regimes = dominant.reindex(events_in_range, method="ffill").dropna()
    event_counts = event_regimes.value_counts()
    total_events = int(len(event_regimes))
    event_share = (
        (event_counts / total_events).to_dict() if total_events > 0 else {}
    )
    events_in_post = pd.DatetimeIndex(event_regimes.index)

    # Over/under-representation ratio
    ratio = {}
    for r in ["trending", "choppy", "stress"]:
        t = time_share.get(r, 0.0)
        e = event_share.get(r, 0.0)
        ratio[r] = (e / t) if t > 1e-9 else None

    # Event magnitudes: BTC 5-day cumulative return centered at each event
    btc_rets = fs.log_returns("BTC", horizon=1).dropna()
    btc_5d_cum = btc_rets.rolling(5, min_periods=1).sum()
    event_mags: dict[str, float] = {}
    for r in ["trending", "choppy", "stress"]:
        evs = events_in_post[event_regimes == r]
        if len(evs) == 0:
            event_mags[r] = float("nan")
            continue
        vals = btc_5d_cum.reindex(evs).dropna().values
        event_mags[r] = float(np.mean(np.abs(vals))) if len(vals) else float("nan")

    decomp = {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S"),
        "label": "t4_regime_decomposition",
        "total_days": total_days,
        "total_events": total_events,
        "regime_time_share": {k: round(float(v), 4) for k, v in time_share.items()},
        "regime_event_share": {k: round(float(v), 4) for k, v in event_share.items()},
        "over_under_ratio": {k: (round(float(v), 3) if v is not None else None) for k, v in ratio.items()},
        "mean_abs_5d_cum_at_event": {k: round(v, 6) for k, v in event_mags.items()},
    }
    log_experiment(output_path, decomp)
    print("  regime_time_share   :", decomp["regime_time_share"])
    print("  regime_event_share  :", decomp["regime_event_share"])
    print("  over_under_ratio    :", decomp["over_under_ratio"])
    print("  mean_abs_5d_cum     :", decomp["mean_abs_5d_cum_at_event"])

    return [metrics, decomp]


def track_5(fs, symbols, output_path) -> list[dict]:
    """Track 5: Max DD attribution (daily CUSUM-off vs CUSUM-on divergence)."""
    print("=== Track 5: Max DD attribution (CUSUM off vs on) ===")
    # Run daily mode with CUSUM OFF (weekly fallback)
    m_off, r_off = run_experiment(
        fs, symbols, "t5_cusum_off", capture_result=True,
        enable_cusum_gating=False,
    )
    print_experiment(m_off)
    log_experiment(output_path, m_off)

    # Run daily mode with CUSUM ON (v5 default)
    m_on, r_on = run_experiment(
        fs, symbols, "t5_cusum_on", capture_result=True,
        enable_cusum_gating=True,
    )
    print_experiment(m_on)
    log_experiment(output_path, m_on)

    assert r_off is not None and r_on is not None
    assert r_off.daily_nav is not None and r_on.daily_nav is not None

    nav_off = r_off.daily_nav
    nav_on = r_on.daily_nav
    common = nav_off.index.intersection(nav_on.index)
    nav_off_a = nav_off.reindex(common)
    nav_on_a = nav_on.reindex(common)

    # Running drawdown for each
    def running_dd(nav: pd.Series) -> pd.Series:
        cum = nav / nav.iloc[0]
        peak = cum.cummax()
        return cum / peak - 1.0

    dd_off = running_dd(nav_off_a)
    dd_on = running_dd(nav_on_a)

    # Worst drawdown dates
    worst_off_idx = dd_off.idxmin()
    worst_on_idx = dd_on.idxmin()

    # Divergence: (cum_on - cum_off) / cum_off at each date
    cum_off = nav_off_a / nav_off_a.iloc[0]
    cum_on = nav_on_a / nav_on_a.iloc[0]
    divergence = cum_on - cum_off  # log-like difference in cumulative return

    # Top 5 divergence dates (largest magnitude either direction)
    top_div_idx = divergence.abs().sort_values(ascending=False).head(5).index

    attribution = {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S"),
        "label": "t5_max_dd_attribution",
        "max_dd_off": round(float(dd_off.min()), 6),
        "max_dd_on":  round(float(dd_on.min()), 6),
        "max_dd_off_date": str(worst_off_idx.date()) if hasattr(worst_off_idx, "date") else str(worst_off_idx),
        "max_dd_on_date":  str(worst_on_idx.date())  if hasattr(worst_on_idx, "date")  else str(worst_on_idx),
        "max_dd_delta": round(float(dd_on.min() - dd_off.min()), 6),
        "final_cum_off": round(float(cum_off.iloc[-1]), 6),
        "final_cum_on":  round(float(cum_on.iloc[-1]), 6),
        "final_divergence": round(float(divergence.iloc[-1]), 6),
        "top_divergence_dates": [
            {"date": str(idx.date()) if hasattr(idx, "date") else str(idx),
             "divergence": round(float(divergence.loc[idx]), 6),
             "cum_off": round(float(cum_off.loc[idx]), 6),
             "cum_on": round(float(cum_on.loc[idx]), 6)}
            for idx in top_div_idx
        ],
    }
    log_experiment(output_path, attribution)
    print(f"  Max DD off : {attribution['max_dd_off']:+.4f} on {attribution['max_dd_off_date']}")
    print(f"  Max DD on  : {attribution['max_dd_on']:+.4f} on {attribution['max_dd_on_date']}")
    print(f"  Delta      : {attribution['max_dd_delta']:+.4f}")
    print(f"  Final div  : {attribution['final_divergence']:+.4f}")
    print("  Top divergence dates:")
    for row in attribution["top_divergence_dates"]:
        print(f"    {row['date']}  div={row['divergence']:+.4f}  off={row['cum_off']:.4f}  on={row['cum_on']:.4f}")

    return [m_off, m_on, attribution]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

TRACK_FNS = {
    "baseline": track_baseline,
    "t1": track_1,
    "t2": track_2,
    "t3": track_3,
    "t4": track_4,
    "t5": track_5,
    "t6": track_6,
    "t7": track_7,
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--track", required=True, choices=list(TRACK_FNS), help="which track to run")
    args = ap.parse_args()

    print(f"=== S29 Sweep Driver | track={args.track} | {datetime.now(timezone.utc).isoformat()} ===")
    print("Setting up DataStore + FeatureStore...")
    store = DataStore(DB_PATH)
    try:
        fs, symbols, is_start, is_end = setup_feature_store(store)
        print(f"IS period: {is_start} to {is_end}")
        print(f"Symbols  : {symbols}")
        print()

        output_path = OUTPUT_DIR / f"sweep_{args.track}.jsonl"
        TRACK_FNS[args.track](fs, symbols, output_path)
        print()
        print(f"Results logged to {output_path}")
    finally:
        store.close()

    return 0


if __name__ == "__main__":
    sys.exit(main())
