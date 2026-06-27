"""PRISM Autoresearch — Tier 3 Portfolio Evaluation Harness.

Runs the full pipeline (signals -> regime -> portfolio construction -> risk)
on the in-sample data slice (first 80% of available dates, mirroring Tier 1
and Tier 2), computes IS backtest metrics, and runs CPCV/PBO validation.

This file is OFF-LIMITS to the autoresearch agent.  Modifications here
contaminate the experiment log.

Metrics
-------
1. Full IS Backtest:
   - Annualized Sharpe ratio
   - CAGR
   - Max drawdown
   - Realized (annualized) volatility
   - Calmar ratio = CAGR / |MaxDD|
2. CPCV Snapshot (N=6, k=2, purge=1, embargo=1):
   - % positive paths
   - Mean OOS Sharpe
3. PBO via CSCV (S=8):
   - PBO statistic
   - Pass/fail (threshold < 0.30)

Degradation flags (vs. previous Tier 3 run in results_detail.jsonl)
--------------------------------------------------------------------
SHARPE_DEGRADED  : Sharpe drops by > 0.15
PBO_DEGRADED     : PBO increases by > 0.10
DD_DEGRADED      : Max drawdown worsens by > 5 percentage points (abs)
CPCV_DEGRADED    : CPCV % positive paths drops by > 10 percentage points

Output block
------------
Machine-parseable block between
    --- AUTORESEARCH TIER3 ---
and
    --- END TIER3 ---
matching the stdout convention from evaluate.py and evaluate_robustness.py.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Project root on path (mirrors evaluate.py)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DB_PATH, DEFAULT_SYMBOLS  # noqa: E402
from src.data.features import FeatureStore  # noqa: E402
from src.data.store import DataStore  # noqa: E402
from src.portfolio.pipeline_v4 import run_v4_pipeline  # noqa: E402
from src.validation.cpcv import run_cpcv  # noqa: E402
from src.validation.pbo import compute_pbo  # noqa: E402

# ---------------------------------------------------------------------------
# Constants — DO NOT MODIFY
# ---------------------------------------------------------------------------
IS_FRACTION = 0.80   # first 80% of available data is in-sample
# NAV, cost, and rebalance cadence are now owned by src/portfolio/pipeline_v4.py
# as keyword arguments to run_v4_pipeline. Only PERIODS_PER_YEAR is kept here
# because it's used by the post-loop metric helpers (_annualized_sharpe, etc.).
PERIODS_PER_YEAR = 52.0     # weekly rebalance

# Degradation thresholds
SHARPE_DEGRADE_THRESH = 0.15
PBO_DEGRADE_THRESH = 0.10
DD_DEGRADE_THRESH = 0.05       # 5 percentage points (absolute)
CPCV_DEGRADE_THRESH = 0.10     # 10 percentage points (absolute, as fraction 0–1)

# Path to results_detail.jsonl (JSON-lines, one object per experiment)
RESULTS_DETAIL_PATH = Path(__file__).parent / "results_detail.jsonl"


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def _annualized_sharpe(returns: np.ndarray, periods_per_year: float = PERIODS_PER_YEAR) -> float:
    """Annualized Sharpe from a weekly return series."""
    if len(returns) < 2 or np.std(returns) < 1e-10:
        return 0.0
    return float(np.mean(returns) / np.std(returns) * np.sqrt(periods_per_year))


def _cagr(returns: np.ndarray, periods_per_year: float = PERIODS_PER_YEAR) -> float:
    """Compound annual growth rate from log-space weekly returns.

    Note: The pipeline produces log returns from ``fs.log_returns()``, so we
    can compute the cumulative product as ``exp(sum)``.  Weekly returns here
    are already aggregated over the holding period so we treat them as
    continuously-compounded returns.
    """
    if len(returns) == 0:
        return 0.0
    n_years = len(returns) / periods_per_year
    cum_return = float(np.exp(np.sum(returns)))
    if cum_return <= 0 or n_years <= 0:
        return 0.0
    return float(cum_return ** (1.0 / n_years) - 1.0)


def _max_drawdown(returns: np.ndarray) -> float:
    """Maximum drawdown (negative fraction, e.g. -0.30 for -30%)."""
    if len(returns) == 0:
        return 0.0
    cum = np.exp(np.cumsum(returns))
    running_max = np.maximum.accumulate(cum)
    dd = cum / running_max - 1.0
    return float(np.min(dd))


def _realized_vol(returns: np.ndarray, periods_per_year: float = PERIODS_PER_YEAR) -> float:
    """Annualized realized volatility."""
    if len(returns) < 2:
        return 0.0
    return float(np.std(returns) * np.sqrt(periods_per_year))


def _calmar(cagr: float, max_dd: float) -> float:
    """Calmar ratio = CAGR / |MaxDD|.  Returns 0.0 if MaxDD is negligible."""
    if abs(max_dd) < 1e-9:
        return 0.0
    return float(cagr / abs(max_dd))


def _annualized_sortino(returns: np.ndarray, mar: float = 0.0, periods_per_year: float = PERIODS_PER_YEAR) -> float:
    """Annualized Sortino (downside deviation relative to MAR=0)."""
    excess = returns - mar
    mean_excess = float(np.mean(excess))
    downside = excess[excess < 0]
    if len(downside) < 2:
        return 99.0 if mean_excess > 0 else -99.0
    downside_std = float(np.std(downside, ddof=1))
    if downside_std < 1e-10:
        return 99.0 if mean_excess > 0 else -99.0
    return mean_excess / downside_std * np.sqrt(periods_per_year)


def _portfolio_score(sharpe: float, sortino: float, calmar: float, cpcv_pct: float) -> float:
    """Geometric mean of (Sharpe, Sortino, Calmar) × CPCV fraction."""
    if sharpe <= 0 or sortino <= 0 or calmar <= 0:
        return 0.0
    risk_quality = (sharpe * sortino * calmar) ** (1.0 / 3.0)
    return risk_quality * cpcv_pct


def check_veto_gates(
    pbo: float,
    book_ics: dict,
    avg_corr: float,
    realized_vol: float,
    max_dd: float,
) -> list:
    """Check veto gates. Returns list of flag strings (empty = all pass)."""
    flags = []
    if pbo >= 0.30:
        flags.append(f"PBO_EXCEEDS_THRESHOLD (pbo={pbo:.3f}, threshold=0.30)")
    for name, ic in book_ics.items():
        if ic < 0:
            flags.append(f"NEGATIVE_BOOK_IC:{name} (ic={ic:.4f})")
    if avg_corr >= 0.20:
        flags.append(f"AVG_CORR_EXCEEDS_CAP (avg_corr={avg_corr:.3f}, cap=0.20)")
    if realized_vol < 0.08 or realized_vol > 0.22:
        flags.append(f"VOL_OUT_OF_RANGE (vol={realized_vol:.3f}, range=[0.08, 0.22])")
    if max_dd < -0.40:
        flags.append(f"MAX_DD_EXCEEDS_FLOOR (max_dd={max_dd:.3f}, floor=-0.40)")
    return flags


# ---------------------------------------------------------------------------
# Previous Tier 3 result reading
# ---------------------------------------------------------------------------

def _read_previous_tier3() -> dict | None:
    """Return the tier3 dict from the last results_detail.jsonl entry where
    tier3 is not null.  Returns None if no such entry exists."""
    if not RESULTS_DETAIL_PATH.exists():
        return None
    last: dict | None = None
    try:
        with RESULTS_DETAIL_PATH.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if obj.get("tier3") is not None:
                    last = obj["tier3"]
    except Exception:
        return None
    return last


# ---------------------------------------------------------------------------
# Core pipeline runner
# ---------------------------------------------------------------------------

def _run_pipeline(fs: FeatureStore, symbols: list[str], **kwargs) -> tuple[pd.Series, pd.Series | None]:
    """Run the full v4 pipeline and return (weekly_returns, daily_returns).

    Thin wrapper around src.portfolio.pipeline_v4.run_v4_pipeline. As of
    Phase 2 of the v5 pipeline refactor, evaluate_portfolio.py uses the
    same pipeline as cli.py, eliminating the previous three-way divergence.

    Extra ``**kwargs`` (e.g. cost_model, cost_nav, participation_cap) are
    forwarded verbatim to run_v4_pipeline; with no kwargs this is the
    bit-exact flat/golden path.
    """
    result = run_v4_pipeline(fs, symbols, **kwargs)
    return result.weekly_returns, result.daily_returns


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------

def evaluate_portfolio() -> None:
    """Run Tier 3 portfolio evaluation and print results to stdout."""
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")

    store = DataStore(DB_PATH)
    try:
        # --- Determine IS date range (mirrors evaluate.py exactly: first 80%) ---
        ohlcv = store.query(
            "ohlcv_spot", symbol="BTC", start="2020-01-01", end="2030-01-01"
        )
        if ohlcv.empty:
            print("--- AUTORESEARCH TIER3 ---")
            print(f"timestamp: {timestamp}")
            print("ERROR: No OHLCV data found in database. Run data backfill first.")
            print("--- END TIER3 ---")
            return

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

        # --- Run the full pipeline ---
        weekly_rets, daily_rets = _run_pipeline(fs, symbols)

    finally:
        store.close()

    rets_arr = weekly_rets.values.astype(float)
    n_weeks = len(rets_arr)

    # --- IS backtest metrics ---
    sharpe = _annualized_sharpe(rets_arr)
    cagr_val = _cagr(rets_arr)
    max_dd = _max_drawdown(rets_arr)
    vol = _realized_vol(rets_arr)
    calmar = _calmar(cagr_val, max_dd)

    # --- CPCV snapshot (costs already deducted in pipeline) ---
    cpcv_result = run_cpcv(weekly_rets, cost_per_period=0.0)
    cpcv_pct_positive = cpcv_result["pass_rate"]
    cpcv_mean_sharpe = cpcv_result["mean_sharpe"]

    # --- PBO ---
    pbo_result = compute_pbo(cpcv_result["path_sharpes"])
    pbo_val = pbo_result["pbo"]
    pbo_passed = pbo_result["passed"]

    # --- Daily CPCV + PBO (S32: higher statistical power, 5x more obs) ---
    daily_cpcv_mean = float("nan")
    daily_cpcv_pct_pos = float("nan")
    daily_pbo_val = float("nan")
    if daily_rets is not None and len(daily_rets) > 100:
        daily_cpcv_result = run_cpcv(
            daily_rets, purge=5, embargo=10, periods_per_year=252.0,
        )
        daily_cpcv_mean = daily_cpcv_result["mean_sharpe"]
        daily_cpcv_pct_pos = daily_cpcv_result["pass_rate"]
        daily_pbo_result = compute_pbo(daily_cpcv_result["path_sharpes"])
        daily_pbo_val = daily_pbo_result["pbo"]

    # --- Sortino + Portfolio Score ---
    sortino = _annualized_sortino(rets_arr)
    portfolio_score = _portfolio_score(sharpe, sortino, calmar, cpcv_result["pass_rate"])

    # --- Degradation comparison vs previous Tier 3 ---
    prev = _read_previous_tier3()
    if prev is not None:
        prev_sharpe = float(prev.get("sharpe", sharpe))
        prev_pbo = float(prev.get("pbo", pbo_val))
        prev_dd = float(prev.get("max_dd", max_dd))
        prev_cpcv = float(prev.get("cpcv_pct_positive", cpcv_pct_positive))

        sharpe_delta = sharpe - prev_sharpe
        pbo_delta = pbo_val - prev_pbo
        dd_delta = max_dd - prev_dd          # more negative = worse (worsens)
        cpcv_delta = cpcv_pct_positive - prev_cpcv
    else:
        prev_sharpe = prev_pbo = prev_dd = prev_cpcv = None
        sharpe_delta = pbo_delta = dd_delta = cpcv_delta = 0.0

    # --- Degradation flags ---
    flags: list[str] = []

    if prev is not None:
        # Sharpe dropped by more than threshold
        if sharpe_delta < -SHARPE_DEGRADE_THRESH:
            flags.append(
                f"SHARPE_DEGRADED:{sharpe_delta:+.4f} (threshold -0.15)"
            )
        # PBO increased by more than threshold (worse)
        if pbo_delta > PBO_DEGRADE_THRESH:
            flags.append(
                f"PBO_DEGRADED:{pbo_delta:+.4f} (threshold +0.10)"
            )
        # Max drawdown worsened (more negative) by > 5 pp
        if dd_delta < -DD_DEGRADE_THRESH:
            flags.append(
                f"DD_DEGRADED:{dd_delta:+.4f} (threshold -0.05)"
            )
        # CPCV % positive paths dropped by > 10 pp
        if cpcv_delta < -CPCV_DEGRADE_THRESH:
            flags.append(
                f"CPCV_DEGRADED:{cpcv_delta:+.4f} (threshold -0.10)"
            )

    # Overfitting red flags (independent of previous)
    if sharpe > 4.0:
        flags.append(f"SUSPICIOUS_SHARPE:{sharpe:.4f} (>4.0)")
    if abs(max_dd) < 0.05 and n_weeks >= 50:
        flags.append(f"SUSPICIOUS_LOW_DD:{max_dd:.4f} (|dd|<0.05 with {n_weeks} weeks)")

    if not pbo_passed:
        flags.append(f"PBO_FAILED:{pbo_val:.4f} (>= 0.30)")

    flag_str = "; ".join(flags) if flags else "NONE"

    # --- Benchmark comparison (diagnostic) ---
    try:
        from src.validation.benchmarks import (
            load_btc_benchmark,
            load_spy_benchmark,
            compute_full_benchmark_report,
        )

        wr_idx = pd.to_datetime(weekly_rets.index)
        last_boundary = wr_idx[-1] + pd.Timedelta(days=7)
        rebal_fenceposts = wr_idx.append(pd.DatetimeIndex([last_boundary]))

        btc_bench = load_btc_benchmark(rebal_fenceposts, DB_PATH)
        spy_bench = load_spy_benchmark(rebal_fenceposts)
        bench_report = compute_full_benchmark_report(weekly_rets, btc_bench, spy_bench)

        prism_bench = bench_report.get("PRISM", {})
        btc_bench_m = bench_report.get("BTC B&H", {})
        spy_bench_m = bench_report.get("SPY B&H", {})
    except Exception:
        prism_bench = btc_bench_m = spy_bench_m = {}

    # --- Emit output block ---
    print("--- AUTORESEARCH TIER3 ---")
    print(f"timestamp: {timestamp}")
    print(f"is_period: {is_start} to {is_end}")
    print(f"sharpe: {sharpe:.6f}")
    print(f"cagr: {cagr_val:.6f}")
    print(f"max_dd: {max_dd:.6f}")
    print(f"realized_vol: {vol:.6f}")
    print(f"calmar: {calmar:.6f}")
    print(f"sortino: {sortino:.6f}")
    print(f"portfolio_score: {portfolio_score:.6f}")
    print(f"n_weeks: {n_weeks}")
    print(f"cpcv_pct_positive: {cpcv_pct_positive:.4f}")
    print(f"cpcv_mean_sharpe: {cpcv_mean_sharpe:.6f}")
    print(f"pbo: {pbo_val:.6f}")
    print(f"pbo_passed: {pbo_passed}")
    print(f"daily_cpcv_mean_sharpe: {daily_cpcv_mean:.6f}")
    print(f"daily_cpcv_pct_positive: {daily_cpcv_pct_pos:.4f}" if np.isfinite(daily_cpcv_pct_pos) else "daily_cpcv_pct_positive: N/A")
    print(f"daily_pbo: {daily_pbo_val:.6f}" if np.isfinite(daily_pbo_val) else "daily_pbo: N/A")
    if prev is not None:
        print(f"vs_prev_sharpe_delta: {sharpe_delta:+.4f}")
        print(f"vs_prev_pbo_delta: {pbo_delta:+.4f}")
        print(f"vs_prev_dd_delta: {dd_delta:+.4f}")
        print(f"vs_prev_cpcv_delta: {cpcv_delta:+.4f}")
    else:
        print("vs_prev_sharpe_delta: N/A (no previous Tier 3)")
        print("vs_prev_pbo_delta: N/A (no previous Tier 3)")
        print("vs_prev_dd_delta: N/A (no previous Tier 3)")
        print("vs_prev_cpcv_delta: N/A (no previous Tier 3)")
    print(f"flags: {flag_str}")
    # Benchmark metrics (diagnostic, not gated)
    def _bg(d, k):
        v = d.get(k, float("nan"))
        return f"{v:.6f}" if isinstance(v, float) and np.isfinite(v) else "N/A"

    print(f"btc_sharpe: {_bg(btc_bench_m, 'Sharpe Ratio')}")
    print(f"spy_sharpe: {_bg(spy_bench_m, 'Sharpe Ratio')}")
    print(f"alpha_vs_btc: {_bg(prism_bench, 'Jensen Alpha vs BTC (ann)')}")
    print(f"alpha_vs_spy: {_bg(prism_bench, 'Jensen Alpha vs SPY (ann)')}")
    print(f"ir_vs_btc: {_bg(prism_bench, 'IR vs BTC')}")
    print(f"ir_vs_spy: {_bg(prism_bench, 'IR vs SPY')}")
    print(f"beta_to_btc: {_bg(prism_bench, 'Beta to BTC')}")
    print(f"beta_to_spy: {_bg(prism_bench, 'Beta to SPY')}")
    print(f"up_capture_btc: {_bg(prism_bench, 'Up Capture vs BTC')}")
    print(f"down_capture_btc: {_bg(prism_bench, 'Down Capture vs BTC')}")
    print(f"up_capture_spy: {_bg(prism_bench, 'Up Capture vs SPY')}")
    print(f"down_capture_spy: {_bg(prism_bench, 'Down Capture vs SPY')}")
    print("--- END TIER3 ---")

    # Wiki ingest — update session and signal pages after each autoresearch session
    try:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from src.wiki.ingest import ingest
        ingest(source="experiments")
    except Exception as _wiki_exc:
        print(f"[wiki] ingest skipped: {_wiki_exc}", file=sys.stderr)


if __name__ == "__main__":
    evaluate_portfolio()
