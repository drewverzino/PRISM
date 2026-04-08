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
from scipy.stats import spearmanr

# ---------------------------------------------------------------------------
# Project root on path (mirrors evaluate.py)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DB_PATH, DEFAULT_SYMBOLS  # noqa: E402
from src.data.features import FeatureStore  # noqa: E402
from src.data.store import DataStore  # noqa: E402
from src.portfolio.combiner import compute_net_forecast_v4  # noqa: E402
from src.portfolio.constructor import (  # noqa: E402
    apply_granularity_filter,
    compute_target_weights,
)
from src.portfolio.conviction import compute_conviction  # noqa: E402
from src.regime.blender import RegimeBlender  # noqa: E402
from src.regime.bocpd import compute_bocpd  # noqa: E402
from src.regime.hmm import RegimeHMM, build_hmm_features  # noqa: E402
from src.regime.rule_based import RuleBasedClassifier  # noqa: E402
from src.signals.books.ct import CTBook  # noqa: E402
from src.signals.books.fc import FCBook  # noqa: E402
from src.signals.books.tf import TFBook  # noqa: E402
from src.signals.ic_weighting import compute_book_weights  # noqa: E402
from src.validation.cpcv import run_cpcv  # noqa: E402
from src.validation.pbo import compute_pbo  # noqa: E402

# ---------------------------------------------------------------------------
# Constants — DO NOT MODIFY
# ---------------------------------------------------------------------------
IS_FRACTION = 0.80   # first 80% of available data is in-sample
NAV = 20_000         # portfolio NAV used for granularity filter
COST_PER_TURNOVER = 0.0012  # 12 bps round-trip (applied to half-turnover each rebal)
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


# v4 book IC horizons (spec Section 12)
_BOOK_IC_HORIZONS: dict[str, int] = {"tf": 5, "ct": 21, "fc": 7}


def _full_period_ic(
    scores: pd.DataFrame,
    close_panel: pd.DataFrame,
    horizon: int,
) -> float:
    """Full-period mean Spearman IC (mirrors evaluate.py's _compute_book_ic)."""
    fwd_ret = close_panel.pct_change(horizon).shift(-horizon)
    ics: list[float] = []
    for sym in scores.columns:
        if sym not in fwd_ret.columns:
            continue
        sig = scores[sym].dropna()
        fwd = fwd_ret[sym].reindex(sig.index).dropna()
        common = sig.index.intersection(fwd.index)
        if len(common) < 30:
            continue
        rho, _ = spearmanr(sig.loc[common], fwd.loc[common])
        if not np.isnan(rho):
            ics.append(rho)
    return float(np.mean(ics)) if ics else 0.0


# ---------------------------------------------------------------------------
# Core pipeline runner (mirrors _run_pipeline in cli.py exactly)
# ---------------------------------------------------------------------------

def _run_pipeline(fs: FeatureStore, symbols: list[str]) -> pd.Series:
    """Run the full signal -> regime -> portfolio pipeline.

    Parameters
    ----------
    fs:
        FeatureStore pre-configured for the IS date range.
    symbols:
        Universe of symbols.

    Returns
    -------
    pd.Series
        Weekly portfolio log-returns (net of 12 bps round-trip cost),
        indexed by rebalance dates.
    """
    # --- 1. Book scores (v4: TF, CT, FC) ---
    book_scores = {
        "tf": TFBook().compute(fs),
        "ct": CTBook().compute(fs),
        "fc": FCBook().compute(fs),
    }

    # --- 2. Regime: rule-based + HMM + blend_v4 ---
    rule_states = RuleBasedClassifier().compute(fs)
    features = build_hmm_features(fs)
    _, hmm_post = RegimeHMM(n_restarts=5).fit_predict(features)
    blended_posterior = RegimeBlender().blend_v4(
        rule_states, hmm_post.reindex(rule_states.index)
    )

    # --- 3. IC book weights (full-period aggregate IC → JS shrinkage) ---
    close_panel = fs.price_panel()
    per_book_ic = {
        b: _full_period_ic(book_scores[b], close_panel, horizon=_BOOK_IC_HORIZONS[b])
        for b in ("tf", "ct", "fc")
    }
    ic_book_weights = compute_book_weights(per_book_ic)

    # --- 4. BOCPD changepoint posterior ---
    btc_returns = fs.log_returns("BTC", 1)
    bocpd_pi_t = compute_bocpd(btc_returns, hazard_lambda=1.0 / 252)

    # --- 5. Net forecast + conviction (v4) ---
    net_forecast = compute_net_forecast_v4(
        book_scores,
        blended_posterior,
        bocpd_pi_t=bocpd_pi_t,
        ic_book_weights=ic_book_weights,
    )
    conviction = compute_conviction(net_forecast, blended_posterior, fs)

    # --- 5. Weekly rebalance loop ---
    dates = net_forecast.index[100:]   # skip 100-bar burn-in
    rebal_dates = dates[::7]

    returns_panel = pd.DataFrame(
        {sym: fs.log_returns(sym, 1) for sym in symbols}
    )

    weekly_rets: list[float] = []
    prev_weights: dict | None = None

    for i, dt in enumerate(rebal_dates[:-1]):
        next_dt = rebal_dates[i + 1]

        forecasts_t = net_forecast.loc[dt]
        conviction_t = conviction.loc[dt]

        vol_t = pd.Series({
            sym: (
                fs.parkinson_vol(sym, 21).reindex([dt]).iloc[0]
                if dt in fs.parkinson_vol(sym, 21).index
                else 0.5
            )
            for sym in symbols
        })

        exposure = (
            blended_posterior.loc[dt, "exposure_scalar"]
            if dt in blended_posterior.index
            else 0.7
        )

        # Rolling 30-bar average pairwise correlation for diversification adj.
        dt_idx = returns_panel.index.searchsorted(dt)
        if dt_idx >= 30:
            tail = (
                returns_panel.iloc[dt_idx - 30: dt_idx]
                .dropna(axis=1, how="all")
                .dropna()
            )
            if tail.shape[1] >= 2:
                corr_matrix = tail.corr().values.copy()
                np.fill_diagonal(corr_matrix, 0)
                nn = corr_matrix.shape[0]
                avg_corr = (
                    corr_matrix.sum() / (nn * (nn - 1)) if nn > 1 else 0.5
                )
            else:
                avg_corr = 0.5
        else:
            avg_corr = 0.5

        target_weights = compute_target_weights(
            forecasts_t,
            conviction_t,
            vol_t,
            nav=NAV,
            exposure_scalar=exposure,
            avg_correlation=avg_corr,
        )
        target_weights = apply_granularity_filter(target_weights, NAV)

        # Adaptive rebalance: skip if no asset weight changes by >= 2%.
        rebal_threshold = 0.02
        if prev_weights is not None:
            max_delta = max(
                abs(target_weights.get(sym, 0) - prev_weights.get(sym, 0))
                for sym in symbols
            )
            if max_delta < rebal_threshold:
                actual_weights = prev_weights
                cost = 0.0
            else:
                actual_weights = target_weights
                turnover = sum(
                    abs(actual_weights.get(sym, 0) - prev_weights.get(sym, 0))
                    for sym in symbols
                ) / 2
                cost = turnover * COST_PER_TURNOVER
        else:
            actual_weights = target_weights
            turnover = sum(abs(v) for v in actual_weights.values()) / 2
            cost = turnover * COST_PER_TURNOVER

        period_mask = (
            (returns_panel.index > dt) & (returns_panel.index <= next_dt)
        )
        period_rets = returns_panel.loc[period_mask]
        if period_rets.empty:
            weekly_rets.append(0.0)
            prev_weights = actual_weights
            continue

        period_total = period_rets.sum()
        port_ret = sum(
            actual_weights.get(sym, 0) * period_total.get(sym, 0) for sym in symbols
        )
        weekly_rets.append(port_ret - cost)
        prev_weights = actual_weights

    return pd.Series(weekly_rets, index=rebal_dates[:-1], name="portfolio_return")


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
        weekly_rets = _run_pipeline(fs, symbols)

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
