"""
PRISM Extended Period -- Comprehensive Validation Suite
========================================================
Runs EVERY available validation test on the extended 321-week dataset
(2019-11 start) to assess overfitting risk and generalization power.

Tests run:
  1. CPCV (N=6, k=2, embargo=2)
  2. PBO (CSCV S=8)
  3. DSR (Deflated Sharpe Ratio, 1 trial)
  4. Regime Stability (2x2 grid)
  5. Bootstrap CI (stationary block, 10K reps)
  6. Walk-Forward OOS (expanding window, 13-week folds)
  7. Monte Carlo Simulation (5000 block bootstrap paths)
  8. Permutation Test (5000 shuffles, path-dependent metrics)
  9. Structural Break Tests (CUSUM + Chow sup-F)
  10. Rolling Sharpe Analysis (26w + 52w windows)
  11. Sub-Period Stability (halves, thirds, quarters)
  12. Seasonality Analysis (monthly + quarterly KW tests)
  13. Performance Decay Regression
  14. BTC Buy-and-Hold Benchmark (fractional)
  15. SPY Buy-and-Hold Benchmark (fractional shares)

All results saved to analysis/extended_validation/.
"""
from __future__ import annotations

import json
import sys
import os
import warnings
import time
from datetime import date, timedelta
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

from src.config import DEFAULT_SYMBOLS, DB_PATH
from src.data.store import DataStore
from src.data.features import FeatureStore
from src.cli import _run_pipeline

# Validation modules
from src.validation.cpcv import run_cpcv
from src.validation.pbo import compute_pbo
from src.validation.dsr import deflated_sharpe_ratio
from src.validation.regime_stability import regime_stability_test
from src.validation.bootstrap_ci import sharpe_bootstrap_ci

OUTPUT_DIR = Path(__file__).parent
OUTPUT_DIR.mkdir(exist_ok=True)

SYMBOLS = list(DEFAULT_SYMBOLS)
NAV = 20_000.0
EXTENDED_START = "2019-11-01"
END_DATE = date.today().isoformat()
PERIODS_PER_YEAR = 52.0

# ============================================================================
# METRIC HELPERS
# ============================================================================

def ann_sharpe(r, ppy=52):
    if len(r) < 2: return 0.0
    s = np.std(r, ddof=1)
    return 0.0 if s < 1e-10 else float(np.mean(r) / s * ppy**0.5)

def ann_sortino(r, ppy=52):
    down = r[r < 0]
    if len(down) == 0: return float("inf")
    ds = np.std(down, ddof=1)
    return 0.0 if ds < 1e-10 else float(np.mean(r) / ds * ppy**0.5)

def max_dd(eq):
    hwm = np.maximum.accumulate(eq)
    return float(((eq - hwm) / hwm).min())

def cagr_fn(eq, n, ppy=52):
    return (eq[-1] / eq[0]) ** (ppy / max(n, 1)) - 1

def calmar_fn(c, d):
    return c / abs(d) if abs(d) > 1e-9 else float("inf")

def build_equity(rets, nav0=NAV):
    nav = nav0
    navs = [nav]
    for r in rets:
        nav *= (1 + r)
        navs.append(nav)
    return np.array(navs)


# ============================================================================
# BENCHMARK HELPERS
# ============================================================================

def compute_benchmark_bnh(log_rets: pd.Series, rebal_dates, nav0=NAV):
    """Fractional buy-and-hold benchmark from daily log returns."""
    idx = pd.to_datetime(log_rets.index)
    log_rets = log_rets.copy()
    log_rets.index = idx
    navs = [nav0]
    for i, dt in enumerate(rebal_dates[:-1]):
        nxt = rebal_dates[i + 1]
        mask = (log_rets.index > dt) & (log_rets.index <= nxt)
        r = float(log_rets.loc[mask].sum())
        navs.append(navs[-1] * np.exp(r))
    return pd.Series(navs, index=rebal_dates[:len(navs)])


def fetch_spy_returns(start, end):
    """Fetch SPY daily log returns via yfinance (fractional shares)."""
    import yfinance as yf
    spy = yf.download("SPY", start=start, end=end, progress=False, auto_adjust=True)
    if spy.empty:
        return pd.Series(dtype=float)
    close = spy["Close"]
    if hasattr(close, "columns"):
        close = close.iloc[:, 0]
    log_rets = np.log(close / close.shift(1)).dropna()
    log_rets.index = log_rets.index.strftime("%Y-%m-%d")
    return log_rets


# ============================================================================
# WALK-FORWARD OOS (expanding window)
# ============================================================================

def walk_forward_oos(rets, n_folds=7, min_train_weeks=52, embargo_weeks=2):
    """Expanding-window walk-forward with embargo."""
    n = len(rets)
    fold_size = max(13, (n - min_train_weeks - embargo_weeks) // n_folds)
    results = []
    for fold_idx in range(n_folds):
        test_start = min_train_weeks + fold_idx * fold_size
        test_end = min(test_start + fold_size, n)
        if test_end > n:
            break
        train_rets = rets.iloc[:test_start - embargo_weeks]
        test_rets = rets.iloc[test_start:test_end]
        if len(train_rets) < 26 or len(test_rets) < 4:
            continue
        is_sharpe = ann_sharpe(train_rets.values)
        oos_sharpe = ann_sharpe(test_rets.values)
        oos_ret = float(np.prod(1 + test_rets.values) - 1)
        results.append({
            "fold": fold_idx + 1,
            "train_weeks": len(train_rets),
            "test_weeks": len(test_rets),
            "test_start": str(test_rets.index[0]),
            "test_end": str(test_rets.index[-1]),
            "is_sharpe": is_sharpe,
            "oos_sharpe": oos_sharpe,
            "oos_return": oos_ret,
            "degradation": oos_sharpe / is_sharpe if is_sharpe > 0.01 else float("nan"),
        })
    return results


# ============================================================================
# MONTE CARLO (block bootstrap)
# ============================================================================

def run_block_bootstrap(returns, n_sims=5000, block_length=6, seed=42):
    """Stationary block bootstrap (Politis-Romano)."""
    rng = np.random.default_rng(seed)
    n = len(returns)
    paths = np.empty((n_sims, n))
    p = 1.0 / block_length
    for s in range(n_sims):
        idx = 0
        col = 0
        while col < n:
            idx = rng.integers(0, n)
            while col < n:
                paths[s, col] = returns[idx]
                col += 1
                if rng.random() < p:
                    break
                idx = (idx + 1) % n
    return paths


def compute_mc_metrics(paths):
    """Vectorized metrics for all bootstrap paths."""
    n_sims, n = paths.shape
    years = n / PERIODS_PER_YEAR
    equity = np.cumprod(1.0 + paths, axis=1)
    final_eq = equity[:, -1]
    cagr = np.maximum(final_eq, 1e-10) ** (1.0 / max(years, 1e-6)) - 1.0
    means = paths.mean(axis=1)
    stds = np.maximum(paths.std(axis=1, ddof=1), 1e-10)
    sharpe = means / stds * np.sqrt(PERIODS_PER_YEAR)
    hwm = np.maximum.accumulate(equity, axis=1)
    dd = equity / hwm - 1.0
    max_dd = dd.min(axis=1)
    abs_dd = np.maximum(np.abs(max_dd), 1e-6)
    calmar = cagr / abs_dd
    neg_paths = np.where(paths < 0, paths, 0.0)
    down_std = np.sqrt(np.maximum(np.mean(neg_paths**2, axis=1), 1e-20))
    sortino = means / down_std * np.sqrt(PERIODS_PER_YEAR)
    return pd.DataFrame({
        "sharpe": sharpe, "cagr": cagr, "max_drawdown": max_dd,
        "calmar": calmar, "sortino": sortino,
    })


# ============================================================================
# PERMUTATION TEST
# ============================================================================

def run_permutation_test(rets, n_perms=5000, seed=42):
    """Permutation test for path-dependent metrics (Calmar, MaxDD)."""
    rng = np.random.default_rng(seed)
    r = rets.values
    n = len(r)

    # Observed metrics
    obs_eq = np.cumprod(1 + r)
    obs_hwm = np.maximum.accumulate(obs_eq)
    obs_dd = float((obs_eq / obs_hwm - 1).min())
    obs_cagr = cagr_fn(np.insert(obs_eq, 0, 1.0), n)
    obs_calmar = calmar_fn(obs_cagr, obs_dd)
    obs_sharpe = ann_sharpe(r)

    # Parametric t-test (Sharpe invariant to shuffle)
    t_stat, t_pval = sp_stats.ttest_1samp(r, 0.0)
    t_pval_one = t_pval / 2 if t_stat > 0 else 1 - t_pval / 2

    # Permutation for path-dependent metrics
    perm_calmar = np.empty(n_perms)
    perm_maxdd = np.empty(n_perms)
    for i in range(n_perms):
        perm = rng.permutation(r)
        eq = np.cumprod(1 + perm)
        hwm = np.maximum.accumulate(eq)
        dd = float((eq / hwm - 1).min())
        c = cagr_fn(np.insert(eq, 0, 1.0), n)
        perm_calmar[i] = calmar_fn(c, dd)
        perm_maxdd[i] = dd

    calmar_pval = float(np.mean(perm_calmar >= obs_calmar))
    maxdd_pval = float(np.mean(perm_maxdd >= obs_dd))  # less negative = "better"

    return {
        "obs_sharpe": obs_sharpe,
        "obs_calmar": obs_calmar,
        "obs_maxdd": obs_dd,
        "t_stat": float(t_stat),
        "t_pval_one": float(t_pval_one),
        "calmar_pval": calmar_pval,
        "maxdd_pval": maxdd_pval,
        "perm_calmar_median": float(np.median(perm_calmar)),
        "perm_maxdd_median": float(np.median(perm_maxdd)),
        "n_perms": n_perms,
    }


# ============================================================================
# STRUCTURAL BREAK TESTS
# ============================================================================

def cusum_test(rets):
    """Brown-Durbin-Evans CUSUM test for structural breaks in mean."""
    r = rets.values
    n = len(r)
    mu = r.mean()
    sigma = r.std(ddof=1)
    if sigma < 1e-10:
        return {"max_stat": 0.0, "critical_5pct": 1.36, "passed": True}
    cumsum = np.cumsum(r - mu) / (sigma * n**0.5)
    max_stat = float(np.max(np.abs(cumsum)))
    # 5% critical value for CUSUM test (asymptotic)
    critical = 1.36
    return {
        "max_stat": max_stat,
        "critical_5pct": critical,
        "passed": max_stat < critical,
    }

def chow_supf_test(rets, min_frac=0.15):
    """Andrews (1993) sup-Wald / sup-F test for unknown breakpoint."""
    r = rets.values
    n = len(r)
    start = int(n * min_frac)
    end = int(n * (1 - min_frac))
    if end <= start + 5:
        return {"sup_f": 0.0, "critical_5pct": 8.68, "passed": True}

    f_stats = []
    for bp in range(start, end):
        r1, r2 = r[:bp], r[bp:]
        n1, n2 = len(r1), len(r2)
        if n1 < 5 or n2 < 5:
            continue
        m1, m2 = r1.mean(), r2.mean()
        m_all = r.mean()
        ssr_pooled = np.sum((r - m_all)**2)
        ssr_split = np.sum((r1 - m1)**2) + np.sum((r2 - m2)**2)
        if ssr_split < 1e-15:
            continue
        k = 1  # testing break in mean only
        f = ((ssr_pooled - ssr_split) / k) / (ssr_split / (n - 2*k))
        f_stats.append(f)

    sup_f = float(max(f_stats)) if f_stats else 0.0
    # Andrews (1993) 5% critical: ~8.68 for 1 parameter, 15% trimming
    critical = 8.68
    return {
        "sup_f": sup_f,
        "critical_5pct": critical,
        "passed": sup_f < critical,
    }


# ============================================================================
# SEASONALITY
# ============================================================================

def seasonality_tests(rets):
    """Kruskal-Wallis tests for monthly and quarterly seasonality."""
    idx = pd.to_datetime(rets.index)
    months = idx.month
    quarters = idx.quarter

    monthly_groups = [rets.values[months == m] for m in range(1, 13) if np.sum(months == m) > 1]
    quarterly_groups = [rets.values[quarters == q] for q in range(1, 5) if np.sum(quarters == q) > 1]

    kw_month = sp_stats.kruskal(*monthly_groups) if len(monthly_groups) > 1 else (0, 1)
    kw_quarter = sp_stats.kruskal(*quarterly_groups) if len(quarterly_groups) > 1 else (0, 1)

    return {
        "kw_monthly_stat": float(kw_month[0]),
        "kw_monthly_pval": float(kw_month[1]),
        "kw_quarterly_stat": float(kw_quarter[0]),
        "kw_quarterly_pval": float(kw_quarter[1]),
    }


# ============================================================================
# PERFORMANCE DECAY
# ============================================================================

def performance_decay(rets, window=52):
    """OLS regression of rolling Sharpe vs time to detect performance decay."""
    if len(rets) < window + 10:
        return {"slope": 0, "pval": 1.0, "r2": 0.0}
    rolling_sr = rets.rolling(window).apply(lambda x: ann_sharpe(x.values), raw=False).dropna()
    x = np.arange(len(rolling_sr)).astype(float)
    y = rolling_sr.values
    slope, intercept, r_value, p_value, std_err = sp_stats.linregress(x, y)
    # Convert slope from "per week index" to "per year"
    slope_per_year = slope * 52
    return {
        "slope_per_year": float(slope_per_year),
        "pval": float(p_value),
        "r2": float(r_value**2),
    }


# ============================================================================
# SUB-PERIOD ANALYSIS
# ============================================================================

def subsample_analysis(rets):
    """Split into halves, thirds, quarters and compute metrics per sub-period."""
    n = len(rets)
    results = {}

    for label, n_splits in [("halves", 2), ("thirds", 3), ("quarters", 4)]:
        split_size = n // n_splits
        sub_results = []
        for i in range(n_splits):
            start = i * split_size
            end = (i + 1) * split_size if i < n_splits - 1 else n
            sub = rets.iloc[start:end]
            eq = build_equity(sub.values)
            sub_results.append({
                "period": f"{i+1}/{n_splits}",
                "start": str(sub.index[0]),
                "end": str(sub.index[-1]),
                "weeks": len(sub),
                "sharpe": ann_sharpe(sub.values),
                "cagr": cagr_fn(eq, len(sub)),
                "max_dd": max_dd(eq),
                "calmar": calmar_fn(cagr_fn(eq, len(sub)), max_dd(eq)),
                "mean_weekly": float(sub.mean()),
            })
        results[label] = sub_results

    return results


# ============================================================================
# MAIN
# ============================================================================

def main():
    S = "=" * 72
    print(f"\n{S}")
    print("  PRISM COMPREHENSIVE VALIDATION SUITE -- EXTENDED PERIOD")
    print(f"  Start: {EXTENDED_START} | End: {END_DATE}")
    print(f"  Running ALL validation tests")
    print(f"{S}\n")

    t0 = time.time()

    # ── Always recompute pipeline returns (no caching) ──────────────────
    print("Running extended pipeline from scratch (no caching)...")
    store_pipe = DataStore(DB_PATH)
    fs_pipe = FeatureStore(store_pipe, SYMBOLS, EXTENDED_START, END_DATE)
    rets, rule_states_pipe, _ = _run_pipeline(fs_pipe, SYMBOLS)
    rets.index = pd.to_datetime(rets.index)
    store_pipe.close()
    # Save for reproducibility
    save_path = OUTPUT_DIR / "extended_weekly_returns.csv"
    pd.DataFrame({"date": rets.index, "weekly_return": rets.values}).to_csv(
        save_path, index=False)
    print(f"  Returns saved to {save_path}")

    r = rets.values
    n = len(r)
    eq = build_equity(r)

    print(f"\n  Observed: {n} weeks ({n/52:.1f} yrs)")
    print(f"  Sharpe:   {ann_sharpe(r):.3f}")
    print(f"  CAGR:     {cagr_fn(eq, n):+.1%}")
    print(f"  MaxDD:    {max_dd(eq):.1%}")

    # We need the FeatureStore for regime stability + benchmarks
    store = DataStore(DB_PATH)
    fs = FeatureStore(store, SYMBOLS, EXTENDED_START, END_DATE)

    all_results = {"n_weeks": n, "start": str(rets.index[0].date()), "end": str(rets.index[-1].date())}

    # =====================================================================
    # TEST 1: CPCV
    # =====================================================================
    print(f"\n{S}")
    print("  TEST 1: CPCV (N=6, k=2, embargo=2)")
    print(f"{S}")
    cpcv = run_cpcv(rets, n_groups=6, k_test=2, purge=1, embargo=2)
    print(f"  Positive paths: {cpcv['positive_paths']}/{cpcv['total_paths']} ({cpcv['pass_rate']:.0%})")
    print(f"  Mean Sharpe:    {cpcv['mean_sharpe']:.3f} +/- {cpcv['std_sharpe']:.3f}")
    print(f"  Path Sharpes:   {[f'{s:.2f}' for s in cpcv['path_sharpes']]}")
    print(f"  GATE: {'PASS' if cpcv['passed'] else 'FAIL'} (threshold: >=60%)")
    all_results["cpcv"] = cpcv

    # =====================================================================
    # TEST 2: PBO
    # =====================================================================
    print(f"\n{S}")
    print("  TEST 2: PBO (CSCV S=8)")
    print(f"{S}")
    pbo = compute_pbo(cpcv["path_sharpes"], n_submatrices=8)
    print(f"  PBO:  {pbo['pbo']:.3f}")
    print(f"  GATE: {'PASS' if pbo['passed'] else 'FAIL'} (threshold: <0.30)")
    all_results["pbo"] = pbo

    # =====================================================================
    # TEST 3: DSR
    # =====================================================================
    print(f"\n{S}")
    print("  TEST 3: DSR (Deflated Sharpe Ratio)")
    print(f"{S}")
    skew = float(sp_stats.skew(r))
    kurt = float(sp_stats.kurtosis(r, fisher=False))  # excess=False -> raw kurtosis
    for n_trials in [1, 2, 5, 10, 25]:
        dsr = deflated_sharpe_ratio(
            observed_sharpe=cpcv["mean_sharpe"],
            n_trials=n_trials,
            n_obs=n,
            sharpe_std=cpcv["std_sharpe"],
            skewness=skew,
            kurtosis=kurt,
        )
        status = "PASS" if dsr["passed"] else "FAIL"
        print(f"  n_trials={n_trials:>2}: DSR p-value={dsr['p_value']:.4f} E[max SR]={dsr['expected_max_sharpe']:.3f} [{status}]")
    all_results["dsr_1trial"] = deflated_sharpe_ratio(cpcv["mean_sharpe"], 1, n, cpcv["std_sharpe"], skew, kurt)
    all_results["dsr_5trials"] = deflated_sharpe_ratio(cpcv["mean_sharpe"], 5, n, cpcv["std_sharpe"], skew, kurt)
    all_results["return_skewness"] = skew
    all_results["return_kurtosis"] = kurt

    # =====================================================================
    # TEST 4: REGIME STABILITY (2x2 grid)
    # =====================================================================
    print(f"\n{S}")
    print("  TEST 4: Regime Stability (2x2 grid)")
    print(f"{S}")
    ohlcv = fs.ohlcv("BTC")
    from src.regime.rule_based import _compute_adx
    adx = _compute_adx(ohlcv.get("high", pd.Series(dtype=float)),
                        ohlcv.get("low", pd.Series(dtype=float)),
                        ohlcv.get("close", pd.Series(dtype=float)))
    vol_30 = fs.parkinson_vol("BTC", 30)

    # Convert rets DatetimeIndex to string dates for alignment with FeatureStore
    rets_str_idx = rets.copy()
    rets_str_idx.index = rets.index.strftime("%Y-%m-%d")
    vol_aligned = vol_30.reindex(rets_str_idx.index).ffill()
    adx_aligned = adx.reindex(rets_str_idx.index).ffill()
    regime = regime_stability_test(rets_str_idx, vol_aligned, adx_aligned)
    for cell_name, cell_data in regime["cells"].items():
        status = "SKIP" if cell_data.get("skipped", False) else ("+" if cell_data.get("passed") else "-")
        sr = cell_data.get("sharpe")
        sr_str = f"{sr:.2f}" if sr is not None else "N/A"
        n_obs = cell_data.get("n_obs", 0)
        print(f"  {cell_name:<25} SR={sr_str:>6}  n={n_obs:>3}  [{status}]")
    print(f"  Positive cells: {regime['positive_cells']}/{regime['eligible_cells']}")
    print(f"  GATE: {'PASS' if regime['passed'] else 'FAIL'} (threshold: >=3/4)")
    all_results["regime_stability"] = regime

    # =====================================================================
    # TEST 5: BOOTSTRAP CI
    # =====================================================================
    print(f"\n{S}")
    print("  TEST 5: Bootstrap CI (10K reps, block=6)")
    print(f"{S}")
    boot = sharpe_bootstrap_ci(rets, n_reps=10_000, block_length=6, seed=42)
    print(f"  Point Sharpe: {boot['point_sharpe']:.3f}")
    print(f"  95% CI:       [{boot['ci_lower']:.3f}, {boot['ci_upper']:.3f}]")
    excludes_zero = boot['ci_lower'] > 0
    print(f"  Excludes 0:   {'YES' if excludes_zero else 'NO'}")
    all_results["bootstrap_ci"] = boot

    # =====================================================================
    # TEST 6: WALK-FORWARD OOS
    # =====================================================================
    print(f"\n{S}")
    print("  TEST 6: Walk-Forward OOS (expanding, 7 folds, 13w test)")
    print(f"{S}")
    wf = walk_forward_oos(rets, n_folds=7, min_train_weeks=78, embargo_weeks=2)
    n_positive = sum(1 for f in wf if f["oos_sharpe"] > 0)
    print(f"  {'Fold':>4} {'Train':>5} {'Test':>4} {'IS SR':>7} {'OOS SR':>7} {'OOS Ret':>8} {'Degrad':>7}")
    for f in wf:
        flag = " <--" if f["oos_sharpe"] < 0 else ""
        print(f"  {f['fold']:>4} {f['train_weeks']:>5} {f['test_weeks']:>4} "
              f"{f['is_sharpe']:>7.2f} {f['oos_sharpe']:>7.2f} {f['oos_return']:>+8.1%} "
              f"{f['degradation']:>7.1%}{flag}")
    cumul_oos_sharpe = ann_sharpe(np.concatenate([rets.iloc[
        int(f["test_start"] == str(d)): int(f["test_start"] == str(d)) + f["test_weeks"]
    ].values for f, d in zip(wf, [f["test_start"] for f in wf])]))
    print(f"  Positive folds: {n_positive}/{len(wf)} ({100*n_positive/max(len(wf),1):.0f}%)")
    all_results["walk_forward"] = wf

    # =====================================================================
    # TEST 7: MONTE CARLO (block bootstrap)
    # =====================================================================
    print(f"\n{S}")
    print("  TEST 7: Monte Carlo Block Bootstrap (5000 paths, block=6)")
    print(f"{S}")
    mc_paths = run_block_bootstrap(r, n_sims=5000, block_length=6, seed=42)
    mc_metrics = compute_mc_metrics(mc_paths)
    for metric in ["sharpe", "cagr", "max_drawdown", "calmar", "sortino"]:
        vals = mc_metrics[metric].values
        p5, p25, p50, p75, p95 = np.percentile(vals, [5, 25, 50, 75, 95])
        fmt = "{:+.1%}" if metric in ("cagr", "max_drawdown") else "{:.2f}"
        print(f"  {metric:<13} p5={fmt.format(p5):>8} p25={fmt.format(p25):>8} "
              f"p50={fmt.format(p50):>8} p75={fmt.format(p75):>8} p95={fmt.format(p95):>8}")
    print(f"  P(Sharpe > 0):     {100*np.mean(mc_metrics['sharpe'] > 0):.1f}%")
    print(f"  P(Sharpe > 1):     {100*np.mean(mc_metrics['sharpe'] > 1):.1f}%")
    print(f"  P(MaxDD > -20%):   {100*np.mean(mc_metrics['max_drawdown'] < -0.20):.1f}%")
    print(f"  P(MaxDD > -30%):   {100*np.mean(mc_metrics['max_drawdown'] < -0.30):.1f}%")
    print(f"  P(CAGR > 0):       {100*np.mean(mc_metrics['cagr'] > 0):.1f}%")
    print(f"  P(CAGR > 15%):     {100*np.mean(mc_metrics['cagr'] > 0.15):.1f}%")
    all_results["monte_carlo"] = {
        "p_sharpe_positive": float(np.mean(mc_metrics["sharpe"] > 0)),
        "p_sharpe_gt1": float(np.mean(mc_metrics["sharpe"] > 1)),
        "p_maxdd_gt20": float(np.mean(mc_metrics["max_drawdown"] < -0.20)),
        "p_cagr_gt15": float(np.mean(mc_metrics["cagr"] > 0.15)),
        "median_sharpe": float(np.median(mc_metrics["sharpe"])),
        "p5_sharpe": float(np.percentile(mc_metrics["sharpe"], 5)),
    }

    # =====================================================================
    # TEST 8: PERMUTATION TEST
    # =====================================================================
    print(f"\n{S}")
    print("  TEST 8: Permutation Test (5000 shuffles)")
    print(f"{S}")
    perm = run_permutation_test(rets, n_perms=5000, seed=42)
    print(f"  Observed Sharpe: {perm['obs_sharpe']:.3f}")
    print(f"  Observed Calmar: {perm['obs_calmar']:.3f}")
    print(f"  Observed MaxDD:  {perm['obs_maxdd']:.1%}")
    print(f"  t-test (mean>0): t={perm['t_stat']:.3f}, p={perm['t_pval_one']:.6f} {'***' if perm['t_pval_one']<0.001 else '**' if perm['t_pval_one']<0.01 else '*' if perm['t_pval_one']<0.05 else ''}")
    print(f"  Calmar p-value:  {perm['calmar_pval']:.4f} (perm median: {perm['perm_calmar_median']:.3f})")
    print(f"  MaxDD p-value:   {perm['maxdd_pval']:.4f} (perm median: {perm['perm_maxdd_median']:.1%})")
    all_results["permutation"] = perm

    # =====================================================================
    # TEST 9: STRUCTURAL BREAK TESTS
    # =====================================================================
    print(f"\n{S}")
    print("  TEST 9: Structural Break Tests")
    print(f"{S}")
    cusm = cusum_test(rets)
    chow = chow_supf_test(rets)
    print(f"  CUSUM: max_stat={cusm['max_stat']:.3f} vs crit={cusm['critical_5pct']:.2f} -> {'PASS (no break)' if cusm['passed'] else 'FAIL (break detected)'}")
    print(f"  Chow:  sup_F={chow['sup_f']:.3f} vs crit={chow['critical_5pct']:.2f} -> {'PASS (no break)' if chow['passed'] else 'FAIL (break detected)'}")
    all_results["structural_breaks"] = {"cusum": cusm, "chow": chow}

    # =====================================================================
    # TEST 10: ROLLING SHARPE
    # =====================================================================
    print(f"\n{S}")
    print("  TEST 10: Rolling Sharpe Analysis")
    print(f"{S}")
    for window in [26, 52]:
        rolling = rets.rolling(window).apply(lambda x: ann_sharpe(x.values), raw=False).dropna()
        pct_positive = float(np.mean(rolling > 0)) * 100
        pct_gt1 = float(np.mean(rolling > 1)) * 100
        worst = float(rolling.min())
        worst_date = str(rolling.idxmin().date()) if hasattr(rolling.idxmin(), 'date') else str(rolling.idxmin())
        best = float(rolling.max())
        print(f"  {window}w: {pct_positive:.0f}% positive, {pct_gt1:.0f}% >1.0, "
              f"worst={worst:.2f} ({worst_date}), best={best:.2f}")
    all_results["rolling_sharpe_52w_pct_positive"] = float(np.mean(
        rets.rolling(52).apply(lambda x: ann_sharpe(x.values), raw=False).dropna() > 0)) * 100

    # =====================================================================
    # TEST 11: SUB-PERIOD STABILITY
    # =====================================================================
    print(f"\n{S}")
    print("  TEST 11: Sub-Period Stability")
    print(f"{S}")
    subs = subsample_analysis(rets)
    for label, periods in subs.items():
        print(f"  {label}:")
        for p in periods:
            print(f"    {p['period']}: SR={p['sharpe']:.2f} CAGR={p['cagr']:+.1%} "
                  f"MaxDD={p['max_dd']:.1%} n={p['weeks']}w ({p['start'][:10]}..{p['end'][:10]})")
    all_results["subsample"] = subs

    # =====================================================================
    # TEST 12: SEASONALITY
    # =====================================================================
    print(f"\n{S}")
    print("  TEST 12: Seasonality Tests")
    print(f"{S}")
    seas = seasonality_tests(rets)
    print(f"  Monthly  KW: stat={seas['kw_monthly_stat']:.3f}, p={seas['kw_monthly_pval']:.3f} "
          f"{'(seasonal pattern!)' if seas['kw_monthly_pval'] < 0.05 else '(no seasonality)'}")
    print(f"  Quarterly KW: stat={seas['kw_quarterly_stat']:.3f}, p={seas['kw_quarterly_pval']:.3f} "
          f"{'(seasonal pattern!)' if seas['kw_quarterly_pval'] < 0.05 else '(no seasonality)'}")
    all_results["seasonality"] = seas

    # =====================================================================
    # TEST 13: PERFORMANCE DECAY
    # =====================================================================
    print(f"\n{S}")
    print("  TEST 13: Performance Decay Regression")
    print(f"{S}")
    decay = performance_decay(rets, window=52)
    print(f"  Slope: {decay['slope_per_year']:+.3f} SR/year (p={decay['pval']:.3f}, R2={decay['r2']:.3f})")
    if decay["pval"] < 0.05:
        print(f"  WARNING: Statistically significant performance decay detected")
    else:
        print(f"  No significant decay (p > 0.05)")
    all_results["performance_decay"] = decay

    # =====================================================================
    # TEST 14: BTC BUY-AND-HOLD BENCHMARK
    # =====================================================================
    print(f"\n{S}")
    print("  TEST 14: BTC Buy-and-Hold Benchmark (fractional)")
    print(f"{S}")
    btc_lr = fs.log_returns("BTC", horizon=1)
    rebal_dates = rets.index
    btc_eq = compute_benchmark_bnh(
        btc_lr, pd.DatetimeIndex([rebal_dates[0] - pd.Timedelta(days=7)] + list(rebal_dates)), NAV)
    btc_r = btc_eq.pct_change().dropna().values
    btc_cagr = cagr_fn(btc_eq.values, len(btc_r))
    btc_mdd = max_dd(btc_eq.values)
    btc_metrics = {
        "sharpe": ann_sharpe(btc_r),
        "cagr": btc_cagr,
        "max_dd": btc_mdd,
        "total_return": btc_eq.iloc[-1] / NAV - 1,
        "sortino": ann_sortino(btc_r),
        "calmar": calmar_fn(btc_cagr, btc_mdd),
    }
    print(f"  BTC Sharpe:  {btc_metrics['sharpe']:.3f}")
    print(f"  BTC CAGR:    {btc_metrics['cagr']:+.1%}")
    print(f"  BTC MaxDD:   {btc_metrics['max_dd']:.1%}")
    print(f"  BTC Total:   {btc_metrics['total_return']:+.1%}")
    all_results["btc_benchmark"] = btc_metrics

    # =====================================================================
    # TEST 15: SPY BUY-AND-HOLD BENCHMARK (fractional shares)
    # =====================================================================
    print(f"\n{S}")
    print("  TEST 15: SPY Buy-and-Hold Benchmark (fractional shares)")
    print(f"{S}")
    spy_lr = fetch_spy_returns(
        (rets.index[0] - pd.Timedelta(days=14)).strftime("%Y-%m-%d"),
        END_DATE,
    )
    if spy_lr.empty:
        print("  SPY data unavailable -- skipping")
        all_results["spy_benchmark"] = None
    else:
        spy_eq = compute_benchmark_bnh(
            spy_lr, pd.DatetimeIndex([rebal_dates[0] - pd.Timedelta(days=7)] + list(rebal_dates)), NAV)
        spy_r = spy_eq.pct_change().dropna().values
        spy_cagr = cagr_fn(spy_eq.values, len(spy_r))
        spy_mdd = max_dd(spy_eq.values)
        spy_metrics = {
            "sharpe": ann_sharpe(spy_r),
            "cagr": spy_cagr,
            "max_dd": spy_mdd,
            "total_return": spy_eq.iloc[-1] / NAV - 1,
            "sortino": ann_sortino(spy_r),
            "calmar": calmar_fn(spy_cagr, spy_mdd),
        }
        print(f"  SPY Sharpe:  {spy_metrics['sharpe']:.3f}")
        print(f"  SPY CAGR:    {spy_metrics['cagr']:+.1%}")
        print(f"  SPY MaxDD:   {spy_metrics['max_dd']:.1%}")
        print(f"  SPY Total:   {spy_metrics['total_return']:+.1%}")
        all_results["spy_benchmark"] = spy_metrics

    store.close()

    # =====================================================================
    # FINAL COMPARISON TABLE
    # =====================================================================
    print(f"\n{S}")
    print("  FINAL COMPARISON: PRISM vs BTC vs SPY")
    print(f"{S}")
    prism_m = {"sharpe": ann_sharpe(r), "cagr": cagr_fn(eq, n), "max_dd": max_dd(eq),
               "sortino": ann_sortino(r), "calmar": calmar_fn(cagr_fn(eq, n), max_dd(eq))}
    header = f"  {'Metric':<15} {'PRISM':>10} {'BTC B&H':>10}"
    spy_col = ""
    if all_results.get("spy_benchmark"):
        header += f" {'SPY B&H':>10}"
    print(header)
    print("  " + "-" * (37 + (12 if all_results.get("spy_benchmark") else 0)))
    for metric, fmt in [("sharpe", "{:.3f}"), ("cagr", "{:+.1%}"), ("max_dd", "{:.1%}"),
                         ("sortino", "{:.3f}"), ("calmar", "{:.3f}")]:
        row = f"  {metric:<15} {fmt.format(prism_m.get(metric, 0)):>10} {fmt.format(btc_metrics.get(metric, 0)):>10}"
        if all_results.get("spy_benchmark"):
            row += f" {fmt.format(all_results['spy_benchmark'].get(metric, 0)):>10}"
        print(row)

    # =====================================================================
    # VALIDATION GATE SUMMARY
    # =====================================================================
    print(f"\n{S}")
    print("  VALIDATION GATE SUMMARY")
    print(f"{S}")
    gates = [
        ("CPCV (>=60% positive)", cpcv["passed"]),
        ("PBO (<0.30)", pbo["passed"]),
        ("DSR 1-trial (p<0.05)", all_results["dsr_1trial"]["passed"]),
        ("DSR 5-trial (p<0.05)", all_results["dsr_5trials"]["passed"]),
        ("Regime Grid (>=3/4)", regime["passed"]),
        ("Bootstrap CI excl. 0", excludes_zero),
        ("CUSUM no break", cusm["passed"]),
        ("Chow no break", chow["passed"]),
        ("No seasonality (m)", seas["kw_monthly_pval"] > 0.05),
        ("No seasonality (q)", seas["kw_quarterly_pval"] > 0.05),
        ("No perf decay", decay["pval"] > 0.05),
        ("t-test mean>0", perm["t_pval_one"] < 0.05),
        ("Calmar perm test", perm["calmar_pval"] < 0.05),
    ]
    n_pass = sum(1 for _, p in gates if p)
    for name, passed in gates:
        print(f"  {'PASS' if passed else 'FAIL'}  {name}")
    print(f"\n  TOTAL: {n_pass}/{len(gates)} gates passed")

    # =====================================================================
    # OVERFITTING RISK ASSESSMENT
    # =====================================================================
    print(f"\n{S}")
    print("  OVERFITTING RISK ASSESSMENT")
    print(f"{S}")
    risk_flags = []
    if cpcv["mean_sharpe"] > 3.5:
        risk_flags.append("CPCV mean Sharpe > 3.5 (extremely suspicious)")
    if pbo["pbo"] > 0.30:
        risk_flags.append(f"PBO = {pbo['pbo']:.3f} (exceeds 0.30 threshold)")
    if not all_results["dsr_5trials"]["passed"]:
        risk_flags.append("DSR fails at 5 trials")
    if decay["pval"] < 0.05 and decay["slope_per_year"] < -0.5:
        risk_flags.append(f"Significant performance decay: {decay['slope_per_year']:+.2f} SR/yr")
    if not cusm["passed"]:
        risk_flags.append("Structural break detected (CUSUM)")
    if not chow["passed"]:
        risk_flags.append("Structural break detected (Chow)")

    # Check sub-period concentration
    q_sharpes = [p["sharpe"] for p in subs["quarters"]]
    if max(q_sharpes) > 3 * np.median(q_sharpes) and np.median(q_sharpes) > 0:
        risk_flags.append(f"Quarter concentration: best SR={max(q_sharpes):.2f} >> median {np.median(q_sharpes):.2f}")

    if not risk_flags:
        print("  No major overfitting flags detected.")
    else:
        print(f"  {len(risk_flags)} FLAG(S) RAISED:")
        for flag in risk_flags:
            print(f"    - {flag}")

    # Save all results
    json_path = OUTPUT_DIR / "validation_results.json"

    def _serialize(obj):
        if isinstance(obj, (np.integer, np.int64, np.int32)): return int(obj)
        if isinstance(obj, (np.floating, np.float64, np.float32)): return float(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
        if isinstance(obj, (pd.Timestamp,)): return str(obj)
        if isinstance(obj, np.bool_): return bool(obj)
        return str(obj)

    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2, default=_serialize)
    print(f"\n  Full results saved to {json_path}")

    elapsed = time.time() - t0
    print(f"\n{S}")
    print(f"  VALIDATION COMPLETE -- {elapsed:.0f}s elapsed")
    print(f"{S}\n")


if __name__ == "__main__":
    main()
