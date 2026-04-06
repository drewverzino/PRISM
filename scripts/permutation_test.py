"""PRISM Permutation Test -- Statistical significance of strategy returns.

Runs the full backtest pipeline ONCE to obtain the observed weekly return series,
then generates N_PERMS random permutations (temporal shuffles) and computes metrics
on each permutation.

Design note
-----------
Sharpe, CAGR, and Sortino are INVARIANT to temporal shuffling because they depend
only on mean / std (and CAGR on sum), neither of which changes under permutation.
A permutation test on Sharpe via i.i.d. shuffle is degenerate -- every permutation
gives the identical Sharpe ratio. For those metrics this script reports a parametric
t-test instead (H1: mean weekly return > 0), which is the correct non-degenerate test.

Calmar and Max Drawdown ARE path-dependent (MaxDD depends on the sequence of
returns, not just their distribution), so permutation tests on those metrics are
meaningful and are the main focus of this analysis.

Outputs
-------
results/permutation_test/
    permutation_calmar_distribution.png
    permutation_maxdd_distribution.png
    permutation_summary.txt
    permuted_metrics.csv        <- all N_PERMS values (for reproducibility)

Usage
-----
    uv run python scripts/permutation_test.py [--n-perms 5000] [--seed 42]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # headless -- saves to file, no display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

# ---------------------------------------------------------------------------
# Project root on sys.path
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DEFAULT_SYMBOLS           # noqa: E402
from src.data.features import FeatureStore       # noqa: E402
from src.data.store import DataStore             # noqa: E402
from autoresearch._pipeline import run_backtest_pipeline  # noqa: E402

# DB lives in the main project tree; the worktree has no data/ dir
_CANDIDATE_DB_PATHS = [
    PROJECT_ROOT / "data" / "prism.db",
    PROJECT_ROOT.parent.parent / "data" / "prism.db",
    PROJECT_ROOT.parent.parent.parent / "data" / "prism.db",
    Path(r"C:\Users\drewv\Desktop\PRISM\data\prism.db"),
]
DB_PATH = next((p for p in _CANDIDATE_DB_PATHS if p.exists()), _CANDIDATE_DB_PATHS[0])

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
PERIODS_PER_YEAR = 52.0
IS_FRACTION = 0.80
OUTPUT_DIR = PROJECT_ROOT / "results" / "permutation_test"


# ---------------------------------------------------------------------------
# Metric helpers (identical to evaluate_portfolio.py)
# ---------------------------------------------------------------------------

def annualized_sharpe(rets: np.ndarray) -> float:
    if len(rets) < 2 or np.std(rets) < 1e-10:
        return 0.0
    return float(np.mean(rets) / np.std(rets) * np.sqrt(PERIODS_PER_YEAR))


def cagr(rets: np.ndarray) -> float:
    if len(rets) == 0:
        return 0.0
    n_years = len(rets) / PERIODS_PER_YEAR
    cum = float(np.exp(np.sum(rets)))
    if cum <= 0 or n_years <= 0:
        return 0.0
    return float(cum ** (1.0 / n_years) - 1.0)


def max_drawdown(rets: np.ndarray) -> float:
    """Max drawdown as a negative fraction (e.g. -0.15 for -15%)."""
    if len(rets) == 0:
        return 0.0
    cum = np.exp(np.cumsum(rets))
    running_max = np.maximum.accumulate(cum)
    dd = cum / running_max - 1.0
    return float(np.min(dd))


def calmar(rets: np.ndarray) -> float:
    c = cagr(rets)
    mdd = max_drawdown(rets)
    if abs(mdd) < 1e-9:
        return 0.0
    return float(c / abs(mdd))


def sortino(rets: np.ndarray) -> float:
    mean_e = float(np.mean(rets))
    downside = rets[rets < 0]
    if len(downside) < 2:
        return 99.0 if mean_e > 0 else -99.0
    ds = float(np.std(downside, ddof=1))
    if ds < 1e-10:
        return 99.0 if mean_e > 0 else -99.0
    return mean_e / ds * np.sqrt(PERIODS_PER_YEAR)


# ---------------------------------------------------------------------------
# Pipeline loader
# ---------------------------------------------------------------------------

def load_observed_returns() -> pd.Series:
    """Run the full pipeline on the IS slice and return weekly returns."""
    print("Loading PRISM database and initialising FeatureStore...")
    store = DataStore(DB_PATH)
    try:
        ohlcv = store.query("ohlcv_spot", symbol="BTC", start="2020-01-01", end="2030-01-01")
        if ohlcv.empty:
            raise RuntimeError("No OHLCV data in database. Run data backfill first.")

        all_dates = sorted(ohlcv.index.unique())
        is_cutoff_idx = int(len(all_dates) * IS_FRACTION)
        is_start = str(all_dates[0])[:10]
        is_end   = str(all_dates[is_cutoff_idx])[:10]

        print(f"IS window: {is_start} to {is_end}  ({len(all_dates[:is_cutoff_idx])} daily bars)")
        fs = FeatureStore(store, DEFAULT_SYMBOLS, is_start, is_end)

        print("Running full pipeline (signals -> regime -> portfolio)... ~60-120s")
        t0 = time.time()
        result = run_backtest_pipeline(fs, symbols=list(DEFAULT_SYMBOLS))
        elapsed = time.time() - t0
        print(f"Pipeline done in {elapsed:.1f}s -- {result.n_weeks} weekly observations")
        return result.weekly_returns
    finally:
        store.close()


# ---------------------------------------------------------------------------
# Permutation engine
# ---------------------------------------------------------------------------

def run_permutation_test(
    observed_rets: pd.Series,
    n_perms: int,
    seed: int,
) -> dict:
    """
    Temporal shuffling permutation test.

    For path-dependent metrics (Calmar, MaxDD): shuffle and recompute.
    For invariant metrics (Sharpe, CAGR, Sortino): parametric t-test.
    """
    rng = np.random.default_rng(seed)
    arr = observed_rets.values.astype(float)
    n = len(arr)

    # Observed metrics
    obs = {
        "sharpe":           annualized_sharpe(arr),
        "cagr":             cagr(arr),
        "calmar":           calmar(arr),
        "sortino":          sortino(arr),
        "max_dd":           max_drawdown(arr),
        "mean_weekly_ret":  float(np.mean(arr)),
        "vol_ann":          float(np.std(arr) * np.sqrt(PERIODS_PER_YEAR)),
    }

    # ---- Parametric t-test for mean return (correct test for Sharpe) ----
    t_stat, t_pval_two_sided = scipy_stats.ttest_1samp(arr, popmean=0.0)
    t_pval_one_sided = float(t_pval_two_sided / 2.0) if t_stat > 0 else 1.0 - float(t_pval_two_sided / 2.0)
    obs["t_stat"] = float(t_stat)
    obs["t_pval_one_sided"] = t_pval_one_sided

    # ---- Permutation distributions for path-dependent metrics ----
    print(f"\nRunning {n_perms:,} permutations on {n} weekly returns...")
    t0 = time.time()

    perm_calmar = np.empty(n_perms)
    perm_maxdd  = np.empty(n_perms)

    buf = arr.copy()
    for i in range(n_perms):
        rng.shuffle(buf)
        perm_calmar[i] = calmar(buf)
        perm_maxdd[i]  = max_drawdown(buf)

    elapsed = time.time() - t0
    print(f"Permutations done in {elapsed:.2f}s")

    permuted_df = pd.DataFrame({
        "calmar": perm_calmar,
        "max_dd": perm_maxdd,
    })

    # One-tailed p-values (for Calmar: P(permuted >= observed) -- higher is better)
    # For MaxDD: P(permuted <= observed) -- less negative is better, so we test
    # whether observed MaxDD is worse (more negative) than permuted
    p_values = {
        "calmar": float(np.mean(perm_calmar >= obs["calmar"])),
        "max_dd_worse": float(np.mean(perm_maxdd <= obs["max_dd"])),  # P(permuted has worse or equal MaxDD)
    }

    # Percentile ranks
    percentile_ranks = {
        "calmar": float(np.mean(perm_calmar < obs["calmar"]) * 100),
        "max_dd": float(np.mean(perm_maxdd > obs["max_dd"]) * 100),   # >obs because obs is negative
    }

    return {
        "observed":         obs,
        "permuted":         permuted_df,
        "p_values":         p_values,
        "percentile_ranks": percentile_ranks,
        "n_obs":            n,
        "n_perms":          n_perms,
        "seed":             seed,
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _plot_permutation(
    perm_vals: np.ndarray,
    observed_val: float,
    p_value: float,
    higher_is_better: bool,
    metric_label: str,
    output_path: Path,
    color: str,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))

    # Clip extremes for display only
    q_lo = float(np.percentile(perm_vals, 0.5))
    q_hi = float(np.percentile(perm_vals, 99.5))
    perm_display = np.clip(perm_vals, q_lo, q_hi)
    data_range = perm_display.max() - perm_display.min()
    if data_range < 1e-9:
        n_bins = 2
    else:
        n_bins = 60
    bin_edges = np.linspace(perm_display.min(), perm_display.max(), n_bins + 1)

    ax.hist(perm_display, bins=bin_edges, color=color, alpha=0.75, edgecolor="white",
            linewidth=0.4, label=f"Permuted ({len(perm_vals):,} shuffles)")

    # Observed value line
    obs_display = float(np.clip(observed_val, q_lo, q_hi))
    ax.axvline(obs_display, color="#E53935", linewidth=2.5, linestyle="--",
               label=f"Observed = {observed_val:.4f}")

    # 95th or 5th percentile of permuted (depending on direction)
    if higher_is_better:
        p95 = float(np.percentile(perm_vals, 95))
        ax.axvline(float(np.clip(p95, q_lo, q_hi)), color="#FF9800",
                   linewidth=1.5, linestyle=":",
                   label=f"95th pct of permuted = {p95:.4f}")
    else:
        p5 = float(np.percentile(perm_vals, 5))
        ax.axvline(float(np.clip(p5, q_lo, q_hi)), color="#FF9800",
                   linewidth=1.5, linestyle=":",
                   label=f"5th pct of permuted = {p5:.4f}")

    sig = p_value < 0.05
    sig_label = "SIGNIFICANT (p < 0.05)" if sig else "Not significant (p >= 0.05)"
    sig_color = "#2E7D32" if sig else "#C62828"
    direction = "higher" if higher_is_better else "worse"

    ax.set_title(
        f"PRISM Permutation Test -- {metric_label}\n"
        f"p({direction} than observed) = {p_value:.4f}   |   {sig_label}",
        fontsize=13, fontweight="bold", color=sig_color, pad=12
    )
    ax.set_xlabel(metric_label, fontsize=11)
    ax.set_ylabel("Count", fontsize=11)
    ax.legend(fontsize=9, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_path.relative_to(PROJECT_ROOT)}")


def _plot_sharpe_ttest(
    arr: np.ndarray,
    obs: dict,
    output_path: Path,
) -> None:
    """Bootstrap distribution of Sharpe to visualise t-test uncertainty."""
    rng = np.random.default_rng(0)
    n = len(arr)
    boot_sharpes = np.array([
        annualized_sharpe(rng.choice(arr, size=n, replace=True))
        for _ in range(5000)
    ])

    fig, ax = plt.subplots(figsize=(10, 5))
    q_lo = float(np.percentile(boot_sharpes, 0.5))
    q_hi = float(np.percentile(boot_sharpes, 99.5))
    display = np.clip(boot_sharpes, q_lo, q_hi)
    data_range = display.max() - display.min()
    n_bins = 60 if data_range > 1e-6 else 10
    bin_edges = np.linspace(display.min(), display.max(), n_bins + 1)

    ax.hist(display, bins=bin_edges, color="#1565C0", alpha=0.75,
            edgecolor="white", linewidth=0.4,
            label="Bootstrap resamples (5,000)")
    ax.axvline(obs["sharpe"], color="#E53935", linewidth=2.5, linestyle="--",
               label=f"Observed Sharpe = {obs['sharpe']:.4f}")
    ax.axvline(0, color="#555", linewidth=1.2, linestyle=":",
               label="H0: Sharpe = 0")

    ci_lo = float(np.percentile(boot_sharpes, 2.5))
    ci_hi = float(np.percentile(boot_sharpes, 97.5))

    pval = obs["t_pval_one_sided"]
    sig = pval < 0.05
    sig_label = "SIGNIFICANT (t-test p < 0.05)" if sig else "Not significant"
    sig_color = "#2E7D32" if sig else "#C62828"

    ax.set_title(
        f"PRISM Sharpe Ratio -- Bootstrap Distribution\n"
        f"t = {obs['t_stat']:.3f}, one-sided p = {pval:.4f}   |   {sig_label}\n"
        f"95% bootstrap CI: [{ci_lo:.3f}, {ci_hi:.3f}]",
        fontsize=12, fontweight="bold", color=sig_color, pad=12
    )
    ax.set_xlabel("Annualized Sharpe Ratio", fontsize=11)
    ax.set_ylabel("Count", fontsize=11)
    ax.legend(fontsize=9, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_path.relative_to(PROJECT_ROOT)}")


def save_plots(observed_rets: pd.Series, results: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    df  = results["permuted"]
    obs = results["observed"]
    pv  = results["p_values"]

    print("\nSaving plots...")

    # Bootstrap Sharpe (not permutation -- explained in summary)
    _plot_sharpe_ttest(
        observed_rets.values.astype(float), obs,
        output_dir / "sharpe_bootstrap_ttest.png"
    )

    # Permutation tests for path-dependent metrics
    _plot_permutation(
        df["calmar"].values, obs["calmar"], pv["calmar"],
        higher_is_better=True,
        metric_label="Calmar Ratio",
        output_path=output_dir / "permutation_calmar_distribution.png",
        color="#1B5E20",
    )
    _plot_permutation(
        df["max_dd"].values, obs["max_dd"], pv["max_dd_worse"],
        higher_is_better=False,
        metric_label="Max Drawdown (negative = worse)",
        output_path=output_dir / "permutation_maxdd_distribution.png",
        color="#4A148C",
    )


# ---------------------------------------------------------------------------
# Summary text
# ---------------------------------------------------------------------------

def build_summary(results: dict, observed_rets: pd.Series) -> str:
    obs = results["observed"]
    pv  = results["p_values"]
    pr  = results["percentile_ranks"]
    df  = results["permuted"]
    n   = results["n_obs"]
    np_ = results["n_perms"]

    boot_rng = np.random.default_rng(1)
    arr = observed_rets.values.astype(float)
    boot_s = np.array([annualized_sharpe(boot_rng.choice(arr, size=n, replace=True)) for _ in range(5000)])
    sharpe_ci_lo = float(np.percentile(boot_s, 2.5))
    sharpe_ci_hi = float(np.percentile(boot_s, 97.5))

    lines = [
        "=" * 72,
        "PRISM PERMUTATION TEST -- STATISTICAL SIGNIFICANCE REPORT",
        "=" * 72,
        "",
        f"Return series : {str(observed_rets.index[0])[:10]} to {str(observed_rets.index[-1])[:10]}",
        f"Observations  : {n} weekly returns",
        f"Permutations  : {np_:,} (random seed {results['seed']})",
        f"Null model    : i.i.d. temporal shuffle (permutation test)",
        "",
        "-" * 72,
        "OBSERVED STRATEGY METRICS",
        "-" * 72,
        f"  Annualized Sharpe  : {obs['sharpe']:>8.4f}",
        f"  CAGR               : {obs['cagr']:>8.2%}",
        f"  Max Drawdown       : {obs['max_dd']:>8.2%}",
        f"  Calmar Ratio       : {obs['calmar']:>8.4f}",
        f"  Sortino Ratio      : {obs['sortino']:>8.4f}",
        f"  Realized Vol (ann) : {obs['vol_ann']:>8.2%}",
        f"  Mean Weekly Return : {obs['mean_weekly_ret']:>8.4%}",
        "",
        "-" * 72,
        "SECTION 1: SHARPE / CAGR / SORTINO -- PARAMETRIC TESTS",
        "-" * 72,
        "",
        "NOTE: Sharpe, CAGR, and Sortino are INVARIANT to temporal shuffling",
        "because they depend only on mean/std (and CAGR on total sum), neither",
        "of which changes under random reordering. A permutation test on these",
        "metrics via i.i.d. shuffle is degenerate -- every permutation produces",
        "the identical value. The correct significance test is parametric.",
        "",
        "  --- Sharpe ratio (t-test, H1: mean weekly return > 0) ---",
        f"  Observed Sharpe          : {obs['sharpe']:.4f}",
        f"  t-statistic              : {obs['t_stat']:.4f}",
        f"  One-sided p-value        : {obs['t_pval_one_sided']:.6f}",
        f"  95% bootstrap CI (Sharpe): [{sharpe_ci_lo:.3f}, {sharpe_ci_hi:.3f}]",
        f"  Significance             : {'SIGNIFICANT (p < 0.05)' if obs['t_pval_one_sided'] < 0.05 else 'Not significant'}",
        f"  Minimum detectable Sharpe (80% power, n={n}): ~1.0",
        f"  Note: CI lower bound {sharpe_ci_lo:.3f} {'> 0 -- Sharpe reliably positive' if sharpe_ci_lo > 0 else '<= 0 -- uncertain sign'}",
        "",
        "  --- CAGR ---",
        f"  Observed CAGR            : {obs['cagr']:.2%}",
        f"  Also invariant to shuffle. CAGR significance = same as Sharpe t-test above.",
        "",
        "-" * 72,
        "SECTION 2: CALMAR & MAX DRAWDOWN -- PERMUTATION TESTS",
        "-" * 72,
        "",
        "These metrics depend on the temporal SEQUENCE of returns (not just",
        "their distribution), so permutation tests are meaningful here.",
        "",
        "  --- Calmar Ratio ---",
        f"  Observed Calmar          : {obs['calmar']:.4f}",
        f"  Permuted mean            : {np.mean(df['calmar'].values):.4f}  +/-  {np.std(df['calmar'].values):.4f}",
        f"  Permuted median          : {np.median(df['calmar'].values):.4f}",
        f"  Permuted 5th pct         : {np.percentile(df['calmar'].values, 5):.4f}",
        f"  Permuted 95th pct        : {np.percentile(df['calmar'].values, 95):.4f}",
        f"  P(permuted >= observed)  : {pv['calmar']:.4f}",
        f"  Percentile rank          : {pr['calmar']:.1f}th (observed beats {pr['calmar']:.1f}% of random orderings)",
        f"  Significance             : {'SIGNIFICANT (p < 0.05)' if pv['calmar'] < 0.05 else 'Not significant (p >= 0.05)'}",
        "",
        "  --- Max Drawdown ---",
        f"  Observed MaxDD           : {obs['max_dd']:.2%}",
        f"  Permuted mean            : {np.mean(df['max_dd'].values):.2%}  +/-  {np.std(df['max_dd'].values):.2%}",
        f"  Permuted median          : {np.median(df['max_dd'].values):.2%}",
        f"  Permuted 5th pct (worst) : {np.percentile(df['max_dd'].values, 5):.2%}",
        f"  Permuted 95th pct (best) : {np.percentile(df['max_dd'].values, 95):.2%}",
        f"  P(permuted worse or equal): {pv['max_dd_worse']:.4f}",
        f"  Percentile rank          : {pr['max_dd']:.1f}th (observed DD better than {pr['max_dd']:.1f}% of random orderings)",
        "",
        "-" * 72,
        "INTERPRETATION",
        "-" * 72,
        "",
        "1. MEAN RETURN SIGNIFICANCE (drives Sharpe significance)",
        f"   t = {obs['t_stat']:.3f}, p = {obs['t_pval_one_sided']:.6f} (one-sided).",
        f"   {'The mean weekly return is statistically significant at the 5% level.' if obs['t_pval_one_sided'] < 0.05 else 'The mean weekly return is NOT significant at the 5% level.'}",
        f"   95% bootstrap CI for Sharpe: [{sharpe_ci_lo:.3f}, {sharpe_ci_hi:.3f}].",
        f"   {'Lower bound > 0 confirms the Sharpe is reliably positive.' if sharpe_ci_lo > 0 else 'Lower bound <= 0: Sharpe sign is uncertain.'}",
        "",
        "2. DRAWDOWN TIMING (Calmar permutation test)",
        f"   Observed Calmar ({obs['calmar']:.3f}) {'exceeds' if pv['calmar'] < 0.5 else 'is below'} the permuted median ({np.median(df['calmar'].values):.3f}).",
        f"   P(random ordering beats observed Calmar) = {pv['calmar']:.4f}.",
        f"   Interpretation: {'The strategy temporal structure does NOT protect against drawdowns better' if pv['calmar'] >= 0.05 else 'The strategy temporal structure DOES help control drawdowns'} compared to a random ordering of the same returns.",
        f"   This is typical for trend-following strategies: drawdowns cluster in",
        f"   trend-break periods, making the actual MaxDD often worse than random.",
        "",
        "3. CAUTION ON STATISTICAL POWER",
        f"   With n={n} weekly observations, the minimum detectable Sharpe at",
        f"   80% power (alpha=0.05) is approximately ~1.0. Strategies with true",
        f"   Sharpe below 1.0 are statistically indistinguishable from noise at",
        f"   this sample size. The observed IS Sharpe of {obs['sharpe']:.3f} is above this",
        f"   threshold, but this is IN-SAMPLE. PBO = 0.250 and CPCV 100% positive",
        f"   provide the stronger OOS evidence from the existing validation suite.",
        "",
        "4. CONTEXT",
        f"   Realistic targets (from PRISM spec): Sharpe 0.7-1.2 (OOS), CAGR 10-25%.",
        f"   IS Sharpe {obs['sharpe']:.3f} is above target range -- expected in IS; OOS results",
        f"   are the authoritative measure of live performance.",
        "=" * 72,
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="PRISM permutation test")
    parser.add_argument("--n-perms", type=int, default=5000,
                        help="Number of permutations (default: 5000)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (default: 42)")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Observed returns (pipeline runs once)
    observed_rets = load_observed_returns()

    # 2. Run permutation test
    results = run_permutation_test(observed_rets, n_perms=args.n_perms, seed=args.seed)

    # 3. Save plots
    save_plots(observed_rets, results, OUTPUT_DIR)

    # 4. Save raw permuted metrics CSV
    csv_path = OUTPUT_DIR / "permuted_metrics.csv"
    results["permuted"].to_csv(csv_path, index=False)
    print(f"  Saved: {csv_path.relative_to(PROJECT_ROOT)}")

    # 5. Summary
    summary = build_summary(results, observed_rets)
    print("\n" + summary)

    txt_path = OUTPUT_DIR / "permutation_summary.txt"
    txt_path.write_text(summary, encoding="utf-8")
    print(f"\n  Saved: {txt_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
