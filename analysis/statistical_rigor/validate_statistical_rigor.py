#!/usr/bin/env python
"""
Comprehensive Statistical Rigor Analysis for PRISM
====================================================
Adversarial validation — testing whether PRISM's observed Sharpe ratio survives
rigorous multiple-testing corrections after 90 experimental configurations
(1 baseline + 89 post-baseline experiments in autoresearch/results.tsv).

Tests implemented:
  1. Deflated Sharpe Ratio (Bailey & López de Prado 2014)
  2. White's Reality Check / SPA Test (Hansen 2005) via stationary bootstrap
  3. Harvey-Liu Haircut Sharpe (Harvey & Liu 2015)
  4. Lo-MacKinlay Variance Ratio Test (Lo & MacKinlay 1988)
  5. Ljung-Box Autocorrelation Test (Ljung & Box 1978)
  6. Return Distribution Analysis (Jarque-Bera, Shapiro-Wilk, Student-t fit)
  7. Information Ratio vs BTC Buy-and-Hold

Runs the same IS pipeline as evaluate_portfolio.py (first 80% of data).
All charts and summary saved to analysis/statistical_rigor/.

Usage:
    uv run python analysis/statistical_rigor/validate_statistical_rigor.py
"""

from __future__ import annotations

import io
import sys
import warnings
from pathlib import Path

# Force UTF-8 output on Windows (avoids cp1252 encoding errors for Unicode symbols)
if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "buffer"):
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
import scipy.stats as sci_stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ─── Project root on sys.path ───────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DB_PATH as _DB_PATH_CONFIG, DEFAULT_SYMBOLS

# In a git worktree the data/ directory lives in the main tree, not the worktree.
# Walk up from the worktree root until we find a prism.db.
def _resolve_db_path():
    if _DB_PATH_CONFIG.exists():
        return _DB_PATH_CONFIG
    # Worktrees are at <main>/.claude/worktrees/<name> — main is 3 levels up.
    worktree_root = Path(__file__).resolve().parent.parent.parent
    main_root = worktree_root.parent.parent.parent  # .claude/worktrees/<name>/../../..
    candidates = [
        main_root / "data" / "prism.db",
        main_root / "prism.db",
    ]
    for p in candidates:
        if p.exists():
            return p
    return _DB_PATH_CONFIG  # fall through to let DataStore raise the error

DB_PATH = _resolve_db_path()
from src.data.features import FeatureStore
from src.data.store import DataStore
from src.portfolio.combiner import compute_net_forecast
from src.portfolio.constructor import apply_granularity_filter, compute_target_weights
from src.portfolio.conviction import compute_conviction
from src.portfolio.cusum import symmetric_cusum_filter
from src.regime.blender import RegimeBlender
from src.regime.hmm import RegimeHMM, build_hmm_features
from src.regime.rule_based import RuleBasedClassifier
from src.signals.books.ctl import CTLBook
from src.signals.books.cts import CTSBook
from src.signals.books.tfl import TFLBook
from src.signals.books.tfs import TFSBook
from src.validation.cpcv import generate_cpcv_splits

# Optional dependencies -------------------------------------------------------
try:
    from arch.bootstrap import StationaryBootstrap
    HAS_ARCH = True
except ImportError:
    HAS_ARCH = False

try:
    from statsmodels.stats.diagnostic import acorr_ljungbox
    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False

# ─── Constants (must match evaluate_portfolio.py exactly) ───────────────────
IS_FRACTION = 0.80
NAV = 20_000
COST_PER_TURNOVER = 0.0012
PERIODS_PER_YEAR = 52.0
BURN_IN = 100
REBALANCE_FREQ = 7

# Multiple-testing parameters
# 90 = 1 baseline + 89 post-baseline configs from autoresearch/results.tsv
N_TRIALS = 90
ALPHA = 0.05
N_BOOTSTRAP = 10_000
BLOCK_LENGTH = 6  # weeks — optimal for weekly crypto autocorrelation decay

# Output directory
OUT_DIR = PROJECT_ROOT / "analysis" / "statistical_rigor"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ─── Pipeline (mirrors evaluate_portfolio.py _run_pipeline exactly) ──────────

def run_pipeline_with_benchmark(
    fs: FeatureStore,
    symbols: list[str],
) -> tuple[pd.Series, pd.Series, list]:
    """Run the full PRISM pipeline and return portfolio + BTC returns.

    Returns
    -------
    portfolio_returns : pd.Series
        Weekly net-of-cost portfolio log-returns.
    btc_returns : pd.Series
        Weekly BTC buy-and-hold log-returns for the same rebalance periods.
    rebal_dates : list
        Rebalance dates corresponding to the returns.
    """
    # 1. Book scores
    book_scores = {
        "tfl": TFLBook().compute(fs),
        "tfs": TFSBook().compute(fs),
        "ctl": CTLBook().compute(fs),
        "cts": CTSBook().compute(fs),
    }

    # 2. CUSUM filter on BTC daily returns
    btc_daily = fs.log_returns("BTC", 1)
    cusum_events = symmetric_cusum_filter(btc_daily, threshold=0.05)

    # 3. Regime: rule-based + HMM + blend
    rule_states = RuleBasedClassifier().compute(fs)
    features = build_hmm_features(fs)
    _, hmm_post = RegimeHMM(n_restarts=5).fit_predict(features)
    regime_weights = RegimeBlender().blend(
        rule_states, hmm_post.reindex(rule_states.index)
    )

    # 4. Net forecast + conviction
    net_forecast = compute_net_forecast(
        book_scores, regime_weights, cusum_events=cusum_events
    )
    conviction = compute_conviction(net_forecast, regime_weights, fs)

    # 5. Weekly rebalance loop
    dates = net_forecast.index[BURN_IN:]
    rebal_dates = dates[::REBALANCE_FREQ]

    returns_panel = pd.DataFrame(
        {sym: fs.log_returns(sym, 1) for sym in symbols}
    )

    weekly_rets: list[float] = []
    btc_weekly_rets: list[float] = []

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
            float(regime_weights.loc[dt, "exposure_scalar"])
            if dt in regime_weights.index
            else 0.7
        )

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
                avg_corr = float(
                    corr_matrix.sum() / (nn * (nn - 1)) if nn > 1 else 0.5
                )
            else:
                avg_corr = 0.5
        else:
            avg_corr = 0.5

        weights = compute_target_weights(
            forecasts_t, conviction_t, vol_t,
            nav=NAV, exposure_scalar=exposure, avg_correlation=avg_corr,
        )
        weights = apply_granularity_filter(weights, NAV)

        period_mask = (
            (returns_panel.index > dt) & (returns_panel.index <= next_dt)
        )
        period_rets = returns_panel.loc[period_mask]
        # period_mask is a boolean numpy array; use it directly

        if period_rets.empty:
            weekly_rets.append(0.0)
            btc_weekly_rets.append(0.0)
            continue

        period_total = period_rets.sum()
        port_ret = sum(
            weights.get(sym, 0) * period_total.get(sym, 0) for sym in symbols
        )
        turnover = weights.abs().sum() / 2.0
        cost = turnover * COST_PER_TURNOVER
        weekly_rets.append(float(port_ret - cost))

        # BTC buy-and-hold: sum of daily log returns over period
        btc_period_masked = btc_daily[period_mask]
        btc_weekly_rets.append(float(btc_period_masked.sum()) if not btc_period_masked.empty else 0.0)

    dates_used = list(rebal_dates[:-1])
    portfolio = pd.Series(weekly_rets, index=dates_used, name="prism")
    btc = pd.Series(btc_weekly_rets, index=dates_used, name="btc_hold")

    return portfolio, btc, dates_used


# ─── Return statistics ───────────────────────────────────────────────────────

def compute_return_stats(returns: np.ndarray) -> dict:
    """Compute basic distributional statistics from a weekly return array."""
    n = len(returns)
    mean_r = float(np.mean(returns))
    std_r = float(np.std(returns, ddof=1))
    skew = float(sci_stats.skew(returns))
    kurt = float(sci_stats.kurtosis(returns, fisher=False))  # excess=False → actual kurt

    sharpe_weekly = mean_r / std_r if std_r > 1e-10 else 0.0
    sharpe_annual = sharpe_weekly * np.sqrt(PERIODS_PER_YEAR)

    cagr = float(np.exp(np.sum(returns)) ** (PERIODS_PER_YEAR / n) - 1.0)

    cum = np.exp(np.cumsum(returns))
    running_max = np.maximum.accumulate(cum)
    dd = cum / running_max - 1.0
    max_dd = float(np.min(dd))

    sortino_d = returns[returns < 0]
    downside_std = float(np.std(sortino_d, ddof=1)) if len(sortino_d) > 1 else std_r
    sortino = float(mean_r / downside_std * np.sqrt(PERIODS_PER_YEAR)) if downside_std > 1e-10 else 0.0

    # t-stat: t = mean / (std / sqrt(n))
    t_stat = float(mean_r / (std_r / np.sqrt(n))) if std_r > 1e-10 else 0.0
    # Equivalent: t = SR_weekly * sqrt(n) = SR_annual * sqrt(n / PERIODS_PER_YEAR)
    p_value_raw = float(2 * (1 - sci_stats.norm.cdf(abs(t_stat))))

    return {
        "n_obs": n,
        "mean_weekly": mean_r,
        "std_weekly": std_r,
        "skewness": skew,
        "kurtosis_actual": kurt,
        "kurtosis_excess": kurt - 3.0,
        "sharpe_annual": sharpe_annual,
        "cagr": cagr,
        "max_drawdown": max_dd,
        "sortino": sortino,
        "t_stat": t_stat,
        "p_value_raw": p_value_raw,
    }


# ─── Test 1: Deflated Sharpe Ratio ──────────────────────────────────────────

def deflated_sharpe_ratio(
    observed_sharpe: float,
    n_trials: int,
    n_obs: int,
    skewness: float = 0.0,
    kurtosis_actual: float = 3.0,
    sharpe_std_values: list[float] | None = None,
) -> dict:
    """Compute DSR for a range of sharpe_std assumptions.

    The key sensitivity is to sharpe_std (cross-sectional SD of Sharpe across
    all N trials). Reports results for conservative (1.0), moderate (0.5), and
    estimated values.

    Reference: Bailey & López de Prado (2014), The Deflated Sharpe Ratio.
    """
    if sharpe_std_values is None:
        sharpe_std_values = [0.3, 0.5, 1.0]

    # SE of Sharpe estimate, adjusted for non-normality (LdP eq. 8)
    sr = observed_sharpe
    kurtosis_excess = kurtosis_actual - 3.0
    se_sr = np.sqrt(
        (1 + 0.5 * sr**2 - skewness * sr + kurtosis_excess / 4 * sr**2)
        / max(n_obs - 1, 1)
    )

    results = {}
    for sharpe_std in sharpe_std_values:
        e_max = sharpe_std * np.sqrt(2.0 * np.log(max(n_trials, 2)))
        dsr = (sr - e_max) / se_sr if se_sr > 1e-10 else 0.0
        p_value = float(1.0 - sci_stats.norm.cdf(dsr))
        results[sharpe_std] = {
            "sharpe_std": sharpe_std,
            "e_max_sharpe": float(e_max),
            "deflated_sharpe": float(dsr),
            "p_value": p_value,
            "passed": p_value < ALPHA,
        }

    return {
        "se_sr": float(se_sr),
        "n_trials": n_trials,
        "n_obs": n_obs,
        "observed_sharpe": observed_sharpe,
        "results_by_sharpe_std": results,
    }


# ─── Test 2: White's Reality Check / SPA Test ────────────────────────────────

def _stationary_bootstrap_mean(data: np.ndarray, block_length: int, n_reps: int, seed: int = 42) -> np.ndarray:
    """Stationary bootstrap for the mean of a series.

    Uses arch's StationaryBootstrap if available; falls back to geometric
    block-length manual implementation.
    """
    if HAS_ARCH:
        bs = StationaryBootstrap(block_length, data, seed=seed)
        means = []
        for (pos_data,), _ in bs.bootstrap(n_reps):
            means.append(float(np.mean(pos_data)))
        return np.array(means)
    else:
        # Manual geometric block bootstrap
        rng = np.random.default_rng(seed)
        T = len(data)
        p = 1.0 / block_length  # geometric distribution parameter
        means = []
        for _ in range(n_reps):
            sample = []
            while len(sample) < T:
                start = int(rng.integers(0, T))
                length = int(rng.geometric(p))
                for j in range(length):
                    if len(sample) >= T:
                        break
                    sample.append(data[(start + j) % T])
            means.append(float(np.mean(sample[:T])))
        return np.array(means)


def spa_test(
    strategy_returns: np.ndarray,
    benchmark_returns: np.ndarray | None = None,
    n_bootstrap: int = N_BOOTSTRAP,
    block_length: int = BLOCK_LENGTH,
    label: str = "zero",
) -> dict:
    """White's Reality Check / SPA test (Hansen 2005).

    Tests H0: strategy does not beat benchmark (E[excess_return] <= 0).
    Uses stationary block bootstrap to account for serial dependence.

    For the multiple-model case this reduces to a single-hypothesis test
    on the observed mean excess return vs the bootstrap null distribution.

    Parameters
    ----------
    strategy_returns : weekly log-returns of the strategy
    benchmark_returns : weekly log-returns of the benchmark (or None for zero)
    label : descriptive label for the benchmark
    """
    if benchmark_returns is None:
        benchmark_returns = np.zeros(len(strategy_returns))

    excess = strategy_returns - benchmark_returns
    T = len(excess)
    observed_stat = float(np.mean(excess) * np.sqrt(T))

    # Under H0: demeaned excess returns (White 2000 eq. 3)
    demeaned = excess - np.mean(excess)
    bootstrap_means = _stationary_bootstrap_mean(demeaned, block_length, n_bootstrap)
    bootstrap_stats = bootstrap_means * np.sqrt(T)

    # p-value: fraction of bootstrap statistics >= observed
    p_value = float(np.mean(bootstrap_stats >= observed_stat))

    return {
        "benchmark": label,
        "observed_mean_excess": float(np.mean(excess)),
        "observed_stat": observed_stat,
        "p_value": p_value,
        "passed": p_value < ALPHA,
        "n_bootstrap": n_bootstrap,
        "block_length": block_length,
    }


def spa_test_multi_model(
    weekly_returns: np.ndarray,
    n_groups: int = 6,
    k_test: int = 2,
    purge: int = 1,
    embargo: int = 2,
    n_bootstrap: int = N_BOOTSTRAP,
    block_length: int = BLOCK_LENGTH,
) -> dict:
    """SPA test over the 15 CPCV paths (multi-model reality check).

    Each CPCV path is treated as an alternative strategy. The test statistic
    is the maximum mean return across all 15 paths.

    H0: max_k E[r_k] <= 0 (no path has genuine positive expected return).
    """
    n_obs = len(weekly_returns)
    splits = generate_cpcv_splits(n_obs, n_groups, k_test, purge, embargo)

    # Compute mean return for each path (test split)
    path_means = []
    path_returns_list = []
    for _, test_idx in splits:
        path_rets = weekly_returns[test_idx]
        path_returns_list.append(path_rets)
        path_means.append(float(np.mean(path_rets)))

    # Observed test statistic: max over paths of sqrt(T_k) * mean(r_k)
    observed_stats = [m * np.sqrt(len(pr)) for m, pr in zip(path_means, path_returns_list)]
    observed_max = float(np.max(observed_stats))

    # Bootstrap: resample full series, recompute max over paths
    rng_seed = 42
    T = n_obs

    def _bootstrap_max():
        if HAS_ARCH:
            bs = StationaryBootstrap(block_length, weekly_returns, seed=rng_seed)
            boot_maxes = []
            for (bdata,), _ in bs.bootstrap(n_bootstrap):
                bdata_flat = bdata.ravel()
                path_boot_stats = []
                for _, test_idx in splits:
                    test_len = len(test_idx)
                    if test_len <= len(bdata_flat):
                        subsample = bdata_flat[:test_len]
                        path_boot_stats.append(float(np.mean(subsample) * np.sqrt(test_len)))
                    else:
                        path_boot_stats.append(0.0)
                boot_maxes.append(float(np.max(path_boot_stats)))
            return np.array(boot_maxes)
        else:
            rng = np.random.default_rng(rng_seed)
            p = 1.0 / block_length
            boot_maxes = []
            for _ in range(n_bootstrap):
                sample = []
                while len(sample) < T:
                    start = int(rng.integers(0, T))
                    length = int(rng.geometric(p))
                    for j in range(length):
                        if len(sample) >= T:
                            break
                        sample.append(weekly_returns[(start + j) % T])
                sample = np.array(sample[:T])
                path_boot_stats = []
                for _, test_idx in splits:
                    test_len = len(test_idx)
                    subsample = sample[:test_len]
                    # Demean each bootstrap path (under H0: mean = 0)
                    subsample_dm = subsample - np.mean(subsample)
                    path_boot_stats.append(float(np.mean(subsample_dm) * np.sqrt(test_len)))
                boot_maxes.append(float(np.max(path_boot_stats)))
            return np.array(boot_maxes)

    bootstrap_maxes = _bootstrap_max()
    p_value = float(np.mean(bootstrap_maxes >= observed_max))

    return {
        "n_paths": len(splits),
        "path_means": path_means,
        "observed_max_stat": observed_max,
        "p_value": p_value,
        "passed": p_value < ALPHA,
        "n_bootstrap": n_bootstrap,
    }


# ─── Test 3: Harvey-Liu Haircut Sharpe ───────────────────────────────────────

def harvey_liu_haircut(
    observed_sharpe: float,
    n_obs: int,
    n_trials: int,
    skewness: float = 0.0,
    kurtosis_actual: float = 3.0,
) -> dict:
    """Harvey-Liu haircut Sharpe for multiple testing (Harvey & Liu 2015).

    Three corrections applied:
      1. Bonferroni (most conservative): alpha_adj = alpha / N
      2. Benjamini-Hochberg FDR: graduated threshold
      3. Expected Maximum under null: E[max SR] = sqrt(2 * ln(N))

    The haircut is expressed as the fraction of the observed Sharpe that
    survives after accounting for data mining.

    Reference: Harvey & Liu (2015), "Backtesting", SSRN 2345489.
    """
    sr = observed_sharpe
    kurtosis_excess = kurtosis_actual - 3.0

    # Observed t-statistic (non-normality-adjusted SE)
    se_sr = np.sqrt(
        (1 + 0.5 * sr**2 - skewness * sr + kurtosis_excess / 4 * sr**2)
        / max(n_obs - 1, 1)
    )
    t_obs = sr / se_sr

    # --- Bonferroni correction ---
    alpha_bonf = ALPHA / n_trials
    t_bonf = sci_stats.norm.ppf(1 - alpha_bonf / 2)
    sr_min_bonf = t_bonf * se_sr
    haircut_bonf = sr_min_bonf / sr if sr > 1e-10 else 1.0
    sr_haircut_bonf = sr - sr_min_bonf
    passes_bonf = t_obs > t_bonf

    # --- Benjamini-Hochberg FDR correction ---
    # For the selected strategy (rank 1 out of N, selecting best):
    # BH threshold is rank/N * alpha; for the "best" strategy among N,
    # the effective threshold is alpha itself (BH doesn't help for the max)
    # Use Hochberg (1988) step-up: same threshold as Bonferroni for max test
    # The correct BH for "was this strategy selected from N" is:
    # p_i <= (i/N) * alpha, where we treat the selected strategy's p-value
    # as the maximum under the assumption that all other N-1 configs are null.
    # Conservative: treat like Bonferroni (identical for single selection).
    # BH for a set of discoveries is more lenient — use a moderate version:
    # adjusted threshold = ALPHA * (1 / (1 + 1/2 + ... + 1/N))  [Simes inequality]
    harmonic_N = sum(1.0 / k for k in range(1, n_trials + 1))
    alpha_bh_conservative = ALPHA / harmonic_N
    t_bh = sci_stats.norm.ppf(1 - alpha_bh_conservative / 2)
    sr_min_bh = t_bh * se_sr
    haircut_bh = sr_min_bh / sr if sr > 1e-10 else 1.0
    sr_haircut_bh = sr - sr_min_bh
    passes_bh = t_obs > t_bh

    # --- E[max SR] under null (Harvey & Liu 2015, based on extreme value theory) ---
    # Uses conservative assumption that all N configs have i.i.d. Sharpe draws
    # sharpe_std = SE * sqrt(N_effective) but we don't know it;
    # the most natural estimate from our bootstrap/CPCV spread
    # We report the minimum SR needed vs the E[max] threshold
    e_max_sr_conservative = 1.0 * np.sqrt(2.0 * np.log(n_trials))  # sharpe_std=1.0
    e_max_sr_moderate = 0.5 * np.sqrt(2.0 * np.log(n_trials))

    # Haircut SR expressed as SR - E[max SR under null]
    # Positive = SR survives above the data-mining-adjusted bar
    haircut_sr_vs_emax_conservative = sr - e_max_sr_conservative
    haircut_sr_vs_emax_moderate = sr - e_max_sr_moderate

    return {
        "observed_sharpe": sr,
        "t_obs": t_obs,
        "se_sr": se_sr,
        # Bonferroni
        "alpha_bonferroni": alpha_bonf,
        "t_critical_bonferroni": t_bonf,
        "sr_min_bonferroni": sr_min_bonf,
        "sr_after_bonferroni_haircut": sr_haircut_bonf,
        "haircut_fraction_bonferroni": haircut_bonf,
        "passes_bonferroni": passes_bonf,
        # BH conservative
        "alpha_bh_conservative": alpha_bh_conservative,
        "t_critical_bh": t_bh,
        "sr_min_bh": sr_min_bh,
        "sr_after_bh_haircut": sr_haircut_bh,
        "haircut_fraction_bh": haircut_bh,
        "passes_bh": passes_bh,
        # E[max SR] based
        "e_max_sr_sharpe_std_1p0": e_max_sr_conservative,
        "e_max_sr_sharpe_std_0p5": e_max_sr_moderate,
        "sr_excess_over_emax_conservative": haircut_sr_vs_emax_conservative,
        "sr_excess_over_emax_moderate": haircut_sr_vs_emax_moderate,
    }


# ─── Test 4: Lo-MacKinlay Variance Ratio Test ────────────────────────────────

def variance_ratio_test(returns: np.ndarray, q: int) -> dict:
    """Lo-MacKinlay (1988) heteroskedasticity-robust variance ratio test.

    H0: returns follow a random walk (VR(q) = 1).
    VR > 1 suggests positive serial correlation (momentum).
    VR < 1 suggests negative serial correlation (mean reversion).

    Uses the heteroskedastic-robust statistic M2* from Lo & MacKinlay (1988).
    """
    T = len(returns)
    if T < 2 * q:
        return {"q": q, "vr": np.nan, "z_stat": np.nan, "p_value": np.nan}

    mu = float(np.mean(returns))

    # Variance of 1-period log-returns
    sigma2_1 = float(np.sum((returns - mu) ** 2) / T)

    # Variance of overlapping q-period sums
    # Use formula: 1/(q*T) * sum_{t=q}^{T} (sum_{j=0}^{q-1} r_{t-j} - q*mu)^2
    q_period_sums = np.array([
        np.sum(returns[t: t + q]) for t in range(T - q + 1)
    ])
    sigma2_q = float(np.sum((q_period_sums - q * mu) ** 2) / (q * T))

    vr = sigma2_q / sigma2_1 if sigma2_1 > 1e-12 else 1.0

    # Heteroskedastic-robust asymptotic variance (Lo & MacKinlay eq. A5)
    # delta(j) = sum_{t=j+1}^{T} (r_t - mu)^2 * (r_{t-j} - mu)^2 / sigma2_1^2 / T
    delta = np.zeros(q - 1)
    for j in range(1, q):
        r_forward = returns[j:]
        r_lagged = returns[:-j]
        numerator = float(np.sum((r_forward - mu) ** 2 * (r_lagged - mu) ** 2))
        delta[j - 1] = numerator / max(sigma2_1 ** 2, 1e-20) / T

    # phi*(q) = sum_{j=1}^{q-1} [2(q-j)/q]^2 * delta(j)
    phi_q = float(sum(
        (2.0 * (q - j) / q) ** 2 * delta[j - 1]
        for j in range(1, q)
    ))

    if phi_q < 1e-12:
        z_stat = 0.0
    else:
        z_stat = float((vr - 1.0) * np.sqrt(T) / np.sqrt(phi_q))

    p_value = float(2.0 * (1.0 - sci_stats.norm.cdf(abs(z_stat))))

    return {
        "q": q,
        "vr": float(vr),
        "z_stat": z_stat,
        "p_value": p_value,
        "rejects_rw": p_value < ALPHA,
        "interpretation": (
            "momentum (VR>1)" if vr > 1.0 else "mean-reversion (VR<1)"
        ),
    }


# ─── Test 5: Ljung-Box ───────────────────────────────────────────────────────

def ljung_box_test(returns: np.ndarray, max_lag: int = 12) -> dict:
    """Ljung-Box portmanteau test for serial autocorrelation.

    H0: no autocorrelation at lags 1 through max_lag.
    Significant autocorrelation = returns are predictable (could be good
    or could indicate microstructure artefacts).
    """
    n = len(returns)

    if HAS_STATSMODELS:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lb_result = acorr_ljungbox(returns, lags=list(range(1, max_lag + 1)), return_df=True)
        q_stats = lb_result["lb_stat"].values.tolist()
        p_values = lb_result["lb_pvalue"].values.tolist()
    else:
        # Manual implementation
        acf_vals = []
        for k in range(1, max_lag + 1):
            if k >= n:
                acf_vals.append(0.0)
            else:
                r = float(np.corrcoef(returns[k:], returns[:-k])[0, 1])
                acf_vals.append(r if np.isfinite(r) else 0.0)

        q_stats = []
        p_values = []
        for lag in range(1, max_lag + 1):
            q = float(n * (n + 2) * sum(
                acf_vals[j - 1] ** 2 / (n - j) for j in range(1, lag + 1)
            ))
            p = float(1.0 - sci_stats.chi2.cdf(q, df=lag))
            q_stats.append(q)
            p_values.append(p)

    # Individual lag ACF values
    acf_vals_out = []
    for k in range(1, max_lag + 1):
        if k >= n:
            acf_vals_out.append(0.0)
        else:
            r = float(np.corrcoef(returns[k:], returns[:-k])[0, 1])
            acf_vals_out.append(r if np.isfinite(r) else 0.0)

    # Significance threshold for ACF: ±1.96/sqrt(n)
    sig_band = 1.96 / np.sqrt(n)

    return {
        "q_stats": q_stats,
        "p_values": p_values,
        "acf_vals": acf_vals_out,
        "significance_band": float(sig_band),
        "lags": list(range(1, max_lag + 1)),
        "any_significant": any(p < ALPHA for p in p_values),
        "significant_lags": [
            lag for lag, p in zip(range(1, max_lag + 1), p_values) if p < ALPHA
        ],
    }


# ─── Test 6: Return Distribution Analysis ────────────────────────────────────

def distribution_analysis(returns: np.ndarray) -> dict:
    """Test return normality and fit alternative distributions.

    Tests: Jarque-Bera, Shapiro-Wilk, D'Agostino-Pearson K2.
    Fits: Gaussian, Student-t (via MLE).
    Computes AIC for model comparison.
    """
    n = len(returns)

    # Jarque-Bera
    jb_stat, jb_p = sci_stats.jarque_bera(returns)

    # Shapiro-Wilk (reliable for n < 5000)
    sw_stat, sw_p = sci_stats.shapiro(returns) if n <= 5000 else (np.nan, np.nan)

    # D'Agostino-Pearson omnibus test
    k2_stat, k2_p = sci_stats.normaltest(returns)

    # Anderson-Darling
    ad_result = sci_stats.anderson(returns, dist="norm")
    ad_stat = float(ad_result.statistic)
    # Critical value at 5% significance
    ad_5pct = float(ad_result.critical_values[2]) if len(ad_result.critical_values) > 2 else np.nan
    ad_rejects_5pct = bool(ad_stat > ad_5pct)

    # Fit Student-t via MLE
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t_df, t_loc, t_scale = sci_stats.t.fit(returns)

    # AIC comparison: Normal vs Student-t
    n_float = float(n)
    # Normal log-likelihood
    ll_norm = float(np.sum(sci_stats.norm.logpdf(returns, loc=np.mean(returns), scale=np.std(returns, ddof=1))))
    aic_norm = 2 * 2 - 2 * ll_norm  # 2 params (mu, sigma)

    # Student-t log-likelihood
    ll_t = float(np.sum(sci_stats.t.logpdf(returns, df=t_df, loc=t_loc, scale=t_scale)))
    aic_t = 2 * 3 - 2 * ll_t  # 3 params (df, loc, scale)

    # KS test vs Normal
    ks_stat, ks_p = sci_stats.kstest(
        returns,
        "norm",
        args=(float(np.mean(returns)), float(np.std(returns, ddof=1))),
    )

    return {
        "jarque_bera_stat": float(jb_stat),
        "jarque_bera_p": float(jb_p),
        "jarque_bera_rejects_normal": jb_p < ALPHA,
        "shapiro_wilk_stat": float(sw_stat) if not np.isnan(sw_stat) else None,
        "shapiro_wilk_p": float(sw_p) if not np.isnan(sw_p) else None,
        "shapiro_wilk_rejects_normal": (sw_p < ALPHA) if not np.isnan(sw_p) else None,
        "dagostino_k2_stat": float(k2_stat),
        "dagostino_k2_p": float(k2_p),
        "dagostino_rejects_normal": k2_p < ALPHA,
        "anderson_darling_stat": ad_stat,
        "anderson_darling_crit_5pct": ad_5pct,
        "anderson_darling_rejects_5pct": ad_rejects_5pct,
        "ks_stat": float(ks_stat),
        "ks_p": float(ks_p),
        "ks_rejects_normal": ks_p < ALPHA,
        "student_t_dof": float(t_df),
        "student_t_loc": float(t_loc),
        "student_t_scale": float(t_scale),
        "aic_normal": float(aic_norm),
        "aic_student_t": float(aic_t),
        "better_fit": "student_t" if aic_t < aic_norm else "normal",
        "aic_delta": float(aic_norm - aic_t),  # positive = t is better
    }


# ─── Test 7: Information Ratio vs BTC ────────────────────────────────────────

def information_ratio(
    strategy_returns: np.ndarray,
    benchmark_returns: np.ndarray,
    label: str = "BTC buy-and-hold",
) -> dict:
    """Information Ratio: measures genuine alpha generation vs benchmark.

    IR = E[r_active] / σ(r_active) × sqrt(PERIODS_PER_YEAR)
    where r_active = r_strategy - r_benchmark (active return).

    Also computes beta to BTC (to assess how much is levered beta vs alpha).
    """
    active = strategy_returns - benchmark_returns
    n = len(active)

    mean_active = float(np.mean(active))
    std_active = float(np.std(active, ddof=1))
    ir = float(mean_active / std_active * np.sqrt(PERIODS_PER_YEAR)) if std_active > 1e-10 else 0.0

    # Beta to benchmark via OLS
    bench_std = float(np.std(benchmark_returns, ddof=1))
    if bench_std > 1e-10:
        cov_mat = np.cov(strategy_returns, benchmark_returns, ddof=1)
        beta = float(cov_mat[0, 1] / cov_mat[1, 1])
    else:
        beta = 0.0

    # Alpha (Jensen's): E[r_strategy] - beta * E[r_benchmark]
    # Annualized
    alpha_weekly = float(np.mean(strategy_returns)) - beta * float(np.mean(benchmark_returns))
    alpha_annual = float(alpha_weekly * PERIODS_PER_YEAR)

    # R²
    if bench_std > 1e-10 and float(np.std(strategy_returns, ddof=1)) > 1e-10:
        r2 = float(np.corrcoef(strategy_returns, benchmark_returns)[0, 1] ** 2)
    else:
        r2 = 0.0

    # Benchmark sharpe
    bench_sharpe = float(
        np.mean(benchmark_returns) / float(np.std(benchmark_returns, ddof=1)) * np.sqrt(PERIODS_PER_YEAR)
    ) if bench_std > 1e-10 else 0.0

    # t-test for IR
    t_ir = float(ir / np.sqrt(PERIODS_PER_YEAR) * np.sqrt(n))  # = mean_active / (std_active / sqrt(n))
    p_ir = float(2 * (1 - sci_stats.norm.cdf(abs(t_ir))))

    return {
        "benchmark": label,
        "ir": ir,
        "t_stat_ir": t_ir,
        "p_value_ir": p_ir,
        "passes_5pct": p_ir < ALPHA,
        "beta_to_benchmark": beta,
        "alpha_annual": alpha_annual,
        "r_squared": r2,
        "benchmark_sharpe": bench_sharpe,
        "strategy_sharpe": float(
            np.mean(strategy_returns) / float(np.std(strategy_returns, ddof=1)) * np.sqrt(PERIODS_PER_YEAR)
        ),
        "mean_active_weekly": mean_active,
        "std_active_weekly": std_active,
    }


# ─── CPCV path returns extraction ────────────────────────────────────────────

def extract_cpcv_path_sharpes(
    weekly_returns: np.ndarray,
    n_groups: int = 6,
    k_test: int = 2,
    purge: int = 1,
    embargo: int = 2,
) -> list[float]:
    """Extract per-path Sharpe ratios from CPCV splits."""
    splits = generate_cpcv_splits(len(weekly_returns), n_groups, k_test, purge, embargo)
    path_sharpes = []
    for _, test_idx in splits:
        r = weekly_returns[test_idx]
        if len(r) < 2 or np.std(r) < 1e-10:
            path_sharpes.append(0.0)
        else:
            path_sharpes.append(float(np.mean(r) / np.std(r) * np.sqrt(PERIODS_PER_YEAR)))
    return path_sharpes


# ─── Plotting ────────────────────────────────────────────────────────────────

def _style_ax(ax, title, xlabel="", ylabel=""):
    ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9)
    ax.tick_params(labelsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_return_distribution(returns: np.ndarray, dist_result: dict, out_dir: Path) -> None:
    """Histogram + Normal + Student-t overlays with normality test annotations."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Return Distribution Analysis", fontsize=13, fontweight="bold")

    # Left: Histogram with fits
    ax = axes[0]
    n, bins, _ = ax.hist(returns, bins=30, density=True, alpha=0.6,
                         color="#4472C4", label="Observed returns", edgecolor="white")

    x = np.linspace(returns.min(), returns.max(), 200)
    mu, sigma = float(np.mean(returns)), float(np.std(returns, ddof=1))

    # Normal overlay
    ax.plot(x, sci_stats.norm.pdf(x, mu, sigma), "r-", linewidth=2,
            label=f"Normal fit (μ={mu:.4f}, σ={sigma:.4f})")

    # Student-t overlay
    t_df = dist_result["student_t_dof"]
    t_loc = dist_result["student_t_loc"]
    t_sc = dist_result["student_t_scale"]
    ax.plot(x, sci_stats.t.pdf(x, t_df, t_loc, t_sc), "g--", linewidth=2,
            label=f"Student-t fit (ν={t_df:.1f})")

    # Annotations
    stats_text = (
        f"JB test: stat={dist_result['jarque_bera_stat']:.2f}, "
        f"p={dist_result['jarque_bera_p']:.4f}\n"
        f"SW test: p={dist_result['shapiro_wilk_p']:.4f}\n"
        f"Skew={dist_result.get('skew', sci_stats.skew(returns)):.3f}, "
        f"Kurt={dist_result.get('kurt', sci_stats.kurtosis(returns, fisher=False)):.3f}\n"
        f"AIC: Normal={dist_result['aic_normal']:.1f}, t={dist_result['aic_student_t']:.1f}"
    )
    ax.text(0.03, 0.97, stats_text, transform=ax.transAxes, fontsize=7.5,
            verticalalignment="top", bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.7))

    ax.legend(fontsize=8)
    _style_ax(ax, "Weekly Return Distribution", "Log Return", "Density")

    # Right: QQ plot
    ax2 = axes[1]
    (osm, osr), (slope, intercept, r) = sci_stats.probplot(returns, dist="norm")
    ax2.scatter(osm, osr, s=12, alpha=0.6, color="#4472C4", label="Observed")
    line_x = np.array([min(osm), max(osm)])
    ax2.plot(line_x, slope * line_x + intercept, "r-", linewidth=2, label="Normal reference")
    ax2.text(0.05, 0.95, f"R² = {r**2:.4f}", transform=ax2.transAxes, fontsize=9,
             verticalalignment="top", bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.7))
    ax2.legend(fontsize=8)
    _style_ax(ax2, "Normal Q-Q Plot", "Theoretical Quantiles", "Sample Quantiles")

    plt.tight_layout()
    fig.savefig(out_dir / "01_return_distribution.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_acf(lb_result: dict, out_dir: Path) -> None:
    """Autocorrelation function bar chart with significance bands."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Autocorrelation Analysis", fontsize=13, fontweight="bold")

    lags = lb_result["lags"]
    acf_vals = lb_result["acf_vals"]
    sig_band = lb_result["significance_band"]
    p_values = lb_result["p_values"]

    # Left: ACF bar chart
    ax = axes[0]
    colors = ["#C00000" if abs(v) > sig_band else "#4472C4" for v in acf_vals]
    ax.bar(lags, acf_vals, color=colors, alpha=0.8, edgecolor="white")
    ax.axhline(sig_band, color="red", linestyle="--", linewidth=1, alpha=0.7, label=f"±{sig_band:.3f} (95% CI)")
    ax.axhline(-sig_band, color="red", linestyle="--", linewidth=1, alpha=0.7)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.legend(fontsize=8)
    _style_ax(ax, "ACF of Strategy Returns", "Lag (weeks)", "Autocorrelation")

    # Right: Ljung-Box cumulative Q statistic p-values
    ax2 = axes[1]
    ax2.plot(lags, p_values, "o-", color="#4472C4", markersize=5, linewidth=1.5)
    ax2.axhline(ALPHA, color="red", linestyle="--", linewidth=1.5, label=f"α = {ALPHA}")
    ax2.set_ylim(0, 1)
    ax2.fill_between(lags, 0, ALPHA, alpha=0.1, color="red", label="Rejection region")
    ax2.legend(fontsize=8)
    _style_ax(ax2, "Ljung-Box p-values", "Max Lag", "p-value")

    # Annotate significant lags
    for lag, p in zip(lags, p_values):
        if p < ALPHA:
            ax2.annotate(f"L{lag}", (lag, p), textcoords="offset points",
                         xytext=(3, 5), fontsize=7, color="red")

    plt.tight_layout()
    fig.savefig(out_dir / "02_acf_ljungbox.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_variance_ratio(vr_results: list[dict], out_dir: Path) -> None:
    """Variance ratio as a function of holding period q."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Variance Ratio Test (Lo-MacKinlay 1988)", fontsize=13, fontweight="bold")

    qs = [r["q"] for r in vr_results if not np.isnan(r["vr"])]
    vrs = [r["vr"] for r in vr_results if not np.isnan(r["vr"])]
    zs = [r["z_stat"] for r in vr_results if not np.isnan(r["z_stat"])]
    ps = [r["p_value"] for r in vr_results if not np.isnan(r["p_value"])]

    # Left: VR values
    ax = axes[0]
    colors = ["#C00000" if p < ALPHA else "#4472C4" for p in ps]
    ax.bar(qs, vrs, color=colors, alpha=0.8, edgecolor="white", width=0.6)
    ax.axhline(1.0, color="black", linewidth=1.5, linestyle="--", label="H0: VR = 1 (random walk)")
    for q, vr, p in zip(qs, vrs, ps):
        ax.text(q, vr + 0.01, f"p={p:.2f}", ha="center", fontsize=7.5,
                color="red" if p < ALPHA else "gray")
    ax.legend(fontsize=8)
    _style_ax(ax, "Variance Ratio VR(q)", "Holding Period q (weeks)", "VR(q)")

    # Right: Z-statistics
    ax2 = axes[1]
    z_critical = sci_stats.norm.ppf(1 - ALPHA / 2)
    bar_colors = ["#C00000" if abs(z) > z_critical else "#4472C4" for z in zs]
    ax2.bar(qs, zs, color=bar_colors, alpha=0.8, edgecolor="white", width=0.6)
    ax2.axhline(z_critical, color="red", linestyle="--", linewidth=1.5,
                label=f"±{z_critical:.2f} (95% CI)")
    ax2.axhline(-z_critical, color="red", linestyle="--", linewidth=1.5)
    ax2.axhline(0, color="black", linewidth=0.5)
    ax2.legend(fontsize=8)
    _style_ax(ax2, "VR Test Z-Statistics (heterosk.-robust)", "Holding Period q (weeks)", "Z-stat")

    plt.tight_layout()
    fig.savefig(out_dir / "03_variance_ratio.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_dsr_summary(dsr_result: dict, out_dir: Path) -> None:
    """DSR: observed SR vs E[max SR] at different sharpe_std assumptions."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Deflated Sharpe Ratio — Multiple Testing Correction", fontsize=13, fontweight="bold")

    observed = dsr_result["observed_sharpe"]
    results_by_std = dsr_result["results_by_sharpe_std"]
    std_vals = sorted(results_by_std.keys())
    e_max_vals = [results_by_std[s]["e_max_sharpe"] for s in std_vals]
    dsr_vals = [results_by_std[s]["deflated_sharpe"] for s in std_vals]
    p_vals = [results_by_std[s]["p_value"] for s in std_vals]

    # Left: Observed SR vs E[max SR] bars
    ax = axes[0]
    x = np.arange(len(std_vals))
    width = 0.35
    bars1 = ax.bar(x - width / 2, [observed] * len(std_vals), width,
                   color="#4472C4", alpha=0.8, label=f"Observed SR = {observed:.3f}")
    bars2 = ax.bar(x + width / 2, e_max_vals, width, color="#C00000", alpha=0.8,
                   label="E[max SR] under H0")
    ax.set_xticks(x)
    ax.set_xticklabels([f"σ_SR={s}" for s in std_vals], fontsize=9)
    ax.legend(fontsize=8)
    ax.axhline(0, color="black", linewidth=0.5)
    for i, (emax, p) in enumerate(zip(e_max_vals, p_vals)):
        color = "green" if p < ALPHA else "red"
        label = "PASS" if p < ALPHA else "FAIL"
        ax.text(i, max(observed, emax) + 0.05, f"{label}\np={p:.3f}",
                ha="center", fontsize=8, color=color, fontweight="bold")
    _style_ax(ax, f"Observed SR vs E[max SR] (N={dsr_result['n_trials']} trials)",
              "Assumed σ_SR across trials", "Annualized Sharpe Ratio")

    # Right: DSR z-scores
    ax2 = axes[1]
    bar_colors = ["#00B050" if p < ALPHA else "#C00000" for p in p_vals]
    ax2.bar(x, dsr_vals, color=bar_colors, alpha=0.8, edgecolor="white")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"σ_SR={s}" for s in std_vals], fontsize=9)
    ax2.axhline(sci_stats.norm.ppf(1 - ALPHA), color="black", linestyle="--",
                linewidth=1.5, label=f"z = {sci_stats.norm.ppf(1-ALPHA):.2f} (α={ALPHA})")
    ax2.legend(fontsize=8)
    _style_ax(ax2, "DSR Z-Score (positive = significant)",
              "Assumed σ_SR across trials", "DSR z-score")

    plt.tight_layout()
    fig.savefig(out_dir / "04_dsr_summary.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_equity_curves(
    prism_returns: np.ndarray,
    btc_returns: np.ndarray,
    dates,
    ir_result: dict,
    out_dir: Path,
) -> None:
    """Equity curve PRISM vs BTC with drawdown panel."""
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1.5, 1.5]})
    fig.suptitle("PRISM vs BTC Buy-and-Hold (In-Sample)", fontsize=13, fontweight="bold")

    date_idx = range(len(dates))
    prism_cum = np.exp(np.cumsum(prism_returns)) * NAV
    btc_cum = np.exp(np.cumsum(btc_returns)) * NAV

    # Panel 1: Equity curves
    ax = axes[0]
    ax.plot(date_idx, prism_cum, color="#4472C4", linewidth=1.5, label="PRISM (net of costs)")
    ax.plot(date_idx, btc_cum, color="#ED7D31", linewidth=1.5, alpha=0.8, label="BTC buy-and-hold")
    ax.axhline(NAV, color="gray", linestyle=":", linewidth=1)
    ax.set_ylabel("NAV ($)", fontsize=9)
    ax.legend(fontsize=8)
    text = (
        f"PRISM SR={ir_result['strategy_sharpe']:.2f}  "
        f"BTC SR={ir_result['benchmark_sharpe']:.2f}\n"
        f"IR={ir_result['ir']:.2f}  Beta={ir_result['beta_to_benchmark']:.2f}  "
        f"Alpha={ir_result['alpha_annual']*100:.1f}%/yr"
    )
    ax.text(0.02, 0.97, text, transform=ax.transAxes, fontsize=8,
            verticalalignment="top", bbox=dict(boxstyle="round", facecolor="lightblue", alpha=0.7))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel 2: Active returns (PRISM - BTC)
    ax2 = axes[1]
    active = prism_returns - btc_returns
    active_cum = np.exp(np.cumsum(active))
    ax2.plot(date_idx, active_cum, color="#70AD47", linewidth=1.5)
    ax2.axhline(1.0, color="gray", linestyle=":", linewidth=1)
    ax2.fill_between(date_idx, 1.0, active_cum,
                     where=active_cum >= 1.0, alpha=0.2, color="#70AD47")
    ax2.fill_between(date_idx, 1.0, active_cum,
                     where=active_cum < 1.0, alpha=0.2, color="red")
    ax2.set_ylabel("Active Return\n(PRISM/BTC)", fontsize=8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Panel 3: PRISM drawdown
    ax3 = axes[2]
    prism_nav = np.exp(np.cumsum(prism_returns))
    prism_hwm = np.maximum.accumulate(prism_nav)
    prism_dd = prism_nav / prism_hwm - 1.0
    ax3.fill_between(date_idx, prism_dd, 0, alpha=0.5, color="#C00000")
    ax3.plot(date_idx, prism_dd, color="#C00000", linewidth=1)
    ax3.axhline(-0.15, color="orange", linestyle="--", linewidth=1, alpha=0.8, label="-15%")
    ax3.axhline(-0.30, color="red", linestyle="--", linewidth=1, alpha=0.8, label="-30%")
    ax3.legend(fontsize=8, loc="lower left")
    ax3.set_ylabel("Drawdown", fontsize=8)
    ax3.set_xlabel("Rebalance Period", fontsize=9)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(out_dir / "05_equity_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_cpcv_paths(path_sharpes: list[float], out_dir: Path) -> None:
    """Bar chart of CPCV path Sharpes."""
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.suptitle("CPCV Path Sharpes (N=6, k=2, purge=1, embargo=2)", fontsize=12, fontweight="bold")

    n_paths = len(path_sharpes)
    colors = ["#00B050" if s > 0 else "#C00000" for s in path_sharpes]
    ax.bar(range(1, n_paths + 1), path_sharpes, color=colors, alpha=0.8, edgecolor="white")
    ax.axhline(0, color="black", linewidth=1)

    mean_s = float(np.mean(path_sharpes))
    ax.axhline(mean_s, color="#4472C4", linestyle="--", linewidth=1.5,
               label=f"Mean Sharpe = {mean_s:.3f}")

    # Harvey-Liu / Bonferroni reference SR_min
    # SR_min = t_bonferroni / sqrt(T_path/PERIODS_PER_YEAR)  — approximate
    # Each path has n/C(N,k) obs; with n~194, 15 paths => ~26 obs per path
    n_per_path = 194 // 15
    t_bonf_90 = float(sci_stats.norm.ppf(1 - ALPHA / (2 * N_TRIALS)))
    sr_min_bonf_path = t_bonf_90 / np.sqrt(n_per_path / PERIODS_PER_YEAR)
    ax.axhline(sr_min_bonf_path, color="red", linestyle=":", linewidth=1.2,
               label=f"Bonferroni min SR (N={N_TRIALS}) ≈ {sr_min_bonf_path:.2f}")

    n_pos = sum(1 for s in path_sharpes if s > 0)
    ax.text(0.02, 0.97, f"{n_pos}/{n_paths} paths positive ({100*n_pos/n_paths:.0f}%)\nMean = {mean_s:.3f}",
            transform=ax.transAxes, fontsize=9, verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8))

    ax.legend(fontsize=8)
    _style_ax(ax, "", "CPCV Path Index", "Annualized Sharpe Ratio")

    plt.tight_layout()
    fig.savefig(out_dir / "06_cpcv_paths.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_haircut_summary(hl_result: dict, out_dir: Path) -> None:
    """Visual summary of Harvey-Liu haircut at different corrections."""
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.suptitle("Harvey-Liu Haircut Sharpe — Multiple Testing Adjustments", fontsize=12, fontweight="bold")

    observed = hl_result["observed_sharpe"]
    categories = [
        "Observed SR",
        f"Bonferroni\n(α/{N_TRIALS}={ALPHA/N_TRIALS:.4f})",
        "BH-Conservative\n(Simes)",
        "E[max SR]\n(σ_SR=0.5)",
        "E[max SR]\n(σ_SR=1.0)",
    ]
    values = [
        observed,
        hl_result["sr_min_bonferroni"],
        hl_result["sr_min_bh"],
        hl_result["e_max_sr_sharpe_std_0p5"],
        hl_result["e_max_sr_sharpe_std_1p0"],
    ]

    colors = ["#4472C4", "#C00000", "#ED7D31", "#FFC000", "#FF0000"]
    bars = ax.bar(categories, values, color=colors, alpha=0.8, edgecolor="white")
    ax.axhline(observed, color="#4472C4", linestyle="--", linewidth=1.5,
               label=f"Observed SR = {observed:.3f}", alpha=0.6)

    for bar, val in zip(bars, values):
        passes = val <= observed
        label = "✓ SR > threshold" if passes else "✗ SR < threshold"
        color = "green" if passes else "red"
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{val:.3f}\n{label}", ha="center", va="bottom", fontsize=7.5,
                color=color, fontweight="bold")

    ax.legend(fontsize=9)
    _style_ax(ax, "", "Correction Method", "Sharpe Ratio / Threshold")

    plt.tight_layout()
    fig.savefig(out_dir / "07_haircut_summary.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ─── Summary report writer ───────────────────────────────────────────────────

def write_summary(
    ret_stats: dict,
    dsr_result: dict,
    spa_zero: dict,
    spa_btc: dict,
    spa_multi: dict,
    hl_result: dict,
    vr_results: list[dict],
    lb_result: dict,
    dist_result: dict,
    ir_result: dict,
    path_sharpes: list[float],
    out_dir: Path,
    is_start: str,
    is_end: str,
) -> None:
    """Write comprehensive summary to summary.txt."""
    lines = []

    def h(title):
        lines.append("=" * 72)
        lines.append(f"  {title}")
        lines.append("=" * 72)

    def s(title):
        lines.append("")
        lines.append(f"  {title}")
        lines.append("  " + "-" * (len(title) + 2))

    def f(key, val, note=""):
        note_str = f"  [{note}]" if note else ""
        if isinstance(val, float):
            lines.append(f"    {key:<45} {val:>12.6f}{note_str}")
        elif isinstance(val, bool):
            symbol = "PASS ✓" if val else "FAIL ✗"
            lines.append(f"    {key:<45} {symbol:>12}{note_str}")
        else:
            lines.append(f"    {key:<45} {str(val):>12}{note_str}")

    h("PRISM COMPREHENSIVE STATISTICAL RIGOR ANALYSIS")
    lines.append(f"  Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"  In-sample period: {is_start} to {is_end}")
    lines.append(f"  N observations (weekly): {ret_stats['n_obs']}")
    lines.append(f"  N trials (configs tested): {N_TRIALS}")
    lines.append(f"  Bootstrap reps: {N_BOOTSTRAP:,}")
    lines.append(f"  Bootstrap block length: {BLOCK_LENGTH} weeks")
    lines.append("")
    lines.append("  PURPOSE: Adversarial test — can PRISM's Sharpe survive multiple-")
    lines.append("  testing correction after 90 experimental configurations?")
    lines.append("  A result that only looks good because of data mining is worse")
    lines.append("  than no result at all.")

    s("0. BASIC RETURN STATISTICS")
    f("Annualized Sharpe", ret_stats["sharpe_annual"])
    f("CAGR", ret_stats["cagr"])
    f("Max Drawdown", ret_stats["max_drawdown"])
    f("Sortino Ratio", ret_stats["sortino"])
    f("Realized Vol (annualized)", ret_stats["std_weekly"] * np.sqrt(PERIODS_PER_YEAR))
    f("Mean weekly log-return", ret_stats["mean_weekly"])
    f("Std weekly log-return", ret_stats["std_weekly"])
    f("Skewness", ret_stats["skewness"])
    f("Kurtosis (actual, normal=3)", ret_stats["kurtosis_actual"])
    f("Kurtosis excess (normal=0)", ret_stats["kurtosis_excess"])
    f("Raw t-stat (no MT correction)", ret_stats["t_stat"])
    f("Raw p-value (one-sided)", ret_stats["p_value_raw"] / 2)

    s("1. DEFLATED SHARPE RATIO (Bailey & López de Prado 2014)")
    lines.append("    H0: Strategy Sharpe is indistinguishable from noise given")
    lines.append("    the number of trials. Tests if observed SR beats E[max SR]")
    lines.append("    that would arise by chance from N=90 configurations.")
    lines.append("")
    lines.append("    KEY SENSITIVITY: sharpe_std = cross-sectional SD of SR")
    lines.append("    estimates across all N=90 configs. We report multiple values.")
    lines.append("")
    f("Observed Sharpe", dsr_result["observed_sharpe"])
    f("SE(SR) — non-normality adjusted", dsr_result["se_sr"])
    f("N_trials", float(dsr_result["n_trials"]))
    f("N_obs", float(dsr_result["n_obs"]))
    lines.append("")

    for std_val, res in sorted(dsr_result["results_by_sharpe_std"].items()):
        lines.append(f"    --- sharpe_std = {std_val:.1f} ---")
        f(f"    E[max SR] under H0", res["e_max_sharpe"])
        f(f"    DSR z-score", res["deflated_sharpe"])
        f(f"    DSR p-value", res["p_value"])
        f(f"    Passes (p < {ALPHA})", res["passed"])
        lines.append("")

    lines.append("    INTERPRETATION:")
    lines.append("    • sharpe_std=1.0 (conservative): assumes SR variance across 90")
    lines.append("      configs spans ±1σ in annualized units. Most conservative.")
    lines.append("    • sharpe_std=0.5 (moderate): configs within ±0.5 SR of each other.")
    lines.append("    • sharpe_std=0.3 (optimistic): tight cluster of similar configs.")
    lines.append("    The CPCV path Sharpe std below provides an empirical anchor.")
    cpcv_std = float(np.std(path_sharpes))
    f("    CPCV path Sharpe std (empirical)", cpcv_std,
      "use as sharpe_std anchor")

    s("2. WHITE'S REALITY CHECK / SPA TEST (Hansen 2005)")
    lines.append("    H0: Strategy does not beat benchmark after accounting for")
    lines.append("    selection. Uses stationary block bootstrap (6-week blocks)")
    lines.append(f"    with {N_BOOTSTRAP:,} replications.")
    lines.append("")

    lines.append("    2a. Single model vs zero-return benchmark:")
    f("    Observed mean weekly excess return", spa_zero["observed_mean_excess"])
    f("    Test statistic (sqrt(T) × mean_excess)", spa_zero["observed_stat"])
    f("    Bootstrap p-value", spa_zero["p_value"])
    f("    Passes (p < 0.05)", spa_zero["passed"])
    lines.append("")

    lines.append("    2b. Single model vs BTC buy-and-hold benchmark:")
    f("    Observed mean weekly excess return", spa_btc["observed_mean_excess"])
    f("    Test statistic (sqrt(T) × mean_excess)", spa_btc["observed_stat"])
    f("    Bootstrap p-value", spa_btc["p_value"])
    f("    Passes (p < 0.05)", spa_btc["passed"])
    lines.append("")

    lines.append("    2c. Multi-model SPA test (15 CPCV paths as alternatives):")
    lines.append("    H0: max_k E[r_k] <= 0 across all 15 CPCV paths")
    f("    Observed max statistic", spa_multi["observed_max_stat"])
    f("    Bootstrap p-value", spa_multi["p_value"])
    f("    N paths", float(spa_multi["n_paths"]))
    f("    Passes (p < 0.05)", spa_multi["passed"])

    s("3. HARVEY-LIU HAIRCUT SHARPE (Harvey & Liu 2015)")
    lines.append("    Expresses the data-mining adjustment as an absolute threshold.")
    lines.append("    The observed SR must exceed the correction threshold to be credible.")
    lines.append("")
    f("Observed Sharpe", hl_result["observed_sharpe"])
    f("Observed t-stat", hl_result["t_obs"])
    f("SE(SR)", hl_result["se_sr"])
    lines.append("")
    lines.append("    Bonferroni correction (α/N = most conservative):")
    f(f"    Alpha adjusted (0.05/{N_TRIALS})", hl_result["alpha_bonferroni"])
    f("    t-critical (Bonferroni)", hl_result["t_critical_bonferroni"])
    f("    Minimum SR for significance", hl_result["sr_min_bonferroni"])
    f("    SR after haircut (obs - SR_min)", hl_result["sr_after_bonferroni_haircut"])
    f("    Passes Bonferroni", hl_result["passes_bonferroni"])
    lines.append("")
    lines.append("    Benjamini-Hochberg conservative (Simes inequality):")
    f("    Alpha adjusted (BH-conservative)", hl_result["alpha_bh_conservative"])
    f("    t-critical (BH)", hl_result["t_critical_bh"])
    f("    Minimum SR for significance", hl_result["sr_min_bh"])
    f("    SR after haircut (obs - SR_min)", hl_result["sr_after_bh_haircut"])
    f("    Passes BH", hl_result["passes_bh"])
    lines.append("")
    lines.append("    E[max SR] based (sharpe_std sensitivity):")
    f("    E[max SR] — sharpe_std=0.5", hl_result["e_max_sr_sharpe_std_0p5"])
    f("    SR excess above E[max] — σ_SR=0.5", hl_result["sr_excess_over_emax_moderate"])
    f("    E[max SR] — sharpe_std=1.0", hl_result["e_max_sr_sharpe_std_1p0"])
    f("    SR excess above E[max] — σ_SR=1.0", hl_result["sr_excess_over_emax_conservative"])

    s("4. LO-MACKINLAY VARIANCE RATIO TEST (Lo & MacKinlay 1988)")
    lines.append("    H0: Returns follow a random walk (VR(q) = 1 for all q).")
    lines.append("    VR > 1 → positive serial correlation (momentum).")
    lines.append("    VR < 1 → negative serial correlation (mean reversion).")
    lines.append("    Uses heteroskedasticity-robust Z-statistic.")
    lines.append("")
    lines.append(f"    {'q':>4}  {'VR(q)':>8}  {'Z-stat':>8}  {'p-value':>8}  {'Interpretation'}")
    lines.append(f"    {'-'*60}")
    for r in vr_results:
        if np.isnan(r["vr"]):
            lines.append(f"    {r['q']:>4}  {'N/A':>8}  {'N/A':>8}  {'N/A':>8}  Insufficient data")
        else:
            sig = " *" if r["rejects_rw"] else ""
            lines.append(
                f"    {r['q']:>4}  {r['vr']:>8.4f}  {r['z_stat']:>8.4f}  "
                f"{r['p_value']:>8.4f}  {r['interpretation']}{sig}"
            )
    lines.append("    (* = significant at 5% level)")
    lines.append("")
    lines.append("    NOTE: For a trend-following strategy, VR > 1 (positive autocorrelation)")
    lines.append("    in RETURNS is not necessarily the signal — the signal is in PRICES.")
    lines.append("    VR in strategy returns tests whether the sizing creates inadvertent")
    lines.append("    autocorrelation structure that could be an artefact.")

    s("5. LJUNG-BOX AUTOCORRELATION TEST (Ljung & Box 1978)")
    lines.append("    H0: No autocorrelation in strategy returns at lags 1-12.")
    lines.append(f"    Significance band: ±{lb_result['significance_band']:.4f} (≈ ±1.96/√T)")
    lines.append("")
    lines.append(f"    Any lag significant: {lb_result['any_significant']}")
    if lb_result["significant_lags"]:
        lines.append(f"    Significant lags: {lb_result['significant_lags']}")
    else:
        lines.append("    No lags significant at 5% level.")
    lines.append("")
    lines.append(f"    {'Lag':>4}  {'ACF':>8}  {'Q-stat':>8}  {'p-value':>8}")
    lines.append(f"    {'-'*36}")
    for lag, acf_v, q, p in zip(
        lb_result["lags"], lb_result["acf_vals"],
        lb_result["q_stats"], lb_result["p_values"]
    ):
        sig = " *" if p < ALPHA else ""
        lines.append(f"    {lag:>4}  {acf_v:>8.4f}  {q:>8.4f}  {p:>8.4f}{sig}")

    s("6. RETURN DISTRIBUTION ANALYSIS")
    lines.append("    Tests normality (affects reliability of Sharpe-based inference).")
    lines.append("    Heavy tails → SE(SR) is underestimated by normal approximation.")
    lines.append("")
    f("Jarque-Bera statistic", dist_result["jarque_bera_stat"])
    f("Jarque-Bera p-value", dist_result["jarque_bera_p"])
    f("Jarque-Bera rejects normality", dist_result["jarque_bera_rejects_normal"])
    if dist_result["shapiro_wilk_p"] is not None:
        f("Shapiro-Wilk statistic", dist_result["shapiro_wilk_stat"])
        f("Shapiro-Wilk p-value", dist_result["shapiro_wilk_p"])
        f("Shapiro-Wilk rejects normality", dist_result["shapiro_wilk_rejects_normal"])
    f("D'Agostino-Pearson K² stat", dist_result["dagostino_k2_stat"])
    f("D'Agostino-Pearson p-value", dist_result["dagostino_k2_p"])
    f("D'Agostino rejects normality", dist_result["dagostino_rejects_normal"])
    f("Anderson-Darling statistic", dist_result["anderson_darling_stat"])
    f("Anderson-Darling critical (5%)", dist_result["anderson_darling_crit_5pct"])
    f("Anderson-Darling rejects (5%)", dist_result["anderson_darling_rejects_5pct"])
    lines.append("")
    lines.append("    Student-t MLE fit:")
    f("    Degrees of freedom (ν)", dist_result["student_t_dof"])
    f("    AIC — Normal", dist_result["aic_normal"])
    f("    AIC — Student-t", dist_result["aic_student_t"])
    f("    ΔAIC (Normal - t, pos=t better)", dist_result["aic_delta"])
    f("    Better fit", dist_result["better_fit"])
    lines.append("")
    lines.append("    IMPLICATION: If Student-t provides better fit, the SE(SR) should")
    lines.append("    use the non-normality-adjusted formula (already done in DSR Test 1).")
    lines.append("    Heavy tails (ν < 10) suggest Sharpe-based inference is conservative")
    lines.append("    (underestimates true statistical uncertainty).")

    s("7. INFORMATION RATIO vs BTC BUY-AND-HOLD")
    lines.append("    Tests whether PRISM generates genuine alpha beyond levered BTC beta.")
    lines.append(f"    Benchmark: {ir_result['benchmark']}")
    lines.append("")
    f("Strategy Sharpe", ir_result["strategy_sharpe"])
    f("BTC Buy-and-Hold Sharpe", ir_result["benchmark_sharpe"])
    f("Information Ratio (annualized)", ir_result["ir"])
    f("IR t-statistic", ir_result["t_stat_ir"])
    f("IR p-value (one-sided)", ir_result["p_value_ir"] / 2)
    f("IR significant (p < 0.05)", ir_result["passes_5pct"])
    lines.append("")
    f("Beta to BTC", ir_result["beta_to_benchmark"])
    f("Jensen's Alpha (annualized)", ir_result["alpha_annual"])
    f("R² (variance explained by BTC)", ir_result["r_squared"])
    lines.append("")
    lines.append("    INTERPRETATION:")
    lines.append("    • IR > 0: strategy outperforms BTC on a risk-adjusted basis.")
    lines.append("    • Beta > 1: levered BTC beta — may not be genuine alpha.")
    lines.append("    • Beta < 0.5 + positive IR: genuine alpha generation.")
    if ir_result["beta_to_benchmark"] < 0.5:
        lines.append("    → Low beta to BTC — outperformance less likely to be levered beta.")
    elif ir_result["beta_to_benchmark"] > 1.0:
        lines.append("    → HIGH beta to BTC — investigate whether alpha survives beta adjustment.")
    lines.append("    • Jensen's alpha > 0 after beta adjustment is a stronger signal.")

    s("CPCV DISTRIBUTION SUMMARY")
    lines.append(f"    N paths: {len(path_sharpes)}")
    f("Mean path Sharpe", float(np.mean(path_sharpes)))
    f("Std path Sharpe", float(np.std(path_sharpes)))
    f("Min path Sharpe", float(np.min(path_sharpes)))
    f("Max path Sharpe", float(np.max(path_sharpes)))
    n_pos = sum(1 for s in path_sharpes if s > 0)
    lines.append(f"    Positive paths:   {n_pos}/{len(path_sharpes)} ({100*n_pos/len(path_sharpes):.0f}%)")
    lines.append(f"    Path Sharpes:     {[round(s, 3) for s in path_sharpes]}")

    s("CONSOLIDATED VERDICT")
    lines.append("")
    lines.append("    Test                                           Result")
    lines.append("    " + "-" * 60)

    # Collect all pass/fail
    sr = dsr_result["observed_sharpe"]

    dsr_05 = dsr_result["results_by_sharpe_std"].get(0.5, {})
    dsr_10 = dsr_result["results_by_sharpe_std"].get(1.0, {})
    dsr_03 = dsr_result["results_by_sharpe_std"].get(0.3, {})

    verdict_items = [
        ("Raw Sharpe significance (no MT)", ret_stats["p_value_raw"] < ALPHA),
        (f"DSR — sharpe_std=0.3 (optimistic)", dsr_03.get("passed", False)),
        (f"DSR — sharpe_std=0.5 (moderate)", dsr_05.get("passed", False)),
        (f"DSR — sharpe_std=1.0 (conservative)", dsr_10.get("passed", False)),
        ("SPA — vs zero benchmark", spa_zero["passed"]),
        ("SPA — vs BTC benchmark", spa_btc["passed"]),
        ("SPA — multi-model (CPCV paths)", spa_multi["passed"]),
        ("Haircut SR > 0 (Bonferroni)", hl_result["passes_bonferroni"]),
        ("Haircut SR > 0 (BH-conservative)", hl_result["passes_bh"]),
        ("No VR anomaly (RW not rejected)", not any(r.get("rejects_rw", False) for r in vr_results)),
        ("No significant autocorrelation", not lb_result["any_significant"]),
        ("IR vs BTC significant", ir_result["passes_5pct"]),
        ("CPCV 100% paths positive", n_pos == len(path_sharpes)),
    ]

    n_pass = sum(1 for _, result in verdict_items if result)
    for name, result in verdict_items:
        symbol = "PASS ✓" if result else "FAIL ✗"
        lines.append(f"    {name:<50} {symbol}")

    lines.append("")
    lines.append(f"    Overall: {n_pass}/{len(verdict_items)} tests passed")
    lines.append("")
    lines.append("  HONEST ASSESSMENT:")
    lines.append("  The conservative DSR (sharpe_std=1.0) and Bonferroni haircut are")
    lines.append("  designed to flag borderline results. A strategy genuinely above the")
    lines.append("  noise bar should pass the moderate DSR (sharpe_std=0.5) and the SPA")
    lines.append("  tests. Failing only the most conservative test (sharpe_std=1.0) is")
    lines.append("  consistent with a marginal but real edge. Failing moderate tests")
    lines.append("  would require re-examination of the research methodology.")
    lines.append("")
    lines.append("  The PBO=0.250 result from CPCV is trial-count-independent and")
    lines.append("  remains the primary overfitting diagnostic. DSR supplements it.")
    lines.append("")
    lines.append("  CAUTION: This is an IS backtest. These statistical tests assess")
    lines.append("  whether the IS Sharpe is consistent with a real signal, but do NOT")
    lines.append("  guarantee OOS performance. Paper trading for ≥4 weeks before any")
    lines.append("  capital deployment remains mandatory.")

    lines.append("")
    lines.append("=" * 72)

    with open(out_dir / "summary.txt", "w", encoding="utf-8") as f_out:
        f_out.write("\n".join(lines))

    print(f"Summary written to {out_dir / 'summary.txt'}")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    print("=" * 60)
    print("PRISM - Comprehensive Statistical Rigor Analysis")
    print("=" * 60)
    print(f"N_TRIALS = {N_TRIALS} (1 baseline + 89 autoresearch experiments)")
    print(f"N_BOOTSTRAP = {N_BOOTSTRAP:,}")
    print(f"arch available: {HAS_ARCH}")
    print(f"statsmodels available: {HAS_STATSMODELS}")
    print(f"Output directory: {OUT_DIR}")
    print()

    # ── Load data and run pipeline ──────────────────────────────────────────
    print("[1/8] Running full pipeline (IS data — first 80%)...")
    store = DataStore(DB_PATH)
    try:
        ohlcv = store.query("ohlcv_spot", symbol="BTC", start="2020-01-01", end="2030-01-01")
        if ohlcv.empty:
            print("ERROR: No OHLCV data found. Run 'uv run python -m src data backfill' first.")
            return

        all_dates = sorted(ohlcv.index.unique())
        is_cutoff_idx = int(len(all_dates) * IS_FRACTION)
        is_start = str(all_dates[0].date()) if hasattr(all_dates[0], "date") else str(all_dates[0])
        is_end = str(all_dates[is_cutoff_idx].date()) if hasattr(all_dates[is_cutoff_idx], "date") else str(all_dates[is_cutoff_idx])
        print(f"    IS period: {is_start} to {is_end}")

        fs = FeatureStore(store, DEFAULT_SYMBOLS, is_start, is_end)
        portfolio_returns, btc_returns, rebal_dates = run_pipeline_with_benchmark(fs, list(DEFAULT_SYMBOLS))
    finally:
        store.close()

    prism_arr = portfolio_returns.values.astype(float)
    btc_arr = btc_returns.values.astype(float)
    n_obs = len(prism_arr)
    print(f"    Pipeline complete. {n_obs} weekly observations.")

    # ── Basic statistics ────────────────────────────────────────────────────
    print("[2/8] Computing return statistics...")
    ret_stats = compute_return_stats(prism_arr)
    print(f"    Sharpe={ret_stats['sharpe_annual']:.3f}  CAGR={ret_stats['cagr']:.1%}  "
          f"MaxDD={ret_stats['max_drawdown']:.1%}  n={n_obs}")

    # ── Test 1: DSR ──────────────────────────────────────────────────────────
    print("[3/8] Deflated Sharpe Ratio...")
    dsr_result = deflated_sharpe_ratio(
        observed_sharpe=ret_stats["sharpe_annual"],
        n_trials=N_TRIALS,
        n_obs=n_obs,
        skewness=ret_stats["skewness"],
        kurtosis_actual=ret_stats["kurtosis_actual"],
        sharpe_std_values=[0.3, 0.5, 1.0],
    )
    for std_val, res in sorted(dsr_result["results_by_sharpe_std"].items()):
        status = "PASS" if res["passed"] else "FAIL"
        print(f"    σ_SR={std_val}: E[max SR]={res['e_max_sharpe']:.3f}  "
              f"DSR={res['deflated_sharpe']:.3f}  p={res['p_value']:.4f}  [{status}]")

    # ── Test 2: SPA ──────────────────────────────────────────────────────────
    print(f"[4/8] SPA test (bootstrap n={N_BOOTSTRAP:,})...")
    spa_zero = spa_test(prism_arr, None, label="zero")
    print(f"    vs zero: stat={spa_zero['observed_stat']:.3f}  p={spa_zero['p_value']:.4f}  "
          f"[{'PASS' if spa_zero['passed'] else 'FAIL'}]")

    spa_btc = spa_test(prism_arr, btc_arr, label="BTC buy-and-hold")
    print(f"    vs BTC:  stat={spa_btc['observed_stat']:.3f}  p={spa_btc['p_value']:.4f}  "
          f"[{'PASS' if spa_btc['passed'] else 'FAIL'}]")

    spa_multi = spa_test_multi_model(prism_arr, n_bootstrap=N_BOOTSTRAP)
    print(f"    multi:   max_stat={spa_multi['observed_max_stat']:.3f}  "
          f"p={spa_multi['p_value']:.4f}  [{'PASS' if spa_multi['passed'] else 'FAIL'}]")

    # ── Test 3: Harvey-Liu ───────────────────────────────────────────────────
    print("[5/8] Harvey-Liu haircut...")
    hl_result = harvey_liu_haircut(
        observed_sharpe=ret_stats["sharpe_annual"],
        n_obs=n_obs,
        n_trials=N_TRIALS,
        skewness=ret_stats["skewness"],
        kurtosis_actual=ret_stats["kurtosis_actual"],
    )
    print(f"    t_obs={hl_result['t_obs']:.3f}  "
          f"SR_min_bonf={hl_result['sr_min_bonferroni']:.3f}  "
          f"SR_min_BH={hl_result['sr_min_bh']:.3f}")

    # ── Test 4: Variance Ratio ───────────────────────────────────────────────
    print("[6/8] Variance ratio tests...")
    vr_horizons = [2, 4, 8, 13, 26]
    vr_results = [variance_ratio_test(prism_arr, q) for q in vr_horizons]
    for r in vr_results:
        if not np.isnan(r["vr"]):
            sig = " *" if r["rejects_rw"] else ""
            print(f"    q={r['q']:>2}: VR={r['vr']:.4f}  Z={r['z_stat']:.3f}  "
                  f"p={r['p_value']:.4f}{sig}  ({r['interpretation']})")

    # ── Test 5: Ljung-Box ────────────────────────────────────────────────────
    print("[7/8] Ljung-Box autocorrelation...")
    lb_result = ljung_box_test(prism_arr, max_lag=12)
    if lb_result["any_significant"]:
        print(f"    SIGNIFICANT autocorrelation at lags: {lb_result['significant_lags']}")
    else:
        print("    No significant autocorrelation (lags 1-12).")

    # ── Test 6 & 7: Distribution + IR ───────────────────────────────────────
    print("[8/8] Distribution analysis + Information Ratio...")
    dist_result = distribution_analysis(prism_arr)
    dist_result["skew"] = ret_stats["skewness"]
    dist_result["kurt"] = ret_stats["kurtosis_actual"]
    print(f"    JB p={dist_result['jarque_bera_p']:.4f}  "
          f"t-dof={dist_result['student_t_dof']:.1f}  "
          f"Better fit: {dist_result['better_fit']}")

    ir_result = information_ratio(prism_arr, btc_arr, label="BTC buy-and-hold")
    print(f"    IR={ir_result['ir']:.3f}  Beta={ir_result['beta_to_benchmark']:.3f}  "
          f"Alpha_annual={ir_result['alpha_annual']:.1%}  p={ir_result['p_value_ir']:.4f}")

    # ── CPCV path Sharpes ───────────────────────────────────────────────────
    path_sharpes = extract_cpcv_path_sharpes(prism_arr)
    n_pos = sum(1 for s in path_sharpes if s > 0)
    print(f"    CPCV: {n_pos}/{len(path_sharpes)} paths positive, "
          f"mean={np.mean(path_sharpes):.3f}, std={np.std(path_sharpes):.3f}")

    # ── Plots ────────────────────────────────────────────────────────────────
    print("Generating charts...")
    plot_return_distribution(prism_arr, dist_result, OUT_DIR)
    plot_acf(lb_result, OUT_DIR)
    plot_variance_ratio(vr_results, OUT_DIR)
    plot_dsr_summary(dsr_result, OUT_DIR)
    plot_equity_curves(prism_arr, btc_arr, rebal_dates, ir_result, OUT_DIR)
    plot_cpcv_paths(path_sharpes, OUT_DIR)
    plot_haircut_summary(hl_result, OUT_DIR)
    print("    Charts saved.")

    # ── Summary ──────────────────────────────────────────────────────────────
    print("Writing summary.txt...")
    write_summary(
        ret_stats=ret_stats,
        dsr_result=dsr_result,
        spa_zero=spa_zero,
        spa_btc=spa_btc,
        spa_multi=spa_multi,
        hl_result=hl_result,
        vr_results=vr_results,
        lb_result=lb_result,
        dist_result=dist_result,
        ir_result=ir_result,
        path_sharpes=path_sharpes,
        out_dir=OUT_DIR,
        is_start=is_start,
        is_end=is_end,
    )

    print()
    print("=" * 60)
    print("DONE. Review analysis/statistical_rigor/summary.txt")
    print("=" * 60)


if __name__ == "__main__":
    main()
