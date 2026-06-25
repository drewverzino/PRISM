"""Combinatorial Purged Cross-Validation (CPCV).

Generates C(N, k) = C(6, 2) = 15 train-test combinations from contiguous
time blocks, with purge and embargo windows to prevent lookahead leakage
across the train/test boundary.

⚠️ SCOPE CAVEAT (be honest about this): `run_cpcv` operates on an ALREADY-COMPUTED
portfolio return series and computes a Sharpe on each test-block combination —
the `train_idx` is built but NOT used (line 288), i.e. nothing is retrained per
fold. So "15/15 positive" measures SUBSAMPLE STABILITY across time-block
combinations (no third of the timeline carries the result), NOT out-of-sample
generalization of a model refit on each train fold. For per-fold retraining, see
walk_forward.py (WFCV), which re-runs the full pipeline per fold.

Each CPCV path produces an OOS Sharpe ratio. The strategy passes if ≥60%
of paths show positive Sharpe after costs.

Embargo default is 2 observations (2 weeks for weekly data) per López de
Prado's heuristic h ≈ 0.01 × T.  For T ≈ 200 weekly observations this
gives h = 2, providing a conservative buffer against autocorrelation
leakage without excessively shrinking the training set.

Reference: López de Prado, *Advances in Financial Machine Learning*, Ch. 12.
           CLAUDE.md §Validation layer.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd


def generate_cpcv_splits(
    n_obs: int,
    n_groups: int = 6,
    k_test: int = 2,
    purge: int = 1,
    embargo: int = 2,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate all CPCV train/test index splits.

    Parameters
    ----------
    n_obs:
        Total number of observations (weekly returns).
    n_groups:
        Number of contiguous time groups. Default 6.
    k_test:
        Number of groups held out for testing per split. Default 2.
    purge:
        Number of observations to purge at each train/test boundary.
    embargo:
        Number of observations embargoed after each test group.

    Returns
    -------
    list[tuple[np.ndarray, np.ndarray]]
        List of (train_indices, test_indices) pairs.
        Length = C(n_groups, k_test).
    """
    indices = np.arange(n_obs)
    group_size = n_obs // n_groups
    groups = []
    for g in range(n_groups):
        start = g * group_size
        end = start + group_size if g < n_groups - 1 else n_obs
        groups.append(indices[start:end])

    splits = []
    for test_combo in combinations(range(n_groups), k_test):
        test_set = set()
        purge_set = set()

        for g_idx in test_combo:
            test_set.update(groups[g_idx].tolist())
            # Purge: observations immediately before test group
            g_start = groups[g_idx][0]
            for p in range(1, purge + 1):
                if g_start - p >= 0:
                    purge_set.add(g_start - p)
            # Embargo: observations immediately after test group
            g_end = groups[g_idx][-1]
            for e in range(1, embargo + 1):
                if g_end + e < n_obs:
                    purge_set.add(g_end + e)

        excluded = test_set | purge_set
        train_idx = np.array(sorted(set(range(n_obs)) - excluded))
        test_idx = np.array(sorted(test_set))
        splits.append((train_idx, test_idx))

    return splits


def _annualized_sharpe(returns: np.ndarray, periods_per_year: float = 52.0) -> float:
    """Compute annualized Sharpe from a return series."""
    if len(returns) < 2 or np.std(returns) < 1e-10:
        return 0.0
    return float(np.mean(returns) / np.std(returns) * np.sqrt(periods_per_year))


def run_book_cpcv(
    book_scores: pd.DataFrame,
    close_panel: pd.DataFrame,
    ic_horizon: int,
    n_groups: int = 6,
    k_test: int = 2,
    purge: int = 1,
    embargo: int = 2,
    pass_rate_threshold: float = 0.50,
) -> dict:
    """Per-book CPCV gate: IC-based cross-validation for a single signal book.

    Unlike the portfolio CPCV (which measures Sharpe on combined returns),
    this operates on raw Spearman IC of the book signal vs. h-day forward
    returns.  A path is "positive" if IC > 0 on the test fold.

    This answers: "does this book have genuine predictive content across
    time, independent of the other books?"  A book can pass portfolio CPCV
    but fail here if its edge is driven by one book masking another.

    Also computes:
      - IC distribution: fraction of assets with positive mean IC (flag if <60%)
      - Concentration: fraction of total |IC| from the top-3 assets (flag if >50%)

    Parameters
    ----------
    book_scores:
        Book signal DataFrame, shape (dates × symbols), values in (-1, +1).
    close_panel:
        Close price panel aligned to book_scores dates.
    ic_horizon:
        Forward return horizon in days (TF=5, CT=21, FC=7 per spec).
    n_groups:
        CPCV groups. Default 6.
    k_test:
        Test groups per split. Default 2.
    purge:
        Purge window in observations (weekly). Default 1.
    embargo:
        Embargo window in observations (weekly). Default 2.
    pass_rate_threshold:
        Fraction of positive-IC paths required to pass. Default 0.50.
        (Per-book threshold is lower than the portfolio 0.60 because
        individual books have lower IC than the combined strategy.)

    Returns
    -------
    dict
        ``path_ics``: mean Spearman IC per CPCV path.
        ``positive_paths``: count of paths with IC > 0.
        ``total_paths``: total paths (15 for N=6, k=2).
        ``pass_rate``: fraction of positive paths.
        ``passed``: True if pass_rate >= pass_rate_threshold.
        ``mean_ic``: mean across paths.
        ``std_ic``: std across paths.
        ``ic_by_asset``: mean IC per asset (full period, not CPCV).
        ``pct_assets_positive_ic``: fraction of assets with positive full-period IC.
        ``ic_distribution_ok``: True if pct_assets_positive_ic >= 0.60.
        ``top3_ic_fraction``: fraction of total |IC| attributed to top-3 assets.
        ``concentration_ok``: True if top3_ic_fraction <= 0.50.
    """
    # Align book scores and forward returns on common dates
    fwd_returns = close_panel.pct_change(ic_horizon).shift(-ic_horizon)
    common_dates = book_scores.index.intersection(fwd_returns.index)
    scores = book_scores.loc[common_dates]
    fwds = fwd_returns.loc[common_dates]
    symbols = [s for s in scores.columns if s in fwds.columns]

    # Resample to weekly (take every 5th row) to reduce autocorrelation and
    # align with the portfolio CPCV's weekly observation cadence
    weekly_idx = np.arange(0, len(common_dates), 5)
    scores_w = scores.iloc[weekly_idx]
    fwds_w = fwds.iloc[weekly_idx]
    n_obs = len(scores_w)

    if n_obs < n_groups * 2:
        return {
            "path_ics": [], "positive_paths": 0, "total_paths": 0,
            "pass_rate": 0.0, "passed": False, "mean_ic": 0.0, "std_ic": 0.0,
            "ic_by_asset": {}, "pct_assets_positive_ic": 0.0,
            "ic_distribution_ok": False, "top3_ic_fraction": 1.0,
            "concentration_ok": False,
        }

    splits = generate_cpcv_splits(n_obs, n_groups, k_test, purge, embargo)

    path_ics: list[float] = []
    for _, test_idx in splits:
        s_test = scores_w.iloc[test_idx]
        f_test = fwds_w.iloc[test_idx]
        fold_ics: list[float] = []
        for sym in symbols:
            sig = s_test[sym].dropna()
            fwd = f_test[sym].reindex(sig.index).dropna()
            common = sig.index.intersection(fwd.index)
            if len(common) < 5:
                continue
            from scipy.stats import spearmanr
            rho, _ = spearmanr(sig.loc[common].values, fwd.loc[common].values)
            if not np.isnan(rho):
                fold_ics.append(rho)
        path_ics.append(float(np.mean(fold_ics)) if fold_ics else 0.0)

    positive = sum(1 for ic in path_ics if ic > 0)
    total = len(path_ics)
    pass_rate = positive / total if total > 0 else 0.0

    # Full-period IC distribution (not CPCV — diagnostic only)
    from scipy.stats import spearmanr as _sp
    ic_by_asset: dict[str, float] = {}
    for sym in symbols:
        sig = scores[sym].dropna()
        fwd = fwds[sym].reindex(sig.index).dropna()
        common = sig.index.intersection(fwd.index)
        if len(common) < 30:
            continue
        rho, _ = _sp(sig.loc[common].values, fwd.loc[common].values)
        if not np.isnan(rho):
            ic_by_asset[sym] = float(rho)

    pct_positive = (
        sum(1 for v in ic_by_asset.values() if v > 0) / len(ic_by_asset)
        if ic_by_asset else 0.0
    )

    # Concentration: top-3 assets' share of total |IC|
    abs_ics = sorted(abs(v) for v in ic_by_asset.values())[::-1]
    total_abs_ic = sum(abs_ics)
    top3_frac = sum(abs_ics[:3]) / total_abs_ic if total_abs_ic > 1e-8 else 1.0

    return {
        "path_ics": path_ics,
        "positive_paths": positive,
        "total_paths": total,
        "pass_rate": pass_rate,
        "passed": pass_rate >= pass_rate_threshold,
        "mean_ic": float(np.mean(path_ics)) if path_ics else 0.0,
        "std_ic": float(np.std(path_ics)) if path_ics else 0.0,
        "ic_by_asset": ic_by_asset,
        "pct_assets_positive_ic": pct_positive,
        "ic_distribution_ok": pct_positive >= 0.60,
        "top3_ic_fraction": top3_frac,
        "concentration_ok": top3_frac <= 0.50,
    }


def run_cpcv(
    weekly_returns: pd.Series,
    n_groups: int = 6,
    k_test: int = 2,
    purge: int = 1,
    embargo: int = 2,
    cost_per_period: float = 0.0,
    periods_per_year: float = 52.0,
) -> dict:
    """Run CPCV and return path-level Sharpe ratios.

    Parameters
    ----------
    weekly_returns:
        Portfolio-level weekly log returns (single Series, already net of
        position sizing).  Index: date strings or integers.
    n_groups:
        Number of time groups. Default 6.
    k_test:
        Test groups per split. Default 2.
    purge:
        Purge window (observations). Default 1.
    embargo:
        Embargo window (observations). Default 1.
    cost_per_period:
        Flat cost deducted from each period's return (e.g., 0.0012 for 12 bps).
    periods_per_year:
        Number of periods per year for annualization. Default 52.0 for weekly
        returns; use 252.0 for daily returns.

    Returns
    -------
    dict
        ``path_sharpes``: list of annualized Sharpe per path.
        ``positive_paths``: count of paths with Sharpe > 0.
        ``total_paths``: total number of paths (15 for N=6, k=2).
        ``pass_rate``: fraction of positive paths.
        ``passed``: True if pass_rate >= 0.60.
        ``mean_sharpe``: mean across paths.
        ``std_sharpe``: std across paths.
    """
    values = weekly_returns.values
    n_obs = len(values)
    splits = generate_cpcv_splits(n_obs, n_groups, k_test, purge, embargo)

    path_sharpes = []
    for train_idx, test_idx in splits:
        test_rets = values[test_idx] - cost_per_period
        sharpe = _annualized_sharpe(test_rets, periods_per_year=periods_per_year)
        path_sharpes.append(sharpe)

    positive = sum(1 for s in path_sharpes if s > 0)
    total = len(path_sharpes)
    pass_rate = positive / total if total > 0 else 0.0

    return {
        "path_sharpes": path_sharpes,
        "positive_paths": positive,
        "total_paths": total,
        "pass_rate": pass_rate,
        "passed": pass_rate >= 0.60,
        "mean_sharpe": float(np.mean(path_sharpes)),
        "std_sharpe": float(np.std(path_sharpes)),
    }
