"""Combinatorial Purged Cross-Validation (CPCV).

Generates C(N, k) = C(6, 2) = 15 train-test combinations from contiguous
time blocks, with purge and embargo windows to prevent lookahead leakage
across the train/test boundary.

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


def run_cpcv(
    weekly_returns: pd.Series,
    n_groups: int = 6,
    k_test: int = 2,
    purge: int = 1,
    embargo: int = 2,
    cost_per_period: float = 0.0,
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
        sharpe = _annualized_sharpe(test_rets)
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
