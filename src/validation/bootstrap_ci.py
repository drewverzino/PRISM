"""Stationary bootstrap confidence interval for annualised Sharpe ratio.

Uses the Politis & Romano (1994) stationary bootstrap via the ``arch``
package to compute a non-parametric confidence interval that respects
the serial dependence structure in weekly returns.

This is a SUPPLEMENTARY diagnostic — not a validation gate.  The CPCV +
PBO + DSR gates remain the formal decision framework.  The bootstrap CI
provides an honest uncertainty range around the point Sharpe estimate,
accounting for crypto's typical non-normality (negative skewness, excess
kurtosis ≈ 3-8 for weekly data).

Parameters
----------
block_length : int
    Expected geometric block length for the stationary bootstrap.
    Default 6 weeks — optimal for weekly crypto returns where
    autocorrelation decays within 4-8 weeks.

n_reps : int
    Number of bootstrap replications.  Default 10,000 for stable CI
    estimation.  Can be reduced to 1,000 for quick diagnostics.

Reference
---------
Politis & Romano (1994), *JASA*.
Harvey, Leybourne & Sollis (2023, *J Financial Econometrics*).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

try:
    from arch.bootstrap import StationaryBootstrap

    HAS_ARCH = True
except ImportError:
    HAS_ARCH = False


def _annualised_sharpe(returns: np.ndarray, periods_per_year: float = 52.0) -> float:
    """Compute annualised Sharpe from a return array."""
    if len(returns) < 2:
        return 0.0
    std = np.std(returns, ddof=1)
    if std < 1e-10:
        return 0.0
    return float(np.mean(returns) / std * np.sqrt(periods_per_year))


def sharpe_bootstrap_ci(
    weekly_returns: pd.Series | np.ndarray,
    n_reps: int = 10_000,
    block_length: int = 6,
    ci_level: float = 0.95,
    seed: int = 42,
    periods_per_year: float = 52.0,
) -> dict:
    """Compute bootstrap CI for annualised Sharpe ratio.

    Parameters
    ----------
    weekly_returns:
        Portfolio-level returns (weekly or daily).
    n_reps:
        Number of bootstrap replications.
    block_length:
        Expected geometric block length (in observation units).
        Default 6 for weekly data (~6 weeks). For daily data, use
        ~30 (approximately 6 weeks of trading days).
    ci_level:
        Confidence level for the interval.  Default 0.95 (95% CI).
    seed:
        Random seed for reproducibility.
    periods_per_year:
        Annualisation factor. 52 for weekly, 252 for daily.

    Returns
    -------
    dict
        ``point_sharpe``: annualised Sharpe on the original series.
        ``ci_lower``: lower bound of the CI.
        ``ci_upper``: upper bound of the CI.
        ``ci_level``: the confidence level used.
        ``n_reps``: replications performed.
        ``block_length``: block length used.

    Raises
    ------
    ImportError
        If the ``arch`` package is not installed.
    """
    if not HAS_ARCH:
        raise ImportError(
            "The 'arch' package is required for bootstrap CI.  "
            "Install it with: uv pip install 'arch>=7.0'"
        )

    values = np.asarray(weekly_returns, dtype=float)
    point_sharpe = _annualised_sharpe(values, periods_per_year=periods_per_year)

    bs = StationaryBootstrap(block_length, values, seed=seed)
    sharpe_samples = []

    for pos_data, _kw_data in bs.bootstrap(n_reps):
        sample = pos_data[0]
        sharpe_samples.append(_annualised_sharpe(sample.ravel(), periods_per_year=periods_per_year))

    sharpe_array = np.array(sharpe_samples)
    alpha = 1.0 - ci_level
    ci_lower = float(np.percentile(sharpe_array, 100 * alpha / 2))
    ci_upper = float(np.percentile(sharpe_array, 100 * (1 - alpha / 2)))

    return {
        "point_sharpe": point_sharpe,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "passed": ci_lower > 0,
        "ci_level": ci_level,
        "n_reps": n_reps,
        "block_length": block_length,
    }
