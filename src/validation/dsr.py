"""Deflated Sharpe Ratio (DSR).

Adjusts the observed Sharpe ratio for the number of trials (configurations)
explored during research. More trials → higher chance of finding a spurious
Sharpe by luck → DSR deflates accordingly.

Pass threshold: p-value < 0.05 (reject H0 that Sharpe is drawn from noise).

Reference: Bailey & López de Prado (2014),
           "The Deflated Sharpe Ratio: Correcting for Selection Bias,
            Backtest Overfitting, and Non-Normality."
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def deflated_sharpe_ratio(
    observed_sharpe: float,
    n_trials: int,
    n_obs: int,
    sharpe_std: float = 1.0,
    skewness: float = 0.0,
    kurtosis: float = 3.0,
) -> dict:
    """Compute the Deflated Sharpe Ratio and its p-value.

    Parameters
    ----------
    observed_sharpe:
        Annualized Sharpe ratio of the strategy (after costs).
    n_trials:
        Number of independent strategy configurations tested.
        Every parameter sweep, signal variant, or threshold change counts.
    n_obs:
        Number of independent return observations (e.g., 208 weekly).
    sharpe_std:
        Standard deviation of Sharpe estimates across trials.
        Default 1.0 (conservative assumption when only one config tested).
    skewness:
        Skewness of the return distribution. Default 0.0.
    kurtosis:
        Kurtosis of the return distribution. Default 3.0 (normal).

    Returns
    -------
    dict
        ``expected_max_sharpe``: E[max(SR)] under null given n_trials.
        ``deflated_sharpe``: SR adjusted for multiple testing.
        ``p_value``: probability of observing this DSR under the null.
        ``passed``: True if p_value < 0.05.
        ``n_trials``: input trial count (for audit).
        ``n_obs``: input observation count.
    """
    if n_obs < 5 or n_trials < 1:
        return {
            "expected_max_sharpe": 0.0,
            "deflated_sharpe": 0.0,
            "p_value": 1.0,
            "passed": False,
            "n_trials": n_trials,
            "n_obs": n_obs,
        }

    # Expected maximum Sharpe under null (Euler-Mascheroni approximation)
    # E[max(SR)] ≈ sharpe_std × [(1 - γ) × Φ⁻¹(1 - 1/N) + γ × Φ⁻¹(1 - 1/(N×e))]
    # Simplified: E[max] ≈ sqrt(2 × ln(N)) × sharpe_std for large N
    if n_trials > 1:
        e_max_sharpe = sharpe_std * np.sqrt(2.0 * np.log(n_trials))
    else:
        e_max_sharpe = 0.0

    # Standard error of Sharpe estimate, adjusted for non-normality
    # SE(SR) = sqrt((1 + 0.5 × SR² - skew × SR + (kurt-3)/4 × SR²) / (n-1))
    sr = observed_sharpe
    se_sr = np.sqrt(
        (1 + 0.5 * sr**2 - skewness * sr + (kurtosis - 3) / 4 * sr**2)
        / max(n_obs - 1, 1)
    )

    # Deflated Sharpe = (observed - E[max]) / SE
    if se_sr < 1e-10:
        dsr = 0.0
    else:
        dsr = (sr - e_max_sharpe) / se_sr

    # One-sided p-value: P(SR > observed | null)
    p_value = 1.0 - stats.norm.cdf(dsr)

    return {
        "expected_max_sharpe": float(e_max_sharpe),
        "deflated_sharpe": float(dsr),
        "p_value": float(p_value),
        "passed": p_value < 0.05,
        "n_trials": n_trials,
        "n_obs": n_obs,
    }
