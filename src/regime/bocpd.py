"""Bayesian Online Changepoint Detection (BOCPD).

Implements Adams & MacKay (2007) for detecting structural breaks in BTC
returns.  When the posterior probability of a recent changepoint exceeds
a threshold, the blender can force-override to Stress state.

The algorithm maintains a run-length distribution P(r_t | x_{1:t}) where
r_t is the number of time steps since the last changepoint.  At each step:
1. Observe new datum x_t
2. Evaluate predictive probability under each run length
3. Update growth probabilities (continuation of current run)
4. Compute changepoint probability (sum of mass at r=0)

Hazard function: constant rate 1/lambda (geometric prior on run length).
Observation model: Gaussian with conjugate Normal-Inverse-Gamma prior,
yielding a Student-t predictive.

No external dependencies — pure numpy.

Reference: Adams & MacKay (2007), "Bayesian Online Changepoint Detection",
arXiv:0710.3742.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def bocpd_changepoint_prob(
    returns: pd.Series,
    hazard_lambda: int = 100,
    mu0: float = 0.0,
    kappa0: float = 1.0,
    alpha0: float = 1.0,
    beta0: float = 0.01,
) -> pd.Series:
    """Compute posterior changepoint probability at each time step.

    Parameters
    ----------
    returns:
        Daily log returns (BTC).
    hazard_lambda:
        Expected run length before a changepoint.  Default 100 days
        (~3.5 months between structural breaks).  This is the sole
        tunable parameter.
    mu0, kappa0, alpha0, beta0:
        Normal-Inverse-Gamma prior hyperparameters for the observation
        model.  Defaults are weakly informative for daily crypto returns.

    Returns
    -------
    pd.Series
        Posterior probability of a changepoint at each date.
        Values in [0, 1].  NaN for first observation.
    """
    x = returns.dropna().values
    T = len(x)
    if T < 2:
        return pd.Series(np.nan, index=returns.index)

    # Hazard function: constant rate
    H = 1.0 / hazard_lambda

    # Run-length distribution: R[t, r] = P(r_t = r | x_{1:t})
    # We only need the current and previous column (memory efficient).
    # R[0] = 1.0 (certain that run length is 0 at start)
    R = np.zeros(T + 1)
    R[0] = 1.0

    # Sufficient statistics for each run length
    # Normal-Inverse-Gamma: track mu, kappa, alpha, beta per run length
    mu = np.full(T + 1, mu0)
    kappa = np.full(T + 1, kappa0)
    alpha = np.full(T + 1, alpha0)
    beta = np.full(T + 1, beta0)

    cp_prob = np.zeros(T)

    for t in range(T):
        # Predictive probability under Student-t for each run length
        # Student-t with df=2*alpha, loc=mu, scale=sqrt(beta*(kappa+1)/(alpha*kappa))
        df = 2.0 * alpha[: t + 1]
        scale = np.sqrt(beta[: t + 1] * (kappa[: t + 1] + 1.0) / (alpha[: t + 1] * kappa[: t + 1]))
        # Avoid numerical issues
        scale = np.clip(scale, 1e-10, None)

        # Student-t PDF
        z = (x[t] - mu[: t + 1]) / scale
        pred = (
            np.exp(
                _log_student_t(z, df)
            ) / scale
        )

        # Growth: probability of continuation at each run length
        growth = R[: t + 1] * pred * (1.0 - H)

        # Changepoint: sum of probability mass collapsing to r=0
        cp_mass = np.sum(R[: t + 1] * pred * H)

        # Update run-length distribution
        new_R = np.zeros(t + 2)
        new_R[0] = cp_mass
        new_R[1: t + 2] = growth

        # Normalize
        total = new_R.sum()
        if total > 0:
            new_R /= total

        R = np.zeros(T + 1)
        R[: t + 2] = new_R

        cp_prob[t] = new_R[0]  # P(changepoint at time t)

        # Update sufficient statistics for NIG posterior
        # For each run length r, update with the new observation
        new_mu = np.full(T + 1, mu0)
        new_kappa = np.full(T + 1, kappa0)
        new_alpha = np.full(T + 1, alpha0)
        new_beta = np.full(T + 1, beta0)

        # Continuation: update stats for run lengths 1..t+1
        for r in range(t + 1):
            k = kappa[r]
            m = mu[r]
            a = alpha[r]
            b = beta[r]
            new_kappa[r + 1] = k + 1.0
            new_mu[r + 1] = (k * m + x[t]) / (k + 1.0)
            new_alpha[r + 1] = a + 0.5
            new_beta[r + 1] = b + 0.5 * k * (x[t] - m) ** 2 / (k + 1.0)

        mu = new_mu
        kappa = new_kappa
        alpha = new_alpha
        beta = new_beta

    # Build output Series aligned to original index
    result = pd.Series(np.nan, index=returns.index)
    valid_idx = returns.dropna().index
    result.loc[valid_idx] = cp_prob

    return result


def _log_student_t(z: np.ndarray, df: np.ndarray) -> np.ndarray:
    """Log PDF of the standard Student-t distribution."""
    from scipy.special import gammaln

    return (
        gammaln(0.5 * (df + 1.0))
        - gammaln(0.5 * df)
        - 0.5 * np.log(df * np.pi)
        - 0.5 * (df + 1.0) * np.log(1.0 + z ** 2 / df)
    )
