"""Bayesian Online Changepoint Detection (BOCPD) -- PRISM v4.

Adams & MacKay (2007) with Normal-Inverse-Gamma conjugate prior.
Streaming update in log-space for numerical stability.
Memory bounded at T_max=500 run-length hypotheses.

Primary output: pi_t = P(r_t = 0 | x_{{1:t}}), the changepoint posterior.
Secondary: MAP run-length used by adaptive IC window (Step 6A).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

log = logging.getLogger(__name__)

PI_STAR: float = 0.80


@dataclass
class BOCPDState:
    """Streaming BOCPD with Normal-Inverse-Gamma conjugate prior.

    Parameters
    ----------
    hazard_lambda : float
        Constant hazard rate per step. Default 1/252 ~ one changepoint/year.
    mu0 : float
        Prior mean.
    kappa0 : float
        Prior pseudo-count on the mean.
    alpha0 : float
        IG prior shape.
    beta0 : float
        IG prior scale (small = diffuse).
    T_max : int
        Max run-length hypotheses to retain (memory cap).
    """

    hazard_lambda: float = 1.0 / 252
    mu0: float = 0.0
    kappa0: float = 0.1
    alpha0: float = 1.0
    beta0: float = 0.001
    T_max: int = 500

    _log_probs: np.ndarray = field(init=False, repr=False)
    _mus: np.ndarray = field(init=False, repr=False)
    _kappas: np.ndarray = field(init=False, repr=False)
    _alphas: np.ndarray = field(init=False, repr=False)
    _betas: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._log_probs = np.array([0.0])
        self._mus = np.array([self.mu0])
        self._kappas = np.array([self.kappa0])
        self._alphas = np.array([self.alpha0])
        self._betas = np.array([self.beta0])

    def _log_pred(self, x: float) -> np.ndarray:
        """Log predictive probability under each run-length hypothesis (Student-t marginal)."""
        nu = 2.0 * self._alphas
        scale_sq = self._betas * (self._kappas + 1.0) / (self._alphas * self._kappas)
        scale = np.sqrt(np.clip(scale_sq, 1e-16, None))
        return student_t.logpdf(x, df=nu, loc=self._mus, scale=scale)

    def _nig_update(self, x: float):
        """NIG posterior update after observing x."""
        kappas_new = self._kappas + 1.0
        mus_new = (self._kappas * self._mus + x) / kappas_new
        alphas_new = self._alphas + 0.5
        betas_new = self._betas + 0.5 * self._kappas * (x - self._mus) ** 2 / kappas_new
        return mus_new, kappas_new, alphas_new, betas_new

    def update(self, x: float) -> float:
        """Ingest one observation. Returns pi_t = P(changepoint at t) in [0,1]."""
        h = self.hazard_lambda
        log_pred = self._log_pred(x)

        # Growth: r -> r+1
        log_growth = np.log(1.0 - h) + self._log_probs + log_pred
        # Changepoint: all runs -> r=0
        log_cp_mass = np.logaddexp.reduce(self._log_probs + log_pred) + np.log(h)

        log_probs_unnorm = np.concatenate([[log_cp_mass], log_growth])
        log_z = np.logaddexp.reduce(log_probs_unnorm)
        log_probs_norm = log_probs_unnorm - log_z

        mus_new, kappas_new, alphas_new, betas_new = self._nig_update(x)
        self._mus = np.concatenate([[self.mu0], mus_new])
        self._kappas = np.concatenate([[self.kappa0], kappas_new])
        self._alphas = np.concatenate([[self.alpha0], alphas_new])
        self._betas = np.concatenate([[self.beta0], betas_new])
        self._log_probs = log_probs_norm

        if len(self._log_probs) > self.T_max:
            keep = np.sort(np.argsort(self._log_probs)[-self.T_max:])
            self._log_probs = self._log_probs[keep]
            self._mus = self._mus[keep]
            self._kappas = self._kappas[keep]
            self._alphas = self._alphas[keep]
            self._betas = self._betas[keep]
            self._log_probs -= np.logaddexp.reduce(self._log_probs)

        return float(np.clip(np.exp(self._log_probs[0]), 0.0, 1.0))

    def run_length_posterior(self) -> np.ndarray:
        return np.exp(self._log_probs)

    def map_run_length(self) -> int:
        return int(np.argmax(self._log_probs))

    def changepoint_posterior(self) -> float:
        return float(np.exp(self._log_probs[0]))


def compute_bocpd(
    returns: pd.Series,
    hazard_lambda: float = 1.0 / 252,
    mu0: float = 0.0,
    kappa0: float = 0.1,
    alpha0: float = 1.0,
    beta0: float = 0.001,
    T_max: int = 500,
) -> pd.Series:
    """Run BOCPD over a return series. Returns pi_t in [0,1]; NaN where input is NaN."""
    state = BOCPDState(
        hazard_lambda=hazard_lambda,
        mu0=mu0,
        kappa0=kappa0,
        alpha0=alpha0,
        beta0=beta0,
        T_max=T_max,
    )
    pi_series = pd.Series(np.nan, index=returns.index, dtype=float)
    for date, val in returns.items():
        if np.isnan(val):
            continue
        pi_series.loc[date] = state.update(float(val))
    return pi_series


def apply_bocpd_override(
    phi: np.ndarray,
    pi_t: float,
    M: np.ndarray,
    pi_star: float = PI_STAR,
) -> np.ndarray:
    """Blend phi toward Stress column of M when pi_t > pi_star.

    Parameters
    ----------
    phi : array of shape (n_books,)
        Current book scalar weights.
    pi_t : float
        BOCPD changepoint posterior.
    M : array of shape (n_books, 3)
        Scalar matrix. Column 2 = Stress regime.
    pi_star : float
        Override threshold (default 0.80).

    Returns
    -------
    np.ndarray
        Blended weights of shape (n_books,).
    """
    if pi_t <= pi_star:
        return phi.copy()
    blend_weight = (pi_t - pi_star) / (1.0 - pi_star)
    return phi + blend_weight * (M[:, 2] - phi)
