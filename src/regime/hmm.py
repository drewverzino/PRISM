"""Gaussian HMM regime classifier.

Fits a 3-state diagonal Gaussian HMM on three market features derived from
BTC price data, with a rolling-window monthly refit scheme that is
lookahead-free: the model at refit date T is only trained on data prior to T,
then used to predict states for the next ``refit_freq`` days.

Features
--------
1. ``daily_return``  — BTC log return
2. ``vol_30d``       — 30-day Parkinson realized vol (annualised, decimal)
3. ``autocorr_20d``  — 20-day rolling lag-1 autocorrelation of BTC returns
                       (positive = trending; near-zero = choppy; negative = mean-reverting)

State sorting
-------------
After every refit, states are re-sorted by emission variance (ascending):
  State 0 = lowest variance  → Trending  (consistent, directional)
  State 1 = medium variance  → Choppy
  State 2 = highest variance → Stress    (chaotic, high dispersion)

This prevents the label-switching problem that makes multi-refit HMMs uninterpretable.

Warm-start
----------
Each refit initializes from the previous model's parameters (``init_params=""``).
The first refit uses random initialization across ``n_restarts`` random seeds.
"""

from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Feature construction
# ---------------------------------------------------------------------------

def build_hmm_features(fs, primary_sym: str = "BTC") -> pd.DataFrame:
    """Build the 3-column feature DataFrame for HMM fitting.

    Parameters
    ----------
    fs:
        :class:`~src.data.features.FeatureStore` for the desired date range.
    primary_sym:
        Symbol to use for all features. Default ``"BTC"``.

    Returns
    -------
    pd.DataFrame
        Columns: ``["daily_return", "vol_30d", "autocorr_20d"]``.
        Index: date strings.  Rows with any NaN dropped.
    """
    ret = fs.log_returns(primary_sym, horizon=1)
    vol = fs.parkinson_vol(primary_sym, window=30)
    autocorr = ret.rolling(20).apply(
        lambda x: np.corrcoef(x[:-1], x[1:])[0, 1] if np.std(x) > 1e-10 else 0.0,
        raw=True,
    )
    return pd.DataFrame(
        {"daily_return": ret, "vol_30d": vol, "autocorr_20d": autocorr}
    ).dropna()


# ---------------------------------------------------------------------------
# HMM classifier
# ---------------------------------------------------------------------------

class RegimeHMM:
    """Rolling-window Gaussian HMM regime classifier.

    Parameters
    ----------
    n_states:
        Number of hidden states (default 3: Trending, Choppy, Stress).
    n_restarts:
        Number of random-init restarts on the first fit. The best log-likelihood
        model wins. Default 20.
    window_days:
        Training window length in calendar days. Default 504 (~2 years).
    refit_freq:
        How often (in calendar days) to refit the model. Default 21 (~monthly).
    """

    def __init__(
        self,
        n_states: int = 3,
        n_restarts: int = 20,
        window_days: int = 504,
        refit_freq: int = 21,
    ) -> None:
        self.n_states = n_states
        self.n_restarts = n_restarts
        self.window_days = window_days
        self.refit_freq = refit_freq
        self._last_params: dict | None = None

    # ------------------------------------------------------------------
    def fit_predict(
        self, features: pd.DataFrame
    ) -> tuple[pd.Series, pd.DataFrame, pd.DataFrame]:
        """Fit the HMM rolling-monthly and return state predictions.

        Parameters
        ----------
        features:
            DataFrame from :func:`build_hmm_features` (or any DataFrame with
            numeric columns indexed by date string).  Rows are assumed to be
            daily and in chronological order.

        Returns
        -------
        states : pd.Series
            Hard state (0/1/2) per date.  NaN during burn-in.
        posteriors : pd.DataFrame
            Soft posterior probabilities, columns [0, 1, 2].  NaN during burn-in.
        transition_probs : pd.DataFrame
            Transition probabilities from each refit, columns
            ``["t2c", "t2s", "c2t", "c2s"]`` (Trending→Choppy, Trending→Stress,
            Choppy→Trending, Choppy→Stress).  Step function (constant between
            refits).  NaN during burn-in.
        """
        dates = features.index
        n = len(dates)

        states_out = pd.Series(pd.NA, index=dates, dtype="Int64")
        post_out = pd.DataFrame(
            np.nan, index=dates, columns=[0, 1, 2], dtype=float
        )
        # Transition probability tracking
        trans_cols = ["t2c", "t2s", "c2t", "c2s"]
        trans_out = pd.DataFrame(np.nan, index=dates, columns=trans_cols)

        if n < self.window_days:
            log.warning(
                "RegimeHMM: only %d rows available, need %d for first window — "
                "returning all NaN states",
                n, self.window_days,
            )
            return states_out, post_out, trans_out

        # Refit dates: indices at which the training window ends
        refit_indices = list(range(self.window_days, n, self.refit_freq))
        if not refit_indices:
            return states_out, post_out, trans_out

        self._last_params = None  # reset across fit_predict calls

        for k, refit_idx in enumerate(refit_indices):
            train_start = refit_idx - self.window_days
            X_train = self._standardize(features.iloc[train_start:refit_idx].values)

            model = self._fit_single(X_train)
            if model is None:
                continue

            # Extract transition probabilities (states already sorted by variance)
            # State 0=Trending, 1=Choppy, 2=Stress after _sort_states_by_variance
            next_refit_idx = refit_indices[k + 1] if k + 1 < len(refit_indices) else n
            try:
                A = model.transmat_  # (3, 3) transition matrix
                trans_out.iloc[refit_idx:next_refit_idx] = [
                    A[0, 1],  # t2c: Trending → Choppy
                    A[0, 2],  # t2s: Trending → Stress
                    A[1, 0],  # c2t: Choppy → Trending
                    A[1, 2],  # c2s: Choppy → Stress
                ]
            except Exception:
                pass

            # Prediction window: [refit_idx : next_refit_idx)
            X_pred = features.iloc[refit_idx:next_refit_idx].values
            if len(X_pred) == 0:
                continue

            X_pred_std = self._standardize_with(
                X_pred,
                features.iloc[train_start:refit_idx].values,
            )

            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    raw_states = model.predict(X_pred_std)
                    raw_post = model.predict_proba(X_pred_std)
            except Exception as exc:
                log.warning("RegimeHMM: predict failed at refit %d: %s", k, exc)
                continue

            states_out.iloc[refit_idx:next_refit_idx] = raw_states
            post_out.iloc[refit_idx:next_refit_idx] = raw_post

        return states_out, post_out, trans_out

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _fit_single(self, X: np.ndarray) -> GaussianHMM | None:
        """Fit with n_restarts random seeds + optional warm-start; pick best."""
        best_score = -np.inf
        best_model: GaussianHMM | None = None

        # Random restarts
        for seed in range(self.n_restarts):
            model = GaussianHMM(
                n_components=self.n_states,
                covariance_type="diag",
                n_iter=1000,
                random_state=seed,
                tol=1e-4,
            )
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model.fit(X)
                    score = model.score(X)
                if np.isfinite(score) and score > best_score:
                    best_score = score
                    best_model = model
            except Exception:
                continue

        # Warm-start from previous parameters
        if self._last_params is not None:
            try:
                model_w = GaussianHMM(
                    n_components=self.n_states,
                    covariance_type="diag",
                    n_iter=1000,
                    init_params="",
                    tol=1e-4,
                )
                p = self._last_params
                model_w.startprob_ = p["startprob_"]
                model_w.transmat_ = p["transmat_"]
                model_w.means_ = p["means_"]
                model_w.covars_ = p["covars_"]
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model_w.fit(X)
                    score_w = model_w.score(X)
                if np.isfinite(score_w) and score_w > best_score:
                    best_score = score_w
                    best_model = model_w
            except Exception:
                pass

        if best_model is None:
            return None

        best_model = self._sort_states_by_variance(best_model)

        # Save parameters for next warm-start.
        # hmmlearn 0.3+ stores covars_ as (n_states, n_features, n_features)
        # internally but the setter validates (n_states, n_features) for "diag".
        # Save in diagonal form so the next warm-start assignment succeeds.
        diag_covars = np.array(
            [np.diag(best_model.covars_[i]) for i in range(best_model.n_components)]
        )
        self._last_params = {
            "startprob_": best_model.startprob_.copy(),
            "transmat_": best_model.transmat_.copy(),
            "means_": best_model.means_.copy(),
            "covars_": diag_covars,  # (n_states, n_features) diagonal form
        }
        return best_model

    @staticmethod
    def _sort_states_by_variance(model: GaussianHMM) -> GaussianHMM:
        """Reorder states so state 0 = lowest variance (Trending → Stress).

        hmmlearn 0.3+ stores covars_ as (n_states, n_features, n_features)
        regardless of covariance_type; extract the diagonal for variance.
        """
        # Extract diagonal variance per state → shape (n_states, n_features).
        # hmmlearn 0.3+ stores covars_ as (n_states, n_features, n_features)
        # internally, but the property setter for "diag" type validates that the
        # assigned array has shape (n_states, n_features).  Extract diagonals to
        # satisfy both the sort and the subsequent assignment.
        diag_vars = np.array(
            [np.diag(model.covars_[i]) for i in range(model.n_components)]
        )  # (n_states, n_features) — 1-D per state
        mean_var = diag_vars.mean(axis=1)  # (n_states,) — safe for np.ix_
        order = np.argsort(mean_var)  # ascending: lowest var first

        model.startprob_ = model.startprob_[order]
        model.transmat_ = model.transmat_[np.ix_(order, order)]
        model.means_ = model.means_[order]
        model.covars_ = diag_vars[order]  # (n_states, n_features) diagonal form
        return model

    @staticmethod
    def _standardize(X: np.ndarray) -> np.ndarray:
        """Zero-mean, unit-variance standardization of a 2-D array (per column)."""
        mu = X.mean(axis=0)
        sig = X.std(axis=0) + 1e-8
        return (X - mu) / sig

    @staticmethod
    def _standardize_with(X_new: np.ndarray, X_ref: np.ndarray) -> np.ndarray:
        """Standardize X_new using statistics from X_ref (no data leakage)."""
        mu = X_ref.mean(axis=0)
        sig = X_ref.std(axis=0) + 1e-8
        return (X_new - mu) / sig
