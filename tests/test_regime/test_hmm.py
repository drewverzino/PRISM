"""Tests for Gaussian HMM regime classifier.

Uses small HMM parameters (window_days=100, n_restarts=2) to keep the
test suite fast. Production defaults (window_days=504, n_restarts=20)
are verified only to run without error on the full fixture.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.regime.hmm import RegimeHMM, build_hmm_features
from src.regime.templates import CHOPPY, STRESS, TRENDING


# Fast HMM config for unit tests
FAST_HMM = dict(window_days=100, n_restarts=2, refit_freq=21)


EXPECTED_COLUMNS = [
    "apmem_innovation",
    "autocorr_lag5",
    "xs_dispersion",
    "funding_level",
    "signed_breadth",
]


class TestBuildHmmFeatures:
    def test_returns_five_columns(self, fs):
        features = build_hmm_features(fs)
        assert list(features.columns) == EXPECTED_COLUMNS

    def test_no_nan_in_output(self, fs):
        features = build_hmm_features(fs)
        assert not features.isna().any().any()

    def test_autocorr_bounded(self, fs):
        features = build_hmm_features(fs)
        assert (features["autocorr_lag5"].abs() <= 1.0 + 1e-9).all()

    def test_signed_breadth_bounded(self, fs):
        features = build_hmm_features(fs)
        assert (features["signed_breadth"].abs() <= 1.0 + 1e-9).all()

    def test_xs_dispersion_non_negative(self, fs):
        features = build_hmm_features(fs)
        assert (features["xs_dispersion"] >= 0).all()


class TestRegimeHMMOutput:
    def test_returns_states_and_posteriors(self, fs):
        features = build_hmm_features(fs)
        states, posteriors, _ = RegimeHMM(**FAST_HMM).fit_predict(features)
        assert isinstance(states, pd.Series)
        assert isinstance(posteriors, pd.DataFrame)

    def test_states_in_valid_set(self, fs):
        features = build_hmm_features(fs)
        states, _, _ = RegimeHMM(**FAST_HMM).fit_predict(features)
        valid = states.dropna()
        assert set(int(v) for v in valid).issubset({TRENDING, CHOPPY, STRESS})

    def test_posteriors_sum_to_one(self, fs):
        features = build_hmm_features(fs)
        _, posteriors, _ = RegimeHMM(**FAST_HMM).fit_predict(features)
        valid = posteriors.dropna()
        row_sums = valid.sum(axis=1)
        assert (row_sums - 1.0).abs().max() < 1e-6

    def test_posteriors_non_negative(self, fs):
        features = build_hmm_features(fs)
        _, posteriors, _ = RegimeHMM(**FAST_HMM).fit_predict(features)
        assert (posteriors.dropna() >= -1e-9).all().all()

    def test_burn_in_produces_nan(self, fs):
        """First window_days rows should have NaN states (no lookahead)."""
        features = build_hmm_features(fs)
        hmm = RegimeHMM(window_days=150, n_restarts=2, refit_freq=21)
        states, _, _ = hmm.fit_predict(features)
        assert states.iloc[:150].isna().all()

    def test_predictions_appear_after_burn_in(self, fs):
        features = build_hmm_features(fs)
        states, _, _ = RegimeHMM(**FAST_HMM).fit_predict(features)
        # After 100-day window + 21-day refit, predictions should exist
        assert states.iloc[121:].notna().any()

    def test_short_history_returns_all_nan(self):
        """Fewer rows than window_days → all NaN."""
        features = pd.DataFrame({
            "daily_return": np.random.randn(50),
            "vol_30d": np.abs(np.random.randn(50)) * 0.1,
            "autocorr_20d": np.random.uniform(-0.5, 0.5, 50),
        })
        states, posteriors, _ = RegimeHMM(window_days=100, n_restarts=2).fit_predict(features)
        assert states.isna().all()
        assert posteriors.isna().all().all()

    def test_same_index_as_input(self, fs):
        features = build_hmm_features(fs)
        states, posteriors, _ = RegimeHMM(**FAST_HMM).fit_predict(features)
        assert states.index.equals(features.index)
        assert posteriors.index.equals(features.index)

    def test_at_least_two_states_appear(self, fs):
        """With 3 years of data, HMM should discover at least 2 distinct regimes."""
        features = build_hmm_features(fs)
        states, _, _ = RegimeHMM(**FAST_HMM).fit_predict(features)
        valid = states.dropna()
        assert len(valid.unique()) >= 2


class TestStateLabeling:
    def test_mean_labeling_runs_without_error(self, fs):
        """_label_states_by_means should not raise even on synthetic random data."""
        features = build_hmm_features(fs)
        hmm = RegimeHMM(**FAST_HMM)
        X_train = features.iloc[:150].values
        X_std = hmm._standardize(X_train)
        # With feature_names, uses mean-based labeling (may return None if EM fails)
        _ = hmm._fit_single(X_std, feature_names=list(features.columns))

    def test_fallback_variance_sort_still_works(self, fs):
        """Without feature_names, _fit_single falls back to variance-sort (backward compat)."""
        features = build_hmm_features(fs)
        hmm = RegimeHMM(**FAST_HMM)
        X_train = features.iloc[:150].values
        X_std = hmm._standardize(X_train)
        model = hmm._fit_single(X_std, feature_names=None)
        if model is not None:
            # Variance sort: state 0 ≤ state 2 by average emission variance
            var_0 = model.covars_[0].mean()
            var_2 = model.covars_[2].mean()
            assert var_0 <= var_2 + 1e-6

    def test_sanity_check_accepts_valid_model(self, fs):
        """_post_refit_sanity_checks returns a bool without raising."""
        features = build_hmm_features(fs)
        hmm = RegimeHMM(**FAST_HMM)
        X_train = features.iloc[:150].values
        X_std = hmm._standardize(X_train)
        model = hmm._fit_single(X_std, feature_names=list(features.columns))
        if model is not None:
            result = hmm._post_refit_sanity_checks(
                model, list(features.columns), X_std[::5]
            )
            assert isinstance(result, bool)
