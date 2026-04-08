"""Tests for src/regime/bocpd.py -- BOCPD changepoint detection."""

import numpy as np
import pandas as pd
import pytest

from src.regime.bocpd import BOCPDState, PI_STAR, apply_bocpd_override, compute_bocpd
from src.regime.templates import SCALAR_MATRIX


# ---------------------------------------------------------------------------
# BOCPDState unit tests
# ---------------------------------------------------------------------------

class TestBOCPDState:
    def test_initial_state_single_hypothesis(self):
        state = BOCPDState()
        assert len(state._log_probs) == 1
        assert state._log_probs[0] == pytest.approx(0.0)

    def test_update_returns_float_in_range(self):
        state = BOCPDState()
        pi = state.update(0.01)
        assert isinstance(pi, float)
        assert 0.0 <= pi <= 1.0

    def test_update_grows_hypothesis_count(self):
        state = BOCPDState()
        for _ in range(5):
            state.update(0.0)
        # After k updates, there are k+1 hypotheses (capped at T_max)
        assert len(state._log_probs) == 6

    def test_run_length_posterior_sums_to_one(self):
        state = BOCPDState()
        for v in [0.01, -0.02, 0.005, 0.03, -0.01]:
            state.update(v)
        posterior = state.run_length_posterior()
        assert posterior.sum() == pytest.approx(1.0, abs=1e-6)
        assert (posterior >= 0).all()

    def test_changepoint_posterior_matches_first_element(self):
        state = BOCPDState()
        for v in [0.01, -0.02, 0.005]:
            state.update(v)
        assert state.changepoint_posterior() == pytest.approx(
            float(np.exp(state._log_probs[0]))
        )

    def test_map_run_length_increases_during_stable_period(self):
        state = BOCPDState(hazard_lambda=1.0 / 1000)  # low hazard
        rng = np.random.default_rng(42)
        for _ in range(50):
            state.update(float(rng.normal(0, 0.01)))
        # With low hazard and stable data, MAP run-length should be > 10
        assert state.map_run_length() > 10

    def test_spike_increases_changepoint_posterior(self):
        """A large outlier should raise pi_t relative to a normal observation.

        BOCPD note: with many stable steps, P(r=0) ~ h^N -> 0, so the reset
        hypothesis has negligible mass and pi_t -> h regardless of spike size.
        The effect is observable with a short warm-up (10-15 steps) where
        P(r=0) is still meaningful.
        """
        rng = np.random.default_rng(0)
        # Short warm-up: 15 steps so P(r=0) is still ~h^15 (non-negligible vs h)
        warmup = rng.normal(0, 0.01, 15).tolist()

        state_normal = BOCPDState()
        state_spike = BOCPDState()

        for v in warmup:
            state_normal.update(float(v))
            state_spike.update(float(v))

        pi_normal = state_normal.update(0.01)   # ordinary observation
        pi_spike = state_spike.update(0.30)     # 30-sigma spike

        assert pi_spike > pi_normal

    def test_t_max_truncation_caps_hypothesis_count(self):
        state = BOCPDState(T_max=20)
        rng = np.random.default_rng(7)
        for _ in range(100):
            state.update(float(rng.normal(0, 0.01)))
        assert len(state._log_probs) <= 20

    def test_posterior_still_valid_after_truncation(self):
        state = BOCPDState(T_max=10)
        rng = np.random.default_rng(3)
        for _ in range(50):
            state.update(float(rng.normal(0, 0.01)))
        posterior = state.run_length_posterior()
        assert posterior.sum() == pytest.approx(1.0, abs=1e-5)
        assert (posterior >= 0).all()

    def test_nan_skipped_in_compute_bocpd(self):
        idx = pd.date_range("2023-01-01", periods=10, freq="D")
        vals = pd.Series([0.01, np.nan, -0.02, 0.005, np.nan,
                          0.03, -0.01, 0.01, 0.00, -0.005], index=idx)
        result = compute_bocpd(vals)
        # NaN positions in input should remain NaN in output
        assert pd.isna(result.iloc[1])
        assert pd.isna(result.iloc[4])
        # Non-NaN positions should have valid values
        non_nan = result.dropna()
        assert (non_nan >= 0).all() and (non_nan <= 1).all()

    def test_compute_bocpd_returns_series_same_index(self):
        idx = pd.date_range("2023-01-01", periods=30, freq="D")
        returns = pd.Series(np.random.default_rng(1).normal(0, 0.01, 30), index=idx)
        result = compute_bocpd(returns)
        assert isinstance(result, pd.Series)
        assert result.index.equals(idx)

    def test_pi_t_bounded_zero_one(self):
        rng = np.random.default_rng(99)
        state = BOCPDState()
        for _ in range(200):
            v = rng.normal(0, 0.05)
            pi = state.update(float(v))
            assert 0.0 <= pi <= 1.0, f"pi_t={pi} out of [0,1]"


# ---------------------------------------------------------------------------
# apply_bocpd_override tests
# ---------------------------------------------------------------------------

class TestApplyBOCPDOverride:
    def setup_method(self):
        self.M = SCALAR_MATRIX  # shape (3, 3)
        self.phi = np.array([1.0, 0.8, 0.9])  # arbitrary starting scalars

    def test_no_override_below_pi_star(self):
        """pi_t <= PI_STAR -> return phi unchanged."""
        result = apply_bocpd_override(self.phi, pi_t=0.0, M=self.M)
        np.testing.assert_array_equal(result, self.phi)

    def test_no_override_at_pi_star(self):
        result = apply_bocpd_override(self.phi, pi_t=PI_STAR, M=self.M)
        np.testing.assert_array_equal(result, self.phi)

    def test_full_override_at_pi_t_one(self):
        """pi_t = 1.0 -> result == M[:, 2] (Stress column)."""
        result = apply_bocpd_override(self.phi, pi_t=1.0, M=self.M)
        np.testing.assert_array_almost_equal(result, self.M[:, 2])

    def test_half_override_at_midpoint(self):
        """pi_t = (PI_STAR + 1)/2 -> blend_weight = 0.5."""
        pi_t = (PI_STAR + 1.0) / 2.0
        result = apply_bocpd_override(self.phi, pi_t=pi_t, M=self.M)
        expected = self.phi + 0.5 * (self.M[:, 2] - self.phi)
        np.testing.assert_array_almost_equal(result, expected)

    def test_blend_weight_monotone_in_pi(self):
        """Higher pi_t -> result closer to Stress column."""
        pi_values = [0.85, 0.90, 0.95, 1.00]
        results = [apply_bocpd_override(self.phi, pi_t=p, M=self.M) for p in pi_values]
        stress = self.M[:, 2]
        dists = [np.linalg.norm(r - stress) for r in results]
        # Distance to Stress column should decrease as pi_t increases
        assert dists == sorted(dists, reverse=True)

    def test_does_not_mutate_phi(self):
        phi_copy = self.phi.copy()
        apply_bocpd_override(self.phi, pi_t=0.95, M=self.M)
        np.testing.assert_array_equal(self.phi, phi_copy)

    def test_output_shape_matches_phi(self):
        result = apply_bocpd_override(self.phi, pi_t=0.95, M=self.M)
        assert result.shape == self.phi.shape
