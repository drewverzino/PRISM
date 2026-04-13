"""Tests for v4 net forecast combiner and blend_v4."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.portfolio.combiner import compute_net_forecast_v4, normalize_book_signals
from src.regime.blender import RegimeBlender
from src.regime.templates import SCALAR_MATRIX, V4_BOOKS


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_posterior(n=10, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n, freq="D")
    raw = rng.dirichlet([2, 5, 0.5], size=n)
    return pd.DataFrame(raw, index=idx, columns=["p_trending", "p_choppy", "p_stress"])


def _make_book_scores(n=10, symbols=("BTC", "ETH"), seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n, freq="D")
    return {
        b: pd.DataFrame(
            np.tanh(rng.normal(0, 1, (n, len(symbols)))),
            index=idx, columns=list(symbols),
        )
        for b in V4_BOOKS
    }


def _make_blended_posterior(n=10):
    post = _make_posterior(n)
    exposure = pd.Series(0.80, index=post.index, name="exposure_scalar")
    return pd.concat([post, exposure], axis=1)


# ---------------------------------------------------------------------------
# compute_net_forecast_v4
# ---------------------------------------------------------------------------

class TestComputeNetForecastV4:
    def test_returns_dataframe(self):
        scores = _make_book_scores()
        posterior = _make_blended_posterior()
        result = compute_net_forecast_v4(scores, posterior)
        assert isinstance(result, pd.DataFrame)

    def test_shape_matches_posterior_index(self):
        scores = _make_book_scores(n=15)
        posterior = _make_blended_posterior(n=15)
        result = compute_net_forecast_v4(scores, posterior)
        assert result.shape[0] == 15
        assert result.shape[1] == 2

    def test_values_bounded(self):
        scores = _make_book_scores(n=20)
        posterior = _make_blended_posterior(n=20)
        result = compute_net_forecast_v4(scores, posterior, normalize=False)
        assert (result.values >= -1.0 - 1e-9).all()
        assert (result.values <= 1.0 + 1e-9).all()

    def test_missing_book_raises(self):
        scores = _make_book_scores()
        del scores["tf"]
        posterior = _make_blended_posterior()
        with pytest.raises(ValueError, match="Missing v4 books"):
            compute_net_forecast_v4(scores, posterior)

    def test_uniform_ic_weights_uniform_scores(self):
        idx = pd.date_range("2024-01-01", periods=1, freq="D")
        uniform_post = pd.DataFrame(
            [[1/3, 1/3, 1/3, 0.80]],
            index=idx,
            columns=["p_trending", "p_choppy", "p_stress", "exposure_scalar"],
        )
        scores = {b: pd.DataFrame({"A": [0.5]}, index=idx) for b in V4_BOOKS}
        result = compute_net_forecast_v4(scores, uniform_post, normalize=False)
        assert result["A"].iloc[0] == pytest.approx(0.5, abs=0.01)

    def test_trending_regime_boosts_tf(self):
        idx = pd.date_range("2024-01-01", periods=1, freq="D")
        trending_post = pd.DataFrame(
            [[1.0, 0.0, 0.0, 1.00]],
            index=idx,
            columns=["p_trending", "p_choppy", "p_stress", "exposure_scalar"],
        )
        scores = {
            "tf": pd.DataFrame({"A": [1.0]}, index=idx),
            "ct": pd.DataFrame({"A": [-1.0]}, index=idx),
            "fc": pd.DataFrame({"A": [0.0]}, index=idx),
        }
        result = compute_net_forecast_v4(scores, trending_post, normalize=False)
        assert result["A"].iloc[0] > 0.0

    def test_stress_regime_boosts_ct(self):
        idx = pd.date_range("2024-01-01", periods=1, freq="D")
        stress_post = pd.DataFrame(
            [[0.0, 0.0, 1.0, 0.40]],
            index=idx,
            columns=["p_trending", "p_choppy", "p_stress", "exposure_scalar"],
        )
        scores = {
            "tf": pd.DataFrame({"A": [-1.0]}, index=idx),
            "ct": pd.DataFrame({"A": [1.0]}, index=idx),
            "fc": pd.DataFrame({"A": [0.0]}, index=idx),
        }
        result = compute_net_forecast_v4(scores, stress_post, normalize=False)
        assert result["A"].iloc[0] > 0.0

    def test_bocpd_full_override_shifts_toward_stress(self):
        idx = pd.date_range("2024-01-01", periods=1, freq="D")
        trending_post = pd.DataFrame(
            [[1.0, 0.0, 0.0, 1.00]],
            index=idx,
            columns=["p_trending", "p_choppy", "p_stress", "exposure_scalar"],
        )
        scores = {
            "tf": pd.DataFrame({"A": [-1.0]}, index=idx),
            "ct": pd.DataFrame({"A": [1.0]}, index=idx),
            "fc": pd.DataFrame({"A": [0.0]}, index=idx),
        }
        pi_none = pd.Series([0.0], index=idx)
        pi_full = pd.Series([1.0], index=idx)
        r_none = compute_net_forecast_v4(scores, trending_post, bocpd_pi_t=pi_none, normalize=False)
        r_full = compute_net_forecast_v4(scores, trending_post, bocpd_pi_t=pi_full, normalize=False)
        assert r_full["A"].iloc[0] > r_none["A"].iloc[0]

    def test_ic_weights_change_result(self):
        idx = pd.date_range("2024-01-01", periods=3, freq="D")
        post = pd.DataFrame(
            [[1/3, 1/3, 1/3, 0.80]] * 3,
            index=idx,
            columns=["p_trending", "p_choppy", "p_stress", "exposure_scalar"],
        )
        scores = {
            "tf": pd.DataFrame({"A": [0.9, 0.8, 0.7]}, index=idx),
            "ct": pd.DataFrame({"A": [-0.9, -0.8, -0.7]}, index=idx),
            "fc": pd.DataFrame({"A": [0.0, 0.0, 0.0]}, index=idx),
        }
        uniform = compute_net_forecast_v4(scores, post, normalize=False)
        tf_heavy = {"tf": 0.80, "ct": 0.10, "fc": 0.10}
        tf_result = compute_net_forecast_v4(scores, post, ic_book_weights=tf_heavy, normalize=False)
        assert tf_result["A"].mean() > uniform["A"].mean()

    def test_all_nan_book_gives_zero(self):
        idx = pd.date_range("2024-01-01", periods=3, freq="D")
        post = _make_blended_posterior(n=3)
        post.index = idx
        scores = {b: pd.DataFrame({"A": [np.nan] * 3}, index=idx) for b in V4_BOOKS}
        result = compute_net_forecast_v4(scores, post, normalize=False)
        assert (result.abs() < 1e-9).all().all()

    def test_no_mutation_of_input_scores(self):
        scores = _make_book_scores()
        original_tf = scores["tf"].copy()
        posterior = _make_blended_posterior()
        compute_net_forecast_v4(scores, posterior)
        pd.testing.assert_frame_equal(scores["tf"], original_tf)


# ---------------------------------------------------------------------------
# RegimeBlender.blend_v4
# ---------------------------------------------------------------------------

class TestBlendV4:
    def _make_rule_states(self, n=10):
        idx = pd.date_range("2024-01-01", periods=n, freq="D")
        return pd.Series([0, 1, 1, 2, 1, 0, 1, 1, 2, 1][:n], index=idx)

    def _make_hmm_posteriors(self, n=10, seed=0):
        rng = np.random.default_rng(seed)
        idx = pd.date_range("2024-01-01", periods=n, freq="D")
        raw = rng.dirichlet([2, 5, 0.5], size=n)
        return pd.DataFrame(raw, index=idx, columns=[0, 1, 2])

    def test_returns_dataframe(self):
        blender = RegimeBlender()
        result = blender.blend_v4(self._make_rule_states(), self._make_hmm_posteriors())
        assert isinstance(result, pd.DataFrame)

    def test_columns(self):
        blender = RegimeBlender()
        result = blender.blend_v4(self._make_rule_states(), self._make_hmm_posteriors())
        assert set(result.columns) == {"p_trending", "p_choppy", "p_stress", "exposure_scalar"}

    def test_posterior_sums_to_one(self):
        blender = RegimeBlender()
        result = blender.blend_v4(self._make_rule_states(), self._make_hmm_posteriors())
        sums = result[["p_trending", "p_choppy", "p_stress"]].sum(axis=1)
        assert (sums - 1.0).abs().max() < 1e-6

    def test_exposure_scalar_in_range(self):
        blender = RegimeBlender()
        result = blender.blend_v4(self._make_rule_states(), self._make_hmm_posteriors())
        assert (result["exposure_scalar"] > 0).all()
        assert (result["exposure_scalar"] <= 1.0).all()

    def test_nan_hmm_falls_back_to_rule_one_hot(self):
        blender = RegimeBlender()
        idx = pd.date_range("2024-01-01", periods=3, freq="D")
        rule = pd.Series([0, 1, 2], index=idx)
        hmm = pd.DataFrame(np.nan, index=idx, columns=[0, 1, 2])
        result = blender.blend_v4(rule, hmm)
        assert result["p_trending"].iloc[0] == pytest.approx(1.0)
        assert result["p_choppy"].iloc[1] == pytest.approx(1.0)
        assert result["p_stress"].iloc[2] == pytest.approx(1.0)

    def test_blend_entries_in_unit_interval(self):
        blender = RegimeBlender(alpha=0.5)
        result = blender.blend_v4(self._make_rule_states(), self._make_hmm_posteriors())
        for col in ["p_trending", "p_choppy", "p_stress"]:
            assert (result[col] >= -1e-9).all()
            assert (result[col] <= 1.0 + 1e-9).all()

    def test_same_index_as_rule_states(self):
        blender = RegimeBlender()
        rule = self._make_rule_states()
        result = blender.blend_v4(rule, self._make_hmm_posteriors())
        assert result.index.equals(rule.index)


# ---------------------------------------------------------------------------
# Rolling IC shrinkage
# ---------------------------------------------------------------------------

def _make_returns_panel(n=200, symbols=("BTC", "ETH"), seed=42):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n, freq="D")
    return pd.DataFrame(
        rng.normal(0.001, 0.02, (n, len(symbols))),
        index=idx, columns=list(symbols),
    )


class TestRollingICShrinkage:
    """Tests for James-Stein shrinkage in compute_rolling_book_ic_weights."""

    def _make_inputs(self, n=200, symbols=("BTC", "ETH"), seed=7):
        from src.portfolio.combiner import compute_rolling_book_ic_weights
        rng = np.random.default_rng(seed)
        idx = pd.date_range("2024-01-01", periods=n, freq="D")
        book_scores = {
            b: pd.DataFrame(
                np.tanh(rng.normal(0, 1, (n, len(symbols)))),
                index=idx, columns=list(symbols),
            )
            for b in V4_BOOKS
        }
        returns = _make_returns_panel(n=n, symbols=symbols, seed=seed + 1)
        returns.index = idx
        return book_scores, returns

    def test_shrinkage_zero_is_noop(self):
        """shrinkage_lambda=0.0 should produce identical results to explicit lambda=0.0.

        Two calls with the same lambda=0.0 must be bit-exact, and the results must
        differ from lambda=0.20 (showing shrinkage actually does something).
        """
        from src.portfolio.combiner import compute_rolling_book_ic_weights

        book_scores, returns = self._make_inputs()

        result_zero_a = compute_rolling_book_ic_weights(
            book_scores, returns, shrinkage_lambda=0.0
        )
        result_zero_b = compute_rolling_book_ic_weights(
            book_scores, returns, shrinkage_lambda=0.0
        )
        result_default = compute_rolling_book_ic_weights(
            book_scores, returns  # default lambda=0.20
        )

        # Two identical lambda=0.0 calls must be bit-exact
        for book in V4_BOOKS:
            pd.testing.assert_frame_equal(
                result_zero_a[book], result_zero_b[book],
                check_exact=True,
                obj=f"book={book} (lambda=0.0 reproducibility)",
            )

        # lambda=0.0 and lambda=0.20 must differ (shrinkage has an effect)
        any_differ = False
        for book in V4_BOOKS:
            if not result_zero_a[book].equals(result_default[book]):
                any_differ = True
                break
        assert any_differ, (
            "lambda=0.0 and lambda=0.20 produced identical IC frames — "
            "shrinkage is not being applied."
        )

    def test_shrinkage_pulls_toward_uniform(self):
        """Positive shrinkage should narrow the spread between book IC weights."""
        from src.portfolio.combiner import compute_rolling_book_ic_weights

        book_scores, returns = self._make_inputs()
        n_books = len(V4_BOOKS)

        result_no_shrink = compute_rolling_book_ic_weights(
            book_scores, returns, shrinkage_lambda=0.0
        )
        result_shrunk = compute_rolling_book_ic_weights(
            book_scores, returns, shrinkage_lambda=0.30
        )

        # At the last date, compute cross-book spread per asset
        # Spread = max(IC) - min(IC) across books
        # Shrinkage should reduce this spread on average
        def spread_at_last_date(ic_frames):
            last_vals = {b: ic_frames[b].iloc[-1] for b in V4_BOOKS}
            all_w = pd.DataFrame(last_vals)  # (assets x books)
            return (all_w.max(axis=1) - all_w.min(axis=1)).mean()

        spread_no_shrink = spread_at_last_date(result_no_shrink)
        spread_shrunk = spread_at_last_date(result_shrunk)

        assert spread_shrunk < spread_no_shrink, (
            f"Shrinkage should reduce cross-book spread; "
            f"got {spread_shrunk:.4f} >= {spread_no_shrink:.4f}"
        )

    def test_shrinkage_one_gives_uniform(self):
        """shrinkage_lambda=1.0 should give uniform weights (1/n_books) at all dates."""
        from src.portfolio.combiner import compute_rolling_book_ic_weights

        book_scores, returns = self._make_inputs()
        n_books = len(V4_BOOKS)
        uniform = 1.0 / n_books

        result = compute_rolling_book_ic_weights(
            book_scores, returns, shrinkage_lambda=1.0
        )

        for book in V4_BOOKS:
            df = result[book]
            # After forward-fill and uniform fallback, all values should be uniform
            # (since shrinkage_lambda=1.0 overrides all non-uniform IC with uniform)
            assert np.allclose(df.values, uniform, atol=1e-9), (
                f"book={book}: expected all values ≈ {uniform:.4f}, "
                f"got min={df.values.min():.6f}, max={df.values.max():.6f}"
            )
