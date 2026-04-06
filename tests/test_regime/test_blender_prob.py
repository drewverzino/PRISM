"""Tests for probability-weighted regime blending (beta parameter)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.regime.blender import RegimeBlender
from src.regime.templates import (
    BOOK_WEIGHTS, BOOKS, CHOPPY, EXPOSURE_SCALAR, STRESS, TRENDING,
)


def _make_states(values: list[int]) -> pd.Series:
    idx = [f"2024-01-{i+1:02d}" for i in range(len(values))]
    return pd.Series(values, index=idx, dtype="Int64")


def _make_posteriors(rows: list[list[float]]) -> pd.DataFrame:
    idx = [f"2024-01-{i+1:02d}" for i in range(len(rows))]
    return pd.DataFrame(rows, index=idx, columns=[0, 1, 2])


class TestBetaParameter:
    def test_beta_parameter_accepted(self):
        """RegimeBlender accepts alpha and beta parameters."""
        blender = RegimeBlender(alpha=0.5, beta=0.3)
        assert blender.alpha == 0.5
        assert blender.beta == 0.3

    def test_beta_default_is_0_0(self):
        """Default beta is 0.0 (pure rule-based fallback on disagree)."""
        blender = RegimeBlender()
        assert blender.beta == 0.0

    def test_disagree_no_longer_pure_fallback(self):
        """When HMM disagrees, beta=0.3 produces different weights than beta=0.0."""
        rule = _make_states([TRENDING])
        # HMM primary = CHOPPY (argmax=1), disagrees with rule=TRENDING
        post = _make_posteriors([[0.1, 0.7, 0.2]])

        result_beta0 = RegimeBlender(beta=0.0).blend(rule, post)
        result_beta03 = RegimeBlender(beta=0.3).blend(rule, post)

        # beta=0.0 should give pure rule-based (identical to old behavior)
        for book in BOOKS:
            assert abs(result_beta0[book].iloc[0] - BOOK_WEIGHTS[TRENDING][book]) < 1e-9

        # beta=0.3 should differ from pure rule-based
        any_different = False
        for book in BOOKS:
            if abs(result_beta03[book].iloc[0] - BOOK_WEIGHTS[TRENDING][book]) > 1e-9:
                any_different = True
        assert any_different, "beta=0.3 should produce different weights than pure rule-based"

    def test_disagree_weights_are_correct(self):
        """Verify exact formula: (1-beta)*rule + beta*(post @ templates)."""
        beta = 0.3
        rule = _make_states([TRENDING])
        # HMM primary = CHOPPY (argmax=1), disagrees
        post = _make_posteriors([[0.1, 0.7, 0.2]])
        result = RegimeBlender(beta=beta).blend(rule, post)

        # Manually compute expected weights
        post_arr = np.array([0.1, 0.7, 0.2])
        weight_matrix = np.array(
            [[BOOK_WEIGHTS[r][b] for b in BOOKS] for r in range(3)]
        )
        scalar_vec = np.array([EXPOSURE_SCALAR[r] for r in range(3)])

        hmm_weights = post_arr @ weight_matrix
        hmm_exposure = float(post_arr @ scalar_vec)

        rule_weights = weight_matrix[TRENDING]
        rule_exposure = scalar_vec[TRENDING]

        expected_weights = (1 - beta) * rule_weights + beta * hmm_weights
        expected_exposure = (1 - beta) * rule_exposure + beta * hmm_exposure

        for i, book in enumerate(BOOKS):
            assert abs(result[book].iloc[0] - expected_weights[i]) < 1e-9, (
                f"{book}: got {result[book].iloc[0]}, expected {expected_weights[i]}"
            )
        assert abs(result["exposure_scalar"].iloc[0] - expected_exposure) < 1e-9

    def test_agree_behavior_unchanged(self):
        """When HMM and rule agree, beta has no effect on the blend."""
        rule = _make_states([TRENDING])
        # HMM primary = TRENDING (argmax=0), agrees
        post = _make_posteriors([[0.7, 0.2, 0.1]])

        result_beta0 = RegimeBlender(alpha=0.5, beta=0.0).blend(rule, post)
        result_beta03 = RegimeBlender(alpha=0.5, beta=0.3).blend(rule, post)
        result_beta09 = RegimeBlender(alpha=0.5, beta=0.9).blend(rule, post)

        for book in BOOKS:
            val_0 = result_beta0[book].iloc[0]
            val_03 = result_beta03[book].iloc[0]
            val_09 = result_beta09[book].iloc[0]
            assert abs(val_0 - val_03) < 1e-9, f"beta should not affect agree path ({book})"
            assert abs(val_0 - val_09) < 1e-9, f"beta should not affect agree path ({book})"

    def test_output_columns_unchanged(self):
        """Output still has exactly ["tfl", "tfs", "ctl", "cts", "exposure_scalar"]."""
        rule = _make_states([TRENDING, CHOPPY])
        # Date 1: agree (HMM=TRENDING), Date 2: disagree (HMM=STRESS vs rule=CHOPPY)
        post = _make_posteriors([[0.7, 0.2, 0.1], [0.1, 0.2, 0.7]])
        result = RegimeBlender(beta=0.3).blend(rule, post)

        expected_cols = set(BOOKS + ["exposure_scalar"])
        assert set(result.columns) == expected_cols

    def test_hmm_unavailable_still_uses_rule_based(self):
        """NaN posteriors (burn-in) fall back to pure rule-based, unaffected by beta."""
        rule = _make_states([STRESS])
        post = _make_posteriors([[np.nan, np.nan, np.nan]])

        result = RegimeBlender(beta=0.3).blend(rule, post)

        for book in BOOKS:
            assert abs(result[book].iloc[0] - BOOK_WEIGHTS[STRESS][book]) < 1e-9
        assert abs(result["exposure_scalar"].iloc[0] - EXPOSURE_SCALAR[STRESS]) < 1e-9

    def test_hmm_missing_date_still_uses_rule_based(self):
        """If HMM has no entry for a date, pure rule-based, unaffected by beta."""
        rule = _make_states([CHOPPY])
        post = pd.DataFrame(columns=[0, 1, 2])  # empty

        result = RegimeBlender(beta=0.3).blend(rule, post)

        for book in BOOKS:
            assert abs(result[book].iloc[0] - BOOK_WEIGHTS[CHOPPY][book]) < 1e-9

    def test_book_weights_sum_to_one_on_disagree(self):
        """Blended weights still sum to 1.0 even on disagreement path."""
        rule = _make_states([TRENDING])
        post = _make_posteriors([[0.1, 0.7, 0.2]])  # disagree
        result = RegimeBlender(beta=0.3).blend(rule, post)

        row_sum = result[BOOKS].sum(axis=1).iloc[0]
        assert abs(row_sum - 1.0) < 1e-9, f"weights sum to {row_sum}, not 1.0"

    def test_exposure_in_range_on_disagree(self):
        """Exposure scalar stays within template bounds on disagreement path."""
        rule = _make_states([TRENDING])
        post = _make_posteriors([[0.1, 0.7, 0.2]])  # disagree
        result = RegimeBlender(beta=0.3).blend(rule, post)

        exp = result["exposure_scalar"].iloc[0]
        assert exp >= EXPOSURE_SCALAR[STRESS] - 1e-9
        assert exp <= EXPOSURE_SCALAR[TRENDING] + 1e-9

    def test_beta_zero_matches_old_fallback(self):
        """beta=0 on disagree gives identical result to the old pure-fallback behavior."""
        rule = _make_states([TRENDING, CHOPPY, STRESS])
        # All three disagree: HMM says something different from rule
        post = _make_posteriors([
            [0.1, 0.7, 0.2],  # HMM=CHOPPY, rule=TRENDING
            [0.7, 0.1, 0.2],  # HMM=TRENDING, rule=CHOPPY
            [0.7, 0.2, 0.1],  # HMM=TRENDING, rule=STRESS
        ])

        result = RegimeBlender(beta=0.0).blend(rule, post)

        # Each row should match the pure rule-based template
        regimes = [TRENDING, CHOPPY, STRESS]
        for i, regime in enumerate(regimes):
            for book in BOOKS:
                assert abs(result[book].iloc[i] - BOOK_WEIGHTS[regime][book]) < 1e-9
            assert abs(
                result["exposure_scalar"].iloc[i] - EXPOSURE_SCALAR[regime]
            ) < 1e-9
