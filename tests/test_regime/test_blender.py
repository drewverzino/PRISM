"""Tests for RegimeBlender."""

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


class TestBlenderOutput:
    def test_returns_dataframe(self):
        rule = _make_states([TRENDING])
        post = _make_posteriors([[0.7, 0.2, 0.1]])
        result = RegimeBlender().blend(rule, post)
        assert isinstance(result, pd.DataFrame)

    def test_has_required_columns(self):
        rule = _make_states([TRENDING])
        post = _make_posteriors([[1.0, 0.0, 0.0]])
        result = RegimeBlender().blend(rule, post)
        assert set(result.columns) == set(BOOKS + ["exposure_scalar"])

    def test_same_index_as_rule_states(self):
        rule = _make_states([TRENDING, CHOPPY, STRESS])
        post = _make_posteriors([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        result = RegimeBlender().blend(rule, post)
        assert list(result.index) == list(rule.index)

    def test_book_weights_sum_to_one(self):
        rule = _make_states([TRENDING, CHOPPY, STRESS])
        post = _make_posteriors([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.1, 0.2, 0.7]])
        result = RegimeBlender().blend(rule, post)
        row_sums = result[BOOKS].sum(axis=1)
        assert (row_sums - 1.0).abs().max() < 1e-9

    def test_exposure_scalar_in_range(self):
        rule = _make_states([TRENDING, CHOPPY, STRESS])
        post = _make_posteriors([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.1, 0.2, 0.7]])
        result = RegimeBlender().blend(rule, post)
        exp = result["exposure_scalar"]
        assert (exp >= EXPOSURE_SCALAR[STRESS] - 1e-9).all()
        assert (exp <= EXPOSURE_SCALAR[TRENDING] + 1e-9).all()

    def test_all_weights_non_negative(self):
        rule = _make_states([TRENDING, CHOPPY, STRESS])
        post = _make_posteriors([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.1, 0.2, 0.7]])
        result = RegimeBlender().blend(rule, post)
        assert (result[BOOKS] >= -1e-9).all().all()


class TestAgreementLogic:
    def test_agreement_uses_alpha_blended_weights(self):
        """When HMM and rule agree, weights are alpha-blended (alpha=0.5 default)."""
        rule = _make_states([TRENDING])
        # HMM primary = TRENDING (argmax=0), agrees with rule
        post = _make_posteriors([[0.7, 0.2, 0.1]])
        result = RegimeBlender().blend(rule, post)

        # alpha=0.5: 0.5 * rule_one_hot + 0.5 * hmm_posteriors @ templates
        hmm_tfl = (
            0.7 * BOOK_WEIGHTS[TRENDING]["tfl"]
            + 0.2 * BOOK_WEIGHTS[CHOPPY]["tfl"]
            + 0.1 * BOOK_WEIGHTS[STRESS]["tfl"]
        )
        expected_tfl = 0.5 * BOOK_WEIGHTS[TRENDING]["tfl"] + 0.5 * hmm_tfl
        assert abs(result["tfl"].iloc[0] - expected_tfl) < 1e-9

    def test_agreement_exposure_is_alpha_blended(self):
        rule = _make_states([TRENDING])
        post = _make_posteriors([[0.7, 0.2, 0.1]])
        result = RegimeBlender().blend(rule, post)
        hmm_exp = (
            0.7 * EXPOSURE_SCALAR[TRENDING]
            + 0.2 * EXPOSURE_SCALAR[CHOPPY]
            + 0.1 * EXPOSURE_SCALAR[STRESS]
        )
        expected_exp = 0.5 * EXPOSURE_SCALAR[TRENDING] + 0.5 * hmm_exp
        assert abs(result["exposure_scalar"].iloc[0] - expected_exp) < 1e-9

    def test_disagreement_default_beta_falls_back_to_rule(self):
        """Default beta=0.0: disagreement falls back to pure rule-based weights."""
        rule = _make_states([TRENDING])
        post = _make_posteriors([[0.1, 0.8, 0.1]])  # HMM primary = CHOPPY
        blender = RegimeBlender()  # default beta=0.0
        result = blender.blend(rule, post)

        # With beta=0.0, disagreement → pure rule-based
        expected_tfl = BOOK_WEIGHTS[TRENDING]["tfl"]
        assert abs(result["tfl"].iloc[0] - expected_tfl) < 1e-9

    def test_disagreement_uses_beta_blended_weights(self):
        """When beta>0 and HMM disagrees → beta-blended weights."""
        rule = _make_states([TRENDING])
        post = _make_posteriors([[0.1, 0.8, 0.1]])  # HMM primary = CHOPPY
        blender = RegimeBlender(beta=0.3)  # explicit non-zero beta
        result = blender.blend(rule, post)

        # Compute expected: (1-beta)*rule + beta*(post @ templates)
        hmm_tfl = (
            0.1 * BOOK_WEIGHTS[TRENDING]["tfl"]
            + 0.8 * BOOK_WEIGHTS[CHOPPY]["tfl"]
            + 0.1 * BOOK_WEIGHTS[STRESS]["tfl"]
        )
        expected_tfl = (1 - 0.3) * BOOK_WEIGHTS[TRENDING]["tfl"] + 0.3 * hmm_tfl
        assert abs(result["tfl"].iloc[0] - expected_tfl) < 1e-9

    def test_nan_posteriors_fall_back_to_rule_based(self):
        """NaN HMM posteriors (burn-in period) → always use rule-based weights."""
        rule = _make_states([STRESS])
        post = _make_posteriors([[np.nan, np.nan, np.nan]])
        result = RegimeBlender().blend(rule, post)

        expected_tfl = BOOK_WEIGHTS[STRESS]["tfl"]
        assert abs(result["tfl"].iloc[0] - expected_tfl) < 1e-9

    def test_missing_hmm_date_falls_back_to_rule_based(self):
        """If HMM posteriors have no entry for a date → rule-based fallback."""
        rule = _make_states([CHOPPY])
        # Empty posteriors (no dates overlap)
        post = pd.DataFrame(columns=[0, 1, 2])
        result = RegimeBlender().blend(rule, post)

        expected_tfl = BOOK_WEIGHTS[CHOPPY]["tfl"]
        assert abs(result["tfl"].iloc[0] - expected_tfl) < 1e-9

    def test_one_hot_posteriors_match_template_exactly(self):
        """Posterior = [0, 1, 0] agreeing with CHOPPY rule → exact CHOPPY weights."""
        rule = _make_states([CHOPPY])
        post = _make_posteriors([[0.0, 1.0, 0.0]])  # HMM primary = CHOPPY, agrees
        result = RegimeBlender().blend(rule, post)

        for book in BOOKS:
            assert abs(result[book].iloc[0] - BOOK_WEIGHTS[CHOPPY][book]) < 1e-9
        assert abs(result["exposure_scalar"].iloc[0] - EXPOSURE_SCALAR[CHOPPY]) < 1e-9
