"""Tests for src/signals/ic_weighting.py."""

import numpy as np
import pandas as pd
import pytest

from src.signals.ic_weighting import (
    FLOOR_DELTA,
    LAMBDA_CROSS,
    LAMBDA_WITHIN,
    _james_stein_shrink,
    compute_book_weights,
    compute_feature_weights,
    should_refit,
)


# ---------------------------------------------------------------------------
# James-Stein shrinkage unit tests
# ---------------------------------------------------------------------------

class TestJamesSteinShrink:
    def test_output_sums_to_one(self):
        ic = {"a": 0.05, "b": 0.03, "c": 0.02}
        w = _james_stein_shrink(ic, lam=LAMBDA_WITHIN)
        assert sum(w.values()) == pytest.approx(1.0, abs=1e-9)

    def test_output_keys_match_input(self):
        ic = {"f1": 0.04, "f2": 0.01, "f3": 0.06}
        w = _james_stein_shrink(ic, lam=LAMBDA_WITHIN)
        assert set(w.keys()) == set(ic.keys())

    def test_all_weights_above_floor(self):
        ic = {"a": 0.10, "b": 0.001, "c": 0.0}
        w = _james_stein_shrink(ic, lam=LAMBDA_WITHIN, floor=FLOOR_DELTA)
        for k, v in w.items():
            assert v >= FLOOR_DELTA - 1e-9, f"weight[{k}]={v} below floor"

    def test_all_negative_ic_falls_back_to_uniform(self):
        ic = {"a": -0.05, "b": -0.02, "c": -0.10}
        w = _james_stein_shrink(ic, lam=LAMBDA_WITHIN)
        # All-negative -> uniform raw; JS shrinks toward uniform -> remains uniform
        n = len(ic)
        for v in w.values():
            assert v == pytest.approx(1.0 / n, abs=0.01)

    def test_shrinkage_reduces_concentration(self):
        """JS shrinkage should reduce the gap between max and min weights."""
        ic = {"a": 0.20, "b": 0.01, "c": 0.01}
        w_raw_total = 0.20 + 0.01 + 0.01
        w_raw = {"a": 0.20 / w_raw_total, "b": 0.01 / w_raw_total, "c": 0.01 / w_raw_total}
        w_shrunk = _james_stein_shrink(ic, lam=LAMBDA_WITHIN, floor=0.0)
        raw_spread = max(w_raw.values()) - min(w_raw.values())
        shrunk_spread = max(w_shrunk.values()) - min(w_shrunk.values())
        assert shrunk_spread < raw_spread

    def test_zero_lambda_returns_raw_weights(self):
        ic = {"a": 0.06, "b": 0.04, "c": 0.02}
        w = _james_stein_shrink(ic, lam=0.0, floor=0.0)
        total = sum(max(v, 0) for v in ic.values())
        for k in ic:
            expected = max(ic[k], 0) / total
            assert w[k] == pytest.approx(expected, abs=1e-9)

    def test_single_feature_gets_weight_one(self):
        ic = {"f1": 0.05}
        w = _james_stein_shrink(ic, lam=LAMBDA_WITHIN)
        assert w["f1"] == pytest.approx(1.0, abs=1e-9)


# ---------------------------------------------------------------------------
# compute_book_weights
# ---------------------------------------------------------------------------

class TestComputeBookWeights:
    def test_output_sums_to_one(self):
        ic = {"tf": 0.05, "ct": 0.03, "fc": 0.04}
        w = compute_book_weights(ic)
        assert sum(w.values()) == pytest.approx(1.0, abs=1e-9)

    def test_output_keys_are_books(self):
        ic = {"tf": 0.05, "ct": 0.03, "fc": 0.04}
        w = compute_book_weights(ic)
        assert set(w.keys()) == {"tf", "ct", "fc"}

    def test_all_weights_above_floor(self):
        ic = {"tf": 0.05, "ct": -0.01, "fc": 0.02}
        w = compute_book_weights(ic)
        for k, v in w.items():
            assert v >= FLOOR_DELTA - 1e-9

    def test_cross_lambda_less_shrinkage_than_within(self):
        """Cross-book shrinkage (0.20) is less than within-book (0.30)."""
        assert LAMBDA_CROSS < LAMBDA_WITHIN

    def test_higher_ic_gets_higher_weight(self):
        ic = {"tf": 0.10, "ct": 0.01, "fc": 0.01}
        w = compute_book_weights(ic)
        assert w["tf"] > w["ct"]
        assert w["tf"] > w["fc"]


# ---------------------------------------------------------------------------
# compute_feature_weights (integration — uses compute_pooled_ic internally)
# ---------------------------------------------------------------------------

class TestComputeFeatureWeights:
    def _make_fixture(self, n_assets=5, n_days=200, seed=42):
        rng = np.random.default_rng(seed)
        dates = pd.date_range("2022-01-01", periods=n_days, freq="D")
        assets = [f"A{i}" for i in range(n_assets)]
        returns = pd.DataFrame(
            rng.normal(0, 0.01, (n_days, n_assets)),
            index=dates,
            columns=assets,
        )
        # Build two feature panels: f1 mildly predictive, f2 noise
        f1 = returns.shift(5) * 0.5 + pd.DataFrame(
            rng.normal(0, 0.02, (n_days, n_assets)), index=dates, columns=assets
        )
        f2 = pd.DataFrame(
            rng.normal(0, 1, (n_days, n_assets)), index=dates, columns=assets
        )
        return {"f1": f1, "f2": f2}, returns

    def test_output_sums_to_one(self):
        panels, returns = self._make_fixture()
        t = returns.index[150]
        w = compute_feature_weights(panels, returns, t=t, h=5, W=63)
        assert sum(w.values()) == pytest.approx(1.0, abs=1e-9)

    def test_output_keys_match_panels(self):
        panels, returns = self._make_fixture()
        t = returns.index[150]
        w = compute_feature_weights(panels, returns, t=t, h=5, W=63)
        assert set(w.keys()) == set(panels.keys())

    def test_all_weights_positive(self):
        panels, returns = self._make_fixture()
        t = returns.index[150]
        w = compute_feature_weights(panels, returns, t=t, h=5, W=63)
        for k, v in w.items():
            assert v > 0, f"weight[{k}] = {v} is not positive"


# ---------------------------------------------------------------------------
# should_refit
# ---------------------------------------------------------------------------

class TestShouldRefit:
    def test_none_last_refit_always_refits(self):
        any_date = pd.Timestamp("2024-01-15")
        assert should_refit(any_date, last_refit=None) is True

    def test_friday_after_21_days_triggers_refit(self):
        # Find a Friday
        friday = pd.Timestamp("2024-03-01")  # 2024-03-01 is a Friday
        last = friday - pd.Timedelta(days=21)
        assert should_refit(friday, last_refit=last) is True

    def test_non_friday_does_not_trigger(self):
        thursday = pd.Timestamp("2024-02-29")  # 2024-02-29 is a Thursday
        last = thursday - pd.Timedelta(days=25)
        assert should_refit(thursday, last_refit=last) is False

    def test_friday_less_than_21_days_does_not_trigger(self):
        friday = pd.Timestamp("2024-03-01")
        last = friday - pd.Timedelta(days=14)
        assert should_refit(friday, last_refit=last) is False

    def test_friday_exactly_21_days_triggers(self):
        friday = pd.Timestamp("2024-03-01")
        last = friday - pd.Timedelta(days=21)
        assert should_refit(friday, last_refit=last) is True
