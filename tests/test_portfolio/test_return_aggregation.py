"""Tests for portfolio return aggregation (simple-return basis).

PRISM aggregates per-asset returns into a portfolio return using SIMPLE
(arithmetic) returns, because simple returns are cross-sectionally additive
(R_p = Σ wᵢ·rᵢ) while log returns are not. The pipeline stores per-asset returns
as LOG returns (FeatureStore.log_returns), so the aggregation helper converts each
leg to a simple return via expm1 before the weighted sum.

These cases are chosen so the simple-return answer differs materially from the
(incorrect) weighted-log answer, locking the convention against regression.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.portfolio.pipeline_v4 import weighted_simple_return


class TestWeightedSimpleReturn:
    def test_single_asset_full_weight_returns_simple_not_log(self) -> None:
        # A 10% gain: log return is ln(1.10) ≈ 0.09531; the portfolio return must
        # be the SIMPLE return 0.10, not the log return.
        log_rets = pd.Series({"BTC": np.log(1.10)})
        weights = pd.Series({"BTC": 1.0})
        assert weighted_simple_return(weights, log_rets) == \
            __import__("pytest").approx(0.10)

    def test_two_assets_cross_sectional_additivity(self) -> None:
        # +20% and -10%, equal weight. Correct simple-return portfolio return:
        #   0.5·(0.20) + 0.5·(-0.10) = 0.05.
        # The weighted-LOG answer would be 0.5·ln(1.2)+0.5·ln(0.9) ≈ 0.03845.
        log_rets = pd.Series({"BTC": np.log(1.20), "ETH": np.log(0.90)})
        weights = pd.Series({"BTC": 0.5, "ETH": 0.5})
        assert weighted_simple_return(weights, log_rets) == \
            __import__("pytest").approx(0.05)

    def test_weight_on_asset_missing_from_returns_contributes_zero(self) -> None:
        # ETH has a weight but no return on this bar → treated as 0% (reindex+fillna),
        # so only BTC's +10% contributes.
        log_rets = pd.Series({"BTC": np.log(1.10)})
        weights = pd.Series({"BTC": 1.0, "ETH": 0.5})
        assert weighted_simple_return(weights, log_rets) == \
            __import__("pytest").approx(0.10)

    def test_short_position_simple_return(self) -> None:
        # Short 100% an asset that falls 20% (log ret ln(0.8)): simple ret = -0.20,
        # weight = -1.0 → portfolio return = (-1.0)·(-0.20) = +0.20.
        log_rets = pd.Series({"BTC": np.log(0.80)})
        weights = pd.Series({"BTC": -1.0})
        assert weighted_simple_return(weights, log_rets) == \
            __import__("pytest").approx(0.20)

    def test_empty_weights_returns_zero(self) -> None:
        log_rets = pd.Series({"BTC": np.log(1.10)})
        weights = pd.Series(dtype=float)
        assert weighted_simple_return(weights, log_rets) == 0.0
