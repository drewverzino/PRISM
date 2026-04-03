"""Rule-based regime classifier.

Uses three market indicators to classify each day into one of three regimes:

* ADX(14) on BTC OHLCV — directional trend strength
* Parkinson vol ratio (30d / 90d) on BTC — short vs long-term vol elevation
* Breadth — fraction of universe assets above their 50d moving average

Decision logic
--------------
1. ``is_stress`` : vol_ratio > 1.5 AND breadth < 0.40
2. ``is_trending``: ADX > 25 AND NOT is_stress
3. ``is_choppy``  : NOT trending AND NOT stress

Outputs integer states with a 2-period persistence filter: a state switch
only sticks after the new state holds for 2 consecutive days. This prevents
spurious single-day flips that would whipsaw the portfolio.

State codes match the template constants (0=TRENDING, 1=CHOPPY, 2=STRESS).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.regime.templates import CHOPPY, STRESS, TRENDING


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------

class RuleBasedClassifier:
    """Compute the rule-based regime state series from a FeatureStore.

    Parameters
    ----------
    adx_window:
        ADX smoothing period (Wilder's MA). Default 14.
    adx_threshold:
        ADX level above which directional trending is confirmed. Default 28
        (raised from equity-standard 25 because crypto's higher baseline vol
        causes the standard threshold to fire too frequently).
    vol_ratio_threshold:
        30d/90d Parkinson vol ratio above which elevated vol is flagged. Default 1.3.
    breadth_threshold:
        Fraction of universe above 50d MA above which trending breadth condition is met.
        Default 0.55.
    funding_neg_threshold:
        Annualized funding rate below which extreme negative funding triggers stress.
        Default -0.15 * 3 * 365 = -164.25 (corresponding to -15% per 8h period).
    funding_pos_threshold:
        Annualized funding rate above which extreme positive funding triggers stress.
        Default 0.07 * 3 * 365 = 76.65 (corresponding to +7% per 8h period).
    persistence:
        Minimum consecutive days a new state must hold before the confirmed state
        switches. Default 2.
    primary_sym:
        Symbol used for ADX, vol ratio, and funding. Default ``"BTC"``.
    """

    def __init__(
        self,
        adx_window: int = 14,
        adx_threshold: float = 28.0,
        vol_ratio_threshold: float = 1.3,
        breadth_threshold: float = 0.55,
        funding_neg_threshold: float = -0.15 * 3 * 365,
        funding_pos_threshold: float = 0.07 * 3 * 365,
        persistence: int = 2,
        primary_sym: str = "BTC",
    ) -> None:
        self.adx_window = adx_window
        self.adx_threshold = adx_threshold
        self.vol_ratio_threshold = vol_ratio_threshold
        self.breadth_threshold = breadth_threshold
        self.funding_neg_threshold = funding_neg_threshold
        self.funding_pos_threshold = funding_pos_threshold
        self.persistence = persistence
        self.primary_sym = primary_sym

    def compute(self, fs) -> pd.Series:
        """Return daily regime states for the full FeatureStore date range.

        Parameters
        ----------
        fs:
            :class:`~src.data.features.FeatureStore` for the desired date range.

        Returns
        -------
        pd.Series
            Integer state series indexed by date string.
            Values: 0=TRENDING, 1=CHOPPY, 2=STRESS.
            NaN where insufficient history for indicators.
        """
        ohlcv = fs.ohlcv(self.primary_sym)
        high = ohlcv.get("high", pd.Series(dtype=float))
        low = ohlcv.get("low", pd.Series(dtype=float))
        close = ohlcv.get("close", pd.Series(dtype=float))

        adx = _compute_adx(high, low, close, window=self.adx_window)

        vol_30 = fs.parkinson_vol(self.primary_sym, window=30)
        vol_90 = fs.parkinson_vol(self.primary_sym, window=90)
        vol_ratio = vol_30 / (vol_90 + 1e-8)

        prices = fs.price_panel()
        above_50 = (prices > prices.rolling(50, min_periods=25).mean()).mean(axis=1)

        funding_ann = fs.funding_rate(self.primary_sym) * 3 * 365

        # Align all indicators to common index
        idx = adx.index
        vol_ratio = vol_ratio.reindex(idx)
        above_50 = above_50.reindex(idx)
        funding_ann = funding_ann.reindex(idx)

        raw_states = _classify(
            adx,
            vol_ratio,
            above_50,
            funding_ann,
            adx_threshold=self.adx_threshold,
            vol_ratio_threshold=self.vol_ratio_threshold,
            breadth_threshold=self.breadth_threshold,
            funding_neg_threshold=self.funding_neg_threshold,
            funding_pos_threshold=self.funding_pos_threshold,
        )

        return _apply_persistence_filter(raw_states, min_periods=self.persistence)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _compute_adx(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    window: int = 14,
) -> pd.Series:
    """Compute ADX using Wilder's smoothing (approximated by EWM alpha=1/window).

    Returns a Series of the same length as inputs, with NaN during burn-in.
    """
    # True Range
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)

    # Directional Movement
    up_move = high.diff()
    down_move = -low.diff()
    pdm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    ndm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)

    # Wilder's smoothing: EWM with alpha=1/window, adjust=False
    alpha = 1.0 / window
    kw = {"alpha": alpha, "adjust": False, "min_periods": window}
    atr = tr.ewm(**kw).mean()
    apdm = pdm.ewm(**kw).mean()
    andm = ndm.ewm(**kw).mean()

    pdi = 100.0 * apdm / (atr + 1e-8)
    ndi = 100.0 * andm / (atr + 1e-8)
    dx = 100.0 * (pdi - ndi).abs() / (pdi + ndi + 1e-8)
    adx = dx.ewm(**kw).mean()
    return adx


def _classify(
    adx: pd.Series,
    vol_ratio: pd.Series,
    breadth: pd.Series,
    funding_ann: pd.Series,
    adx_threshold: float,
    vol_ratio_threshold: float,
    breadth_threshold: float,
    funding_neg_threshold: float,
    funding_pos_threshold: float,
) -> pd.Series:
    """Apply the three-way decision rule; return integer states with NaN on bad rows.

    Stress triggers (any of):
    - vol_ratio > threshold (short-term vol elevated relative to long-term)
    - breadth < 0.25 (severe breadth collapse)
    - funding rate extremely negative or positive (crowded positioning)

    Trending requires:
    - ADX > threshold AND vol_ratio < threshold AND breadth > breadth_threshold
    """
    # Stress: vol spike OR extreme funding (event-driven conditions only).
    # Breadth is NOT a standalone stress trigger because with 5 correlated crypto
    # assets, breadth=0 (0/5 above 50d MA) fires ~36% of the time — that's just
    # the bear market, not a sudden stress event. Breadth is used in the trending
    # condition instead (breadth > threshold required for trending).
    is_stress = (
        (vol_ratio > vol_ratio_threshold)
        | (funding_ann < funding_neg_threshold)
        | (funding_ann > funding_pos_threshold)
    )
    # Trending: strong directional movement with healthy breadth, not in stress
    is_trending = (adx > adx_threshold) & (vol_ratio < vol_ratio_threshold) & (breadth > breadth_threshold) & ~is_stress
    # Everything else is choppy
    raw = pd.Series(CHOPPY, index=adx.index, dtype="Int64")
    raw[is_trending] = TRENDING
    raw[is_stress] = STRESS

    # Propagate NaN where any indicator is NaN (funding NaN is tolerable — skip it)
    any_nan = adx.isna() | vol_ratio.isna() | breadth.isna()
    raw[any_nan] = pd.NA
    return raw


def _apply_persistence_filter(states: pd.Series, min_periods: int = 2) -> pd.Series:
    """Suppress single-day state flips.

    A state change is only confirmed once the new state has appeared for
    ``min_periods`` consecutive days.  NaN days are passed through unchanged
    (neither confirming nor breaking a run).
    """
    raw = states.values
    out = raw.copy()
    confirmed = None

    for i, val in enumerate(raw):
        if pd.isna(val):
            out[i] = pd.NA
            continue

        if confirmed is None:
            confirmed = int(val)
            out[i] = confirmed
            continue

        # Check whether the last min_periods non-NaN raw values are all the same
        if int(val) != confirmed and i >= min_periods - 1:
            # Look back min_periods non-NaN values
            run = []
            j = i
            while len(run) < min_periods and j >= 0:
                if not pd.isna(raw[j]):
                    run.append(int(raw[j]))
                j -= 1
            if len(run) == min_periods and len(set(run)) == 1:
                confirmed = run[0]

        out[i] = confirmed

    return pd.Series(out, index=states.index, dtype="Int64")
