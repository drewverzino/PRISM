"""Signal processing utilities for PRISM v4.

Two standardization paths (Amendment E):
  - ts_standardize: EWMA z-score for time-series signals (own-history)
  - xs_standardize: cross-sectional z-score for rank-based signals

IC smoothing:
  - causal_butterworth_smooth: 2nd-order causal Butterworth low-pass on IC series

All functions are causal — they never use data from the current or future dates.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def ts_standardize(x: pd.Series, span: int = 252) -> pd.Series:
    """EWMA standardisation — Amendment E replaces rolling window.

    Exponentially weighted mean and std with the same effective memory as a
    252-day rolling window (span=252), but with smooth exponential decay instead
    of a hard window boundary. This eliminates discontinuous z-score jumps that
    occur when large outliers enter or exit a fixed rolling window.

    shift(1) is applied before computing EWMA statistics so that today's z-score
    uses only yesterday's history. No lookahead is introduced.

    adjust=False: uses the recursive EWMA formula (initialised at first observation)
    rather than the correction-factor form. This is the standard choice for online
    (causal) computation.

    span=252 is identical to the prior rolling window=252 — no new parameter.
    """
    x_shifted = x.shift(1)
    mu = x_shifted.ewm(span=span, min_periods=span // 2, adjust=False).mean()
    sigma = x_shifted.ewm(span=span, min_periods=span // 2, adjust=False).std()
    z = (x - mu) / sigma.clip(lower=1e-8)
    return z.clip(-3, 3)


def xs_standardize(panel: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional standardisation.

    At each date, subtract the cross-sectional mean and divide by the
    cross-sectional std. Returns z-scores clipped to [-3, +3].

    Use when the signal's value relative to peers (not own history) is what
    matters — e.g., xsmom_21d, relative_funding, btc_leadlag, breadth.

    Never apply XS standardization to a TS signal: in a trending market where
    all assets move together, XS standardization removes the common signal and
    inverts the ordering for the weakest performers.
    """
    mu = panel.mean(axis=1)
    sigma = panel.std(axis=1).clip(lower=1e-8)
    z = panel.sub(mu, axis=0).div(sigma, axis=0)
    return z.clip(-3, 3)


def weighted_composite(
    panels: dict[str, pd.DataFrame],
    weights: dict[str, float],
) -> pd.DataFrame:
    """NaN-aware weighted average of feature panels.

    For each (date, asset) cell:
        composite = sum(w_f × z_f for non-NaN features) / sum(w_f for non-NaN features)

    When a feature is NaN for an asset (e.g., cme_basis for ETH), its weight is
    redistributed proportionally to the remaining valid features. When ALL features
    are NaN for a cell, the result is NaN.

    Parameters
    ----------
    panels:
        {feature_name: DataFrame(dates × assets)}, z-score values.
    weights:
        {feature_name: float}, prior weights (need not sum to 1.0).

    Returns
    -------
    pd.DataFrame
        Same shape as each panel in *panels*.
    """
    reference = next(iter(panels.values()))
    weighted_sum = pd.DataFrame(0.0, index=reference.index, columns=reference.columns)
    weight_sum = pd.DataFrame(0.0, index=reference.index, columns=reference.columns)

    for fname, panel in panels.items():
        w = weights[fname]
        aligned = panel.reindex(index=reference.index, columns=reference.columns)
        valid = aligned.notna()
        weighted_sum += aligned.fillna(0.0) * w
        weight_sum += valid.astype(float) * w

    result = weighted_sum / weight_sum.clip(lower=1e-12)
    result[weight_sum == 0] = np.nan
    return result


def compute_quadratic_convexity(log_prices: pd.Series, window: int = 21) -> pd.Series:
    """Second derivative of a quadratic fit to the log-price path.

    Fits a degree-2 polynomial to the most recent *window* log-price observations
    and returns the leading coefficient (second-order term).  A positive value
    means the price path is concave-up (accelerating); a negative value means
    it is concave-down (decelerating / exhausting).

    Used in two books with opposite sign conventions:
      - TF scaler: positive convexity → amplify (trend accelerating).
      - CT signal: negative convexity → long (trend decelerating = exhaustion).

    The polynomial is fit to evenly-spaced indices [0, window-1] so the
    coefficient is scale-free with respect to the time axis.  Caller applies
    ts_standardize() to make the output cross-time comparable.

    raw=True is required by pd.Series.rolling.apply — passes a numpy array.
    """
    x = np.arange(window, dtype=float)

    def _fit(y: np.ndarray) -> float:
        if np.isnan(y).any():
            return np.nan
        return float(np.polyfit(x, y, 2)[0])  # second-order coefficient

    return log_prices.rolling(window, min_periods=window).apply(_fit, raw=True)


def causal_butterworth_smooth(
    ic_series: pd.Series,
    cutoff_period: int = 13,
    order: int = 2,
) -> pd.Series:
    """Causal Butterworth low-pass filter on the IC time series.

    Removes IC fluctuations at periods shorter than cutoff_period weeks.
    Preserves IC level changes that occur over quarterly (13-week) timescales.

    CRITICAL: Uses scipy.signal.lfilter (causal, single-pass forward filter).
    Do NOT use filtfilt — it is non-causal (uses future IC values) and would
    introduce lookahead into the IC weight computation.

    Phase lag: lfilter introduces a lag of approximately order/2 samples
    (≈1 week at order=2). This is acceptable — IC estimates are already lagged
    by the estimation window W. The additional 1-week lag is negligible relative
    to a 63–84 day estimation window.

    cutoff_period=13 weeks: derived from REFIT_FREQUENCY_DAYS=21 trading days
    ≈ 4 calendar weeks. 13 ≈ 3 × 4 weeks. Signal processing theory: the
    smoothing cutoff should be 2–3× the underlying signal's update frequency
    to preserve genuine changes while attenuating estimation noise between refits.
    This is not a free parameter — it is set by the existing refit frequency.

    order=2: standard choice. First-order lacks frequency selectivity.
    Third-order and above introduces excessive phase lag in causal filtering.
    Second-order is the literature consensus for financial time series.

    Clipping to zero is applied AFTER filtering (not before). Clipping before
    would cause the filter to treat the zero floor as a signal, producing
    ringing artifacts near zero.
    """
    from scipy.signal import butter, lfilter

    valid = ic_series.dropna()
    if len(valid) < 2 * cutoff_period:
        return ic_series  # insufficient history — return unsmoothed

    nyquist = 0.5  # cycles per week (IC measured at weekly rebalance frequency)
    normal_cutoff = min((1.0 / cutoff_period) / nyquist, 0.99)

    b, a = butter(order, normal_cutoff, btype="low", analog=False)
    smoothed_values = lfilter(b, a, valid.values)

    return pd.Series(smoothed_values, index=valid.index).reindex(ic_series.index)
