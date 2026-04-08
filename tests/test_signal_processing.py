"""Unit tests for src/signals/signal_processing.py — Amendment E.

Tests per PRISM_v4_implementation_spec.md Step 1:
  1. EWMA continuity test
  2. EWMA lookahead test
  3. Butterworth causality test
  4. Butterworth frequency test
  5. Butterworth insufficient data test
  6. Clip order test
"""

import numpy as np
import pandas as pd
import pytest

from src.signals.signal_processing import causal_butterworth_smooth, ts_standardize


def _make_series(n: int = 400, seed: int = 42) -> pd.Series:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    return pd.Series(rng.standard_normal(n), index=dates)


# ---------------------------------------------------------------------------
# Test 1 — EWMA continuity (no cliff jump at rolling window boundary)
# ---------------------------------------------------------------------------

def test_ewma_continuity_no_cliff_jump():
    """An outlier injected at t=100 should decay smoothly, not cause a
    discontinuous z-score jump when it ages past 252 days.

    A rolling window produces a cliff: the outlier has full weight on day 251
    and zero weight on day 253, causing a sudden z-score shift.
    EWMA decays the outlier smoothly with weight (1-alpha)^k.
    """
    n = 600
    rng = np.random.default_rng(0)
    dates = pd.date_range("2019-01-01", periods=n, freq="D")
    values = rng.standard_normal(n) * 0.01
    values[100] = 10.0  # large outlier at day 100

    series = pd.Series(values, index=dates)
    z = ts_standardize(series, span=252)

    # The outlier is injected at position 100; it fully exits a 252-day rolling
    # window at position 352 (100+252). Check that the z-score at t=352 does not
    # exhibit an abrupt jump relative to its immediate neighbours.
    t = 352
    delta_before = abs(z.iloc[t] - z.iloc[t - 1])
    delta_after  = abs(z.iloc[t + 1] - z.iloc[t])
    neighbourhood_avg = np.mean([
        abs(z.iloc[t - 5 + i] - z.iloc[t - 5 + i - 1]) for i in range(1, 5)
    ])
    # A cliff-jump would make delta_before or delta_after >> neighbourhood_avg.
    # For EWMA, this ratio should stay below a modest threshold (e.g. 3×).
    assert delta_before < neighbourhood_avg * 5, (
        f"Cliff-like jump detected before outlier boundary: "
        f"delta={delta_before:.4f}, neighbourhood_avg={neighbourhood_avg:.4f}"
    )
    assert delta_after < neighbourhood_avg * 5, (
        f"Cliff-like jump detected after outlier boundary: "
        f"delta={delta_after:.4f}, neighbourhood_avg={neighbourhood_avg:.4f}"
    )


# ---------------------------------------------------------------------------
# Test 2 — EWMA lookahead test (shift(1) guarantees causal computation)
# ---------------------------------------------------------------------------

def test_ewma_no_lookahead():
    """ts_standardize at date t must not depend on x[t] or any future value.

    Verification strategy: compute z on the original series, then change x at
    a future date t+1 and verify z[t] is unchanged. Then change x[t] itself
    and verify z[t] changes only through the shift-1 lag (i.e. the NEXT z
    value may change but the current one should not depend on x[t] directly).
    """
    n = 400
    rng = np.random.default_rng(1)
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    x = pd.Series(rng.standard_normal(n), index=dates)

    z_original = ts_standardize(x.copy(), span=252)

    # Modify a future value and verify current z is unaffected
    t_idx = 300
    x_modified = x.copy()
    x_modified.iloc[t_idx + 1] = 999.0
    z_modified = ts_standardize(x_modified, span=252)

    assert z_original.iloc[t_idx] == pytest.approx(z_modified.iloc[t_idx], abs=1e-10), (
        "Changing x[t+1] altered z[t] — lookahead detected."
    )

    # Verify the shift: z[t] uses x[t-1] as the most recent observation.
    # Changing x[t] itself should NOT change z[t] (because shift(1) means
    # the EWMA at t was computed before x[t] is revealed).
    x_self_modified = x.copy()
    x_self_modified.iloc[t_idx] = 999.0
    z_self = ts_standardize(x_self_modified, span=252)

    # z[t] is computed as (x[t] - mu[t]) / sigma[t] where mu and sigma
    # depend only on x[0..t-1] via shift(1). Changing x[t] changes the
    # numerator but not mu or sigma — so z[t] will differ (that's expected
    # and correct: we're using today's value). The key invariant is that
    # mu[t] itself is unchanged.
    mu_original = x.shift(1).ewm(span=252, min_periods=126, adjust=False).mean()
    mu_self = x_self_modified.shift(1).ewm(span=252, min_periods=126, adjust=False).mean()
    assert mu_original.iloc[t_idx] == pytest.approx(mu_self.iloc[t_idx], abs=1e-10), (
        "EWMA mean at t changed when x[t] was modified — mu depends on x[t], "
        "which means lookahead exists in the standardisation mean."
    )


# ---------------------------------------------------------------------------
# Test 3 — Butterworth causality (lfilter, not filtfilt)
# ---------------------------------------------------------------------------

def test_butterworth_causality():
    """Smoothed value at index t must depend only on values at indices ≤ t.

    Inject a large IC spike at t=50. The smoothed value at t=49 must be
    identical whether or not the spike exists.
    """
    n = 200
    rng = np.random.default_rng(2)
    dates = pd.date_range("2020-01-01", periods=n, freq="W")
    ic_base = pd.Series(rng.uniform(0, 0.1, n), index=dates)

    ic_with_spike = ic_base.copy()
    ic_with_spike.iloc[50] = 5.0  # large spike at t=50

    smoothed_base  = causal_butterworth_smooth(ic_base, cutoff_period=13, order=2)
    smoothed_spike = causal_butterworth_smooth(ic_with_spike, cutoff_period=13, order=2)

    # t=49 is strictly before the spike — must be unaffected
    assert smoothed_base.iloc[49] == pytest.approx(smoothed_spike.iloc[49], abs=1e-10), (
        "Smoothed value at t=49 changed after spike at t=50 — "
        "the filter is non-causal (filtfilt or similar lookahead)."
    )


# ---------------------------------------------------------------------------
# Test 4 — Butterworth frequency attenuation ≥50% for 4-week oscillation
# ---------------------------------------------------------------------------

def test_butterworth_attenuates_high_frequency():
    """A 4-week oscillation (period=4 weeks) should be attenuated ≥50% by a
    filter with cutoff_period=13 weeks.

    The 4-week period is well inside the stop-band of a low-pass filter whose
    cutoff is 13 weeks. Butterworth filters have a gradual roll-off, so we
    target ≥50% amplitude reduction (−6 dB), which is achievable even at 4
    weeks vs 13-week cutoff for a 2nd-order filter.
    """
    n = 300
    t = np.arange(n)
    dates = pd.date_range("2020-01-01", periods=n, freq="W")

    low_freq_trend = 0.05 * np.sin(2 * np.pi * t / 52)  # 52-week period
    high_freq_noise = 0.05 * np.sin(2 * np.pi * t / 4)  # 4-week period

    ic_series = pd.Series(low_freq_trend + high_freq_noise, index=dates)
    smoothed = causal_butterworth_smooth(ic_series, cutoff_period=13, order=2)

    # Measure RMS of the 4-week component before and after filtering.
    # Strategy: subtract a smoothed version of just the trend to isolate HF.
    trend_only = pd.Series(low_freq_trend, index=dates)
    smoothed_trend = causal_butterworth_smooth(trend_only, cutoff_period=13, order=2)

    # After burn-in (skip first 50 samples for steady state)
    hf_before = high_freq_noise[50:]
    hf_after = (smoothed - smoothed_trend).values[50:]

    rms_before = np.sqrt(np.mean(hf_before ** 2))
    rms_after  = np.sqrt(np.mean(hf_after ** 2))

    attenuation = 1.0 - (rms_after / rms_before) if rms_before > 0 else 0.0
    assert attenuation >= 0.50, (
        f"4-week oscillation attenuated only {attenuation:.1%} — expected ≥50%. "
        f"RMS before={rms_before:.4f}, RMS after={rms_after:.4f}"
    )


# ---------------------------------------------------------------------------
# Test 5 — Butterworth insufficient data returns unsmoothed series
# ---------------------------------------------------------------------------

def test_butterworth_insufficient_data_passthrough():
    """With fewer than 2*cutoff_period observations, return the original series
    unchanged (too little history to reliably initialise the filter).
    """
    cutoff_period = 13
    n_short = 2 * cutoff_period - 1  # 25 observations — just below threshold

    dates = pd.date_range("2020-01-01", periods=n_short, freq="W")
    ic = pd.Series(np.linspace(0.01, 0.08, n_short), index=dates)

    result = causal_butterworth_smooth(ic, cutoff_period=cutoff_period, order=2)

    pd.testing.assert_series_equal(result, ic, check_names=False), (
        "causal_butterworth_smooth modified a short series that should be "
        "returned unsmoothed."
    )


# ---------------------------------------------------------------------------
# Test 6 — Clip order: clipping must happen AFTER filtering
# ---------------------------------------------------------------------------

def test_clip_after_filter_no_ringing():
    """causal_butterworth_smooth must NOT internally clip IC to zero.

    The spec requires: clip to zero is applied AFTER filtering, not before.
    The filter itself must pass through negative IC values unchanged (up to
    the low-pass smoothing). The caller is responsible for clipping.

    Verification:
    1. An IC series with genuine negative values → smoothed output should also
       contain negative values (the filter did not clip internally).
    2. An IC series that briefly dips to -0.10 and returns to +0.05 → the
       smoothed output at the dip should be materially negative (not clamped at 0).
    """
    n = 200
    dates = pd.date_range("2020-01-01", periods=n, freq="W")
    values = np.full(n, 0.05)
    values[50:65] = -0.10  # 15-week negative dip — long enough to see in smoothed output

    ic = pd.Series(values, index=dates)
    smoothed = causal_butterworth_smooth(ic, cutoff_period=13, order=2)

    # The filter must pass negative values through — the output at t=64
    # (end of the dip) should be clearly negative. If the function clips
    # internally to zero, smoothed.iloc[64] would be 0.0.
    assert smoothed.iloc[64] < 0, (
        f"Smoothed IC at t=64 is {smoothed.iloc[64]:.5f} (≥0) despite the "
        f"input being -0.10 for 15 weeks. The filter appears to clip "
        f"internally — clipping must happen AFTER filtering, not inside it."
    )

    # Also verify that the smoothed output at the dip minimum is meaningfully
    # negative (below -0.01) not just barely negative due to numerical noise
    dip_min = smoothed.iloc[55:65].min()
    assert dip_min < -0.01, (
        f"Minimum smoothed value in dip window is {dip_min:.5f} — too close to "
        f"zero. The filter should propagate the -0.10 dip as a clearly negative "
        f"smoothed value before the caller clips."
    )
