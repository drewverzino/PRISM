"""Unit tests for src/signals/ic_estimator.py — pooled panel IC estimator.

Tests per PRISM_v4_implementation_spec.md Step 1:
  1. SE of pooled IC estimate is lower than cross-sectional IC for same data
  2. Correct lag (no future data in the estimation window)
  3. NaN handling in z_panel
  4. Fallback when fewer than 30 observations
"""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from src.signals.ic_estimator import compute_pooled_ic


def _make_panel(n_dates: int, n_assets: int, seed: int = 42) -> tuple:
    """Generate random z-score panel and correlated forward returns."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n_dates, freq="D")
    assets = [f"A{i}" for i in range(n_assets)]

    # Signal panel — random z-scores
    z_values = rng.standard_normal((n_dates, n_assets))
    z_panel = pd.DataFrame(z_values, index=dates, columns=assets)

    # Returns with moderate positive IC to the signal
    noise = rng.standard_normal((n_dates, n_assets))
    ic_true = 0.08
    r_values = ic_true * z_values + np.sqrt(1 - ic_true**2) * noise
    returns = pd.DataFrame(r_values, index=dates, columns=assets)

    return z_panel, returns, dates


# ---------------------------------------------------------------------------
# Test 1 — Pooled IC has lower SE than cross-sectional IC
# ---------------------------------------------------------------------------

def test_pooled_ic_lower_se_than_cross_sectional():
    """The pooled panel estimator achieves materially lower SE than
    cross-sectional IC when evaluated over the same data.

    Theory: cross-sectional IC uses N observations per estimate (SE ≈ 1/√N).
    Pooled IC uses N×W observations (SE ≈ 1/√(N×W)). For W=63, N=10,
    the ratio of SEs should be approximately √W ≈ 8.
    """
    n_dates = 400
    n_assets = 10
    n_trials = 50
    h = 5
    W = 63

    rng = np.random.default_rng(99)
    dates = pd.date_range("2019-01-01", periods=n_dates, freq="D")
    assets = [f"A{i}" for i in range(n_assets)]

    pooled_ics = []
    xs_ics = []

    for trial in range(n_trials):
        z_vals = rng.standard_normal((n_dates, n_assets))
        r_vals = 0.06 * z_vals + rng.standard_normal((n_dates, n_assets))
        z_panel = pd.DataFrame(z_vals, index=dates, columns=assets)
        returns = pd.DataFrame(r_vals, index=dates, columns=assets)

        t = dates[300]
        pooled_ic = compute_pooled_ic(z_panel, returns, t, h=h, W=W)
        pooled_ics.append(pooled_ic)

        # Cross-sectional IC at a single date: rank z at t-h vs next-period return
        t_signal = dates[300 - h - 1]
        t_return = dates[300 - 1]
        if t_signal in z_panel.index and t_return in returns.index:
            xs_ic, _ = spearmanr(z_panel.loc[t_signal], returns.loc[t_return])
            xs_ics.append(xs_ic if not np.isnan(xs_ic) else 0.0)

    pooled_se = np.std(pooled_ics)
    xs_se = np.std(xs_ics) if xs_ics else float("inf")

    assert pooled_se < xs_se, (
        f"Pooled IC SE ({pooled_se:.4f}) is not lower than cross-sectional IC "
        f"SE ({xs_se:.4f}). Pooled estimator is not reducing noise as expected."
    )


# ---------------------------------------------------------------------------
# Test 2 — No future data in the estimation window
# ---------------------------------------------------------------------------

def test_pooled_ic_no_lookahead():
    """Modifying z_panel or returns data at t or later must not change the IC
    estimate at t — all estimation windows are strictly prior to t.
    """
    n_dates = 300
    n_assets = 8
    h = 5
    W = 63
    z_panel, returns, dates = _make_panel(n_dates, n_assets)
    t = dates[250]

    ic_original = compute_pooled_ic(z_panel, returns, t, h=h, W=W)

    # Modify data AT t
    z_modified = z_panel.copy()
    z_modified.loc[t] = 99.9
    ic_at_t = compute_pooled_ic(z_modified, returns, t, h=h, W=W)
    assert ic_original == pytest.approx(ic_at_t, abs=1e-10), (
        "Changing z_panel at date t altered the IC estimate — data at t is "
        "inside the signal window (lookahead)."
    )

    # Modify data AFTER t
    z_after = z_panel.copy()
    z_after.loc[dates[260]] = 99.9
    ic_after_t = compute_pooled_ic(z_after, returns, t, h=h, W=W)
    assert ic_original == pytest.approx(ic_after_t, abs=1e-10), (
        "Changing z_panel after t altered the IC estimate — future data is "
        "inside the signal window (lookahead)."
    )

    # Modify returns data AT t
    r_modified = returns.copy()
    r_modified.loc[t] = 99.9
    ic_r_at_t = compute_pooled_ic(z_panel, r_modified, t, h=h, W=W)
    assert ic_original == pytest.approx(ic_r_at_t, abs=1e-10), (
        "Changing returns at date t altered the IC estimate — return data at t "
        "is inside the return window (lookahead)."
    )


# ---------------------------------------------------------------------------
# Test 3 — NaN handling in z_panel
# ---------------------------------------------------------------------------

def test_pooled_ic_nan_handling():
    """NaN values in z_panel (e.g., MVRV for SOL) must be dropped cleanly.

    The IC estimate computed on a panel with NaN values should:
    - Not raise an error
    - Produce a finite result (not NaN)
    - Use only the valid (non-NaN) pairs
    """
    n_dates = 300
    n_assets = 10
    h = 5
    W = 63
    z_panel, returns, dates = _make_panel(n_dates, n_assets, seed=7)

    # Introduce NaN for the last 3 assets on all dates (simulating MVRV absence)
    z_panel_with_nan = z_panel.copy()
    z_panel_with_nan.iloc[:, 7:] = np.nan

    t = dates[250]
    ic_full = compute_pooled_ic(z_panel, returns, t, h=h, W=W)
    ic_nan  = compute_pooled_ic(z_panel_with_nan, returns, t, h=h, W=W)

    assert np.isfinite(ic_nan), (
        f"compute_pooled_ic returned non-finite value ({ic_nan}) "
        f"when z_panel contains NaN values."
    )

    # IC with fewer assets should still be computable — just noisier
    # Both should be in a plausible IC range
    assert -1.0 <= ic_nan <= 1.0, f"IC out of [-1, 1] range: {ic_nan}"
    assert -1.0 <= ic_full <= 1.0, f"IC out of [-1, 1] range: {ic_full}"

    # Partially-NaN panel (NaN scattered across random cells)
    z_scatter_nan = z_panel.copy()
    rng = np.random.default_rng(42)
    mask = rng.random(z_panel.shape) < 0.20  # 20% NaN rate
    z_scatter_nan[mask] = np.nan

    ic_scatter = compute_pooled_ic(z_scatter_nan, returns, t, h=h, W=W)
    assert np.isfinite(ic_scatter), (
        f"compute_pooled_ic returned non-finite value ({ic_scatter}) "
        f"with scattered NaN values."
    )


# ---------------------------------------------------------------------------
# Test 4 — Fallback to 0.0 when fewer than 30 observations
# ---------------------------------------------------------------------------

def test_pooled_ic_fallback_insufficient_data():
    """When the estimation window contains fewer than 30 valid pairs, the
    estimator must return 0.0 (neutral IC) rather than a noisy estimate.
    """
    n_dates = 50
    n_assets = 10
    h = 5
    # Use a very small W such that N×W might still be ≥30, but make t early
    W = 10
    z_panel, returns, dates = _make_panel(n_dates, n_assets)

    # t is set so that the window only has a handful of dates before the data starts
    t = dates[5]  # only 5 days of data available, far less than 30 pairs
    ic = compute_pooled_ic(z_panel, returns, t, h=h, W=W)

    assert ic == pytest.approx(0.0, abs=1e-10), (
        f"Expected 0.0 fallback for insufficient data, got {ic}."
    )

    # Verify a fully-NaN panel also returns 0.0
    z_all_nan = pd.DataFrame(
        np.nan,
        index=pd.date_range("2020-01-01", periods=n_dates, freq="D"),
        columns=[f"A{i}" for i in range(n_assets)],
    )
    t2 = pd.date_range("2020-01-01", periods=n_dates, freq="D")[200 % n_dates]
    t2 = dates[40]
    ic_all_nan = compute_pooled_ic(z_all_nan, returns, t2, h=h, W=W)
    assert ic_all_nan == pytest.approx(0.0, abs=1e-10), (
        f"Expected 0.0 when z_panel is all NaN, got {ic_all_nan}."
    )
