"""Tests for src/signals/ml/neutralize.py — cross-sectional factor neutralization.

The factor-neutral target is the primary lever of the 2026-06-28 experiment: make the
ML target/signal orthogonal to [BTC-beta, log-vol] so the model cannot learn the
diagnosed low-vol / high-beta tilt that shorted the high-vol winners net-of-cost.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.signals.ml import neutralize as nz
from src.signals.ml.target import demeaned_forward_return


@pytest.fixture
def panel_setup():
    """Small (dates × assets) world with a known beta panel and a target built to
    carry an exact beta/vol component plus idiosyncratic noise."""
    dates = pd.date_range("2022-01-01", periods=40, freq="D")
    assets = ["BTC", "ETH", "SOL", "AVAX", "LINK", "XRP"]
    rng = np.random.default_rng(7)
    beta = pd.DataFrame(rng.uniform(0.5, 1.8, size=(40, 6)), index=dates, columns=assets)
    logvol = pd.DataFrame(rng.uniform(-4.0, -2.0, size=(40, 6)), index=dates, columns=assets)
    return dates, assets, beta, logvol


def _per_date_corr(resid: pd.DataFrame, factor: pd.DataFrame) -> float:
    """Mean across dates of the cross-sectional Pearson corr(resid_row, factor_row)."""
    cs = []
    for d in resid.index:
        a, b = resid.loc[d], factor.loc[d]
        m = a.notna() & b.notna()
        if m.sum() > 3 and a[m].std() > 1e-9 and b[m].std() > 1e-9:
            cs.append(np.corrcoef(a[m], b[m])[0, 1])
    return float(np.nanmean(cs))


def test_residualize_against_one_factor_removes_that_factor(panel_setup):
    """A panel that is 3*beta + noise, residualized against beta, becomes XS-orthogonal to beta."""
    dates, assets, beta, _ = panel_setup
    rng = np.random.default_rng(1)
    noise = pd.DataFrame(rng.normal(0, 0.1, size=beta.shape), index=dates, columns=assets)
    panel = 3.0 * beta + noise

    resid = nz.cross_sectional_residualize(panel, {"beta": beta})

    assert abs(_per_date_corr(resid, beta)) < 0.05


def test_residualize_no_factors_equals_cross_sectional_demean(panel_setup):
    """Intercept-only residualization == subtract the per-date cross-sectional mean."""
    dates, assets, beta, _ = panel_setup
    resid = nz.cross_sectional_residualize(beta, {})
    expected = beta.sub(beta.mean(axis=1), axis=0)
    pd.testing.assert_frame_equal(resid, expected, atol=1e-9)


def test_residualize_against_two_factors_removes_both(panel_setup):
    """Orthogonal to BOTH beta and log-vol simultaneously."""
    dates, assets, beta, logvol = panel_setup
    rng = np.random.default_rng(2)
    noise = pd.DataFrame(rng.normal(0, 0.05, size=beta.shape), index=dates, columns=assets)
    panel = 2.0 * beta - 1.5 * logvol + noise

    resid = nz.cross_sectional_residualize(panel, {"beta": beta, "logvol": logvol})

    assert abs(_per_date_corr(resid, beta)) < 0.05
    assert abs(_per_date_corr(resid, logvol)) < 0.05


def test_residualize_is_per_date_only(panel_setup):
    """Row t of the output depends ONLY on row t of inputs — perturbing other dates
    must not change row t (the causality guarantee for a cross-sectional op)."""
    dates, assets, beta, _ = panel_setup
    rng = np.random.default_rng(3)
    panel = pd.DataFrame(rng.normal(0, 1, size=beta.shape), index=dates, columns=assets)
    base = nz.cross_sectional_residualize(panel, {"beta": beta})

    perturbed = panel.copy()
    perturbed.iloc[0] += 100.0  # blow up date 0
    perturbed.iloc[-1] -= 50.0  # and the last date
    out = nz.cross_sectional_residualize(perturbed, {"beta": beta})

    pd.testing.assert_series_equal(base.iloc[20], out.iloc[20])


def test_factor_neutral_forward_return_empty_factors_matches_demeaned():
    """With no factors, factor_neutral_forward_return reduces EXACTLY to the existing
    demeaned_forward_return — anchors the generalization to current behavior."""
    dates = pd.date_range("2022-01-01", periods=30, freq="D")
    assets = ["BTC", "ETH", "SOL", "AVAX"]
    rng = np.random.default_rng(5)
    rets = pd.DataFrame(rng.normal(0, 0.03, size=(30, 4)), index=dates, columns=assets)

    out = nz.factor_neutral_forward_return(rets, {}, h=7)
    expected = demeaned_forward_return(rets, 7)

    pd.testing.assert_frame_equal(out, expected, atol=1e-9)


def test_factor_neutral_forward_return_orthogonal_to_factors(panel_setup):
    """The neutralized forward-return target is XS-orthogonal to the supplied factors."""
    dates, assets, beta, logvol = panel_setup
    rng = np.random.default_rng(6)
    rets = pd.DataFrame(rng.normal(0, 0.03, size=beta.shape), index=dates, columns=assets)

    target = nz.factor_neutral_forward_return(rets, {"beta": beta, "logvol": logvol}, h=5)

    # only score dates where the forward target is defined (last h rows are NaN)
    valid = target.dropna(how="all")
    assert abs(_per_date_corr(valid, beta.loc[valid.index])) < 0.1
    assert abs(_per_date_corr(valid, logvol.loc[valid.index])) < 0.1


def test_rolling_beta_panel_is_causal():
    """β_{i,t} must not change when FUTURE rows are appended (truncate-compare)."""
    dates = pd.date_range("2022-01-01", periods=200, freq="D")
    assets = ["BTC", "ETH", "SOL"]
    rng = np.random.default_rng(9)
    rets = pd.DataFrame(rng.normal(0, 0.03, size=(200, 3)), index=dates, columns=assets)

    full = nz.rolling_beta_panel(rets, market="BTC", window=90, min_obs=60)
    truncated = nz.rolling_beta_panel(rets.iloc[:150], market="BTC", window=90, min_obs=60)

    # values on the shared dates must be identical (no future leak into β_t)
    shared = truncated.dropna(how="all").index
    pd.testing.assert_frame_equal(full.loc[shared], truncated.loc[shared], atol=1e-9)


def test_rolling_beta_panel_btc_against_itself_is_one():
    """β of the market against itself is identically 1 (sanity / numeraire check)."""
    dates = pd.date_range("2022-01-01", periods=200, freq="D")
    assets = ["BTC", "ETH"]
    rng = np.random.default_rng(11)
    rets = pd.DataFrame(rng.normal(0, 0.03, size=(200, 2)), index=dates, columns=assets)

    beta = nz.rolling_beta_panel(rets, market="BTC", window=90, min_obs=60)
    btc_beta = beta["BTC"].dropna()
    assert np.allclose(btc_beta.values, 1.0, atol=1e-9)
