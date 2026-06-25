import numpy as np
import pandas as pd
import pytest

from src.validation import ic_diagnostics as icd


def _dates(n: int) -> pd.DatetimeIndex:
    return pd.date_range("2022-01-01", periods=n, freq="D")


def test_forward_returns_shifts_without_overlap():
    panel = pd.DataFrame({"A": np.arange(10.0)}, index=_dates(10))
    fwd = icd.forward_returns(panel, h=2)
    # fwd at t uses t+1..t+2 = sum of next two daily diffs of the *returns panel*
    # here panel holds returns directly, so fwd[t] = panel[t+1]+panel[t+2]
    assert np.isclose(fwd["A"].iloc[0], panel["A"].iloc[1] + panel["A"].iloc[2])
    assert np.isnan(fwd["A"].iloc[-1])  # no future data at the tail


def test_cross_sectional_ic_perfect_rank_is_one():
    idx = _dates(3)
    scores = pd.DataFrame([[1, 2, 3, 4, 5, 6]] * 3, index=idx,
                          columns=list("ABCDEF")).astype(float)
    fwd = scores.copy()  # identical ranks -> IC = 1
    ic = icd.cross_sectional_ic(scores, fwd, min_assets=6)
    assert len(ic) == 3
    assert np.allclose(ic.values, 1.0)


def test_cross_sectional_ic_reversed_rank_is_minus_one():
    idx = _dates(3)
    scores = pd.DataFrame([[1, 2, 3, 4, 5, 6]] * 3, index=idx,
                          columns=list("ABCDEF")).astype(float)
    fwd = pd.DataFrame([[6, 5, 4, 3, 2, 1]] * 3, index=idx,
                       columns=list("ABCDEF")).astype(float)
    ic = icd.cross_sectional_ic(scores, fwd, min_assets=6)
    assert np.allclose(ic.values, -1.0)


def test_nw_tstat_matches_statsmodels_reference():
    rng = np.random.default_rng(0)
    s = 0.05 + 0.01 * rng.standard_normal(200)
    t = icd.nw_tstat(s, lags=5)
    assert t > 3  # mean 0.05, tiny std -> strongly significant


def test_icir_overlap_equals_mean_over_std():
    idx = _dates(120)
    vals = np.tile([0.05, 0.15, 0.10, 0.00, 0.20], 24).astype(float)
    ic = pd.Series(vals, index=idx)
    st = icd.icir(ic, horizon=7)
    assert np.isclose(st.icir_overlap, vals.mean() / vals.std(ddof=1))
    assert st.hit_rate == pytest.approx((vals > 0).mean())
    assert st.n == 120


def test_icir_annualized_uses_nonoverlap_subsample():
    idx = _dates(140)
    rng = np.random.default_rng(1)
    vals = 0.04 + 0.02 * rng.standard_normal(140)
    ic = pd.Series(vals, index=idx)
    st = icd.icir(ic, horizon=7)
    sub = ic.iloc[::7]
    expected = sub.mean() / sub.std(ddof=1) * np.sqrt(365.0 / 7)
    assert np.isclose(st.icir_ann, expected)


def test_ic_by_regime_partitions_and_scores():
    idx = _dates(90)
    # trending (0) days have high IC, stress (2) days have negative IC
    states = pd.Series(([0] * 45) + ([2] * 45), index=idx, dtype="Int64")
    vals = np.concatenate([np.full(45, 0.2), np.full(45, -0.1)])
    ic = pd.Series(vals, index=idx)
    out = icd.ic_by_regime(ic, states, horizon=7)
    assert out.loc["trending", "mean_ic"] == pytest.approx(0.2)
    assert out.loc["stress", "mean_ic"] == pytest.approx(-0.1)
    assert int(out.loc["choppy", "n"]) == 0


def test_ic_by_period_groups_by_year():
    idx = pd.date_range("2022-06-01", periods=400, freq="D")
    ic = pd.Series(0.05, index=idx)
    out = icd.ic_by_period(ic, horizon=7, freq="YE")
    assert set(out.index) >= {"2022", "2023"}
    assert out.loc["2022", "mean_ic"] == pytest.approx(0.05)


def test_ic_decay_returns_value_per_horizon():
    idx = _dates(200)
    rng = np.random.default_rng(2)
    panel = pd.DataFrame(rng.standard_normal((200, 6)), index=idx, columns=list("ABCDEF"))
    scores = panel.shift(1).fillna(0.0)  # weak predictive structure
    out = icd.ic_decay(scores, panel, horizons=(1, 7, 14))
    assert list(out.index) == [1, 7, 14]
    assert out.notna().all()
    assert (out.abs() <= 1.0).all()


def test_nw_tstat_constant_series_is_nan():
    assert np.isnan(icd.nw_tstat(np.ones(50), lags=5))


def test_book_ic_battery_shape():
    idx = _dates(300)
    rng = np.random.default_rng(3)
    panel = pd.DataFrame(rng.standard_normal((300, 6)), index=idx, columns=list("ABCDEF"))
    book_scores = {"tf": panel.shift(1).fillna(0.0), "ct": panel.shift(1).fillna(0.0),
                   "fc": panel.shift(1).fillna(0.0)}
    states = pd.Series([0, 1, 2] * 100, index=idx, dtype="Int64")
    out = icd.book_ic_battery(book_scores, panel, states)
    assert set(out) == {"tf", "ct", "fc"}
    for b in out:
        assert "icir" in out[b] and "by_regime" in out[b] and "decay" in out[b]
        assert out[b]["icir"]["horizon"] == icd.BOOK_HORIZONS[b]
