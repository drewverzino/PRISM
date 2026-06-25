# tests/test_factor_model.py
import numpy as np
import pandas as pd
import pytest

from src.validation import factor_model as fmod


def _dates(n: int) -> pd.DatetimeIndex:
    return pd.date_range("2022-01-01", periods=n, freq="D")


def test_market_factor_is_cross_sectional_mean():
    idx = _dates(5)
    panel = pd.DataFrame({"A": [0.01, 0.02, np.nan, 0.0, 0.03],
                          "B": [0.03, 0.0, 0.01, np.nan, 0.01]}, index=idx)
    mf = fmod.market_factor(panel, min_assets=1)
    assert mf.name == "MKT"
    assert mf.iloc[0] == pytest.approx(0.02)   # mean(0.01, 0.03)
    assert mf.iloc[2] == pytest.approx(0.01)   # only B available


def test_build_factor_model_recovers_market_factor():
    rng = np.random.default_rng(0)
    n = 600
    idx = _dates(n)
    market = rng.standard_normal(n) * 0.03
    betas = np.array([1.0, 1.2, 0.8, 1.1, 0.9, 1.0])
    idio = rng.standard_normal((n, 6)) * 0.01
    panel = pd.DataFrame(market[:, None] * betas[None, :] + idio, index=idx, columns=list("ABCDEF"))
    fm = fmod.build_factor_model(panel, n_factors=3)
    assert fm.explained_variance_ratio[0] > 0.6                 # PC1 dominates
    assert (fm.loadings["PC1"] > 0).all()                       # market factor: all same sign
    assert abs(np.corrcoef(fm.factor_returns["PC1"].values, market)[0, 1]) > 0.9


def test_factor_attribution_recovers_beta():
    rng = np.random.default_rng(1)
    n = 800
    idx = _dates(n)
    mkt = pd.Series(rng.standard_normal(n) * 0.03, index=idx, name="MKT")
    strat = 0.7 * mkt + pd.Series(rng.standard_normal(n) * 0.01, index=idx)
    att = fmod.factor_attribution(strat, mkt)
    assert att["betas"]["MKT"] == pytest.approx(0.7, abs=0.05)
    assert att["factor_r2"] > 0.7
    assert "idio_sharpe" in att and "total_sharpe" in att


def test_attribution_by_regime_recovers_conditional_beta():
    rng = np.random.default_rng(2)
    n = 900
    idx = _dates(n)
    mkt = pd.Series(rng.standard_normal(n) * 0.03, index=idx, name="MKT")
    states = pd.Series(np.arange(n) % 3, index=idx, dtype="Int64")  # 0,1,2 cycling
    beta_map = {0: 1.5, 1: 0.0, 2: -1.0}
    strat = pd.Series([beta_map[int(s)] * m for s, m in zip(states.values, mkt.values)], index=idx) \
        + pd.Series(rng.standard_normal(n) * 0.005, index=idx)
    out = fmod.attribution_by_regime(strat, mkt, states)
    assert set(out) == {"trending", "choppy", "stress"}
    assert out["trending"]["betas"]["MKT"] == pytest.approx(1.5, abs=0.12)
    assert out["stress"]["betas"]["MKT"] == pytest.approx(-1.0, abs=0.12)


def test_residualize_panel_removes_factor():
    rng = np.random.default_rng(3)
    n = 500
    idx = _dates(n)
    mkt = pd.DataFrame({"MKT": rng.standard_normal(n) * 0.03}, index=idx)
    panel = pd.DataFrame({a: 1.0 * mkt["MKT"].values + rng.standard_normal(n) * 0.01
                          for a in list("ABC")}, index=idx)
    resid = fmod.residualize_panel(panel, mkt)
    for a in panel.columns:
        common = resid[a].dropna().index
        r = np.corrcoef(resid[a].dropna().values, mkt["MKT"].reindex(common).values)[0, 1]
        assert abs(r) < 0.1
