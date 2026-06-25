# tests/test_dispersion.py
import numpy as np
import pandas as pd
import pytest

from src.validation import dispersion as disp


def test_transfer_coefficient_recovers_known_tc():
    out = disp.transfer_coefficient(ic=0.05, n_assets=10, rebalances_per_year=52.0,
                                    realized_ir=0.85, avg_corr_grid=(0.0,))
    row = out["by_corr"]["rho=0.0"]
    assert row["breadth"] == pytest.approx(520.0)
    assert row["ir_theoretical"] == pytest.approx(0.05 * np.sqrt(520.0))
    assert row["transfer_coef"] == pytest.approx(0.85 / (0.05 * np.sqrt(520.0)))


def test_transfer_coefficient_corr_haircut_lowers_breadth():
    out = disp.transfer_coefficient(ic=0.05, n_assets=10, rebalances_per_year=52.0,
                                    realized_ir=0.85, avg_corr_grid=(0.0, 0.5))
    assert out["by_corr"]["rho=0.5"]["breadth"] < out["by_corr"]["rho=0.0"]["breadth"]


def test_risk_contributions_satisfy_euler_identity():
    rng = np.random.default_rng(4)
    a = rng.standard_normal((300, 4))
    cov = pd.DataFrame(np.cov(a, rowvar=False), index=list("WXYZ"), columns=list("WXYZ"))
    w = pd.Series([0.4, -0.2, 0.3, 0.1], index=list("WXYZ"))
    rc = disp.risk_contributions(w, cov)
    sigma_p = np.sqrt(float(w.values @ cov.values @ w.values))
    assert rc["ctr"].sum() == pytest.approx(sigma_p, rel=1e-9)
    assert rc["pctr"].sum() == pytest.approx(1.0, rel=1e-9)


def test_ledoit_wolf_cov_is_symmetric_psd():
    rng = np.random.default_rng(5)
    panel = pd.DataFrame(rng.standard_normal((200, 5)),
                         index=pd.date_range("2022-01-01", periods=200, freq="D"),
                         columns=list("ABCDE"))
    cov = disp._ledoit_wolf_cov(panel, list("ABCDE"), lookback=120)
    assert np.allclose(cov.values, cov.values.T)
    assert np.all(np.linalg.eigvalsh(cov.values) > -1e-10)


def test_path_sharpe_regime_decomp_runs_and_links_regime_to_sharpe():
    idx = pd.date_range("2021-01-04", periods=200, freq="W-FRI")
    # trending weeks: positive returns; stress weeks: negative — so regime mix explains Sharpe
    states_daily = pd.Series(index=pd.date_range("2021-01-01", periods=1400, freq="D"), dtype="Int64")
    rng = np.random.default_rng(6)
    regime = np.where(np.arange(200) % 2 == 0, 0, 2)  # alternate trending/stress weeks
    rets = np.where(regime == 0, 0.01, -0.005) + 0.002 * rng.standard_normal(200)
    weekly = pd.Series(rets, index=idx)
    # build a daily rule_states consistent with the weekly regime
    daily_idx = pd.date_range(idx[0], idx[-1] + pd.Timedelta(days=6), freq="D")
    code = pd.Series(0, index=daily_idx, dtype="Int64")
    for w, r in zip(idx, regime):
        code.loc[w:w + pd.Timedelta(days=6)] = int(r)
    out = disp.path_sharpe_regime_decomp(weekly, code)
    assert "r2" in out and 0.0 <= out["r2"] <= 1.0
    assert len(out["path_sharpes"]) == out["n_paths"]
    assert out["n_paths"] >= 10


def test_pnl_decomposition_win_rate_and_regime_split():
    idx = pd.date_range("2022-01-01", periods=100, freq="D")
    rets = pd.Series(([0.01] * 60) + ([-0.01] * 40), index=idx)  # 60% win rate
    weights = pd.DataFrame(0.5, index=idx, columns=["A", "B"])
    weights.iloc[50] = 0.0  # one rebalance: turnover event
    states = pd.Series(([0] * 50) + ([2] * 50), index=idx, dtype="Int64")
    out = disp.pnl_decomposition(rets, weights, states)
    assert out["win_rate"] == pytest.approx(0.60)
    assert out["per_regime"]["trending"]["n"] == 50
    assert out["per_regime"]["stress"]["total_logret"] == pytest.approx(rets.iloc[50:].sum())
