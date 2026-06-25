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
