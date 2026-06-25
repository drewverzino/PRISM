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
