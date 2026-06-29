from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.portfolio.costs import DEFAULT_COST_BPS
from src.signals.ml.daily_harness.cv import purged_walk_forward_folds
from src.signals.ml.daily_harness.dataset import build_pooled_dataset
from src.signals.ml.daily_harness.evaluate import oos_predictions, rank_ic
from src.signals.ml.daily_harness.metrics import (
    book_pnl,
    bootstrap_sharpe_ci,
    long_short_weights,
    sharpe,
)
from src.signals.ml.target import demeaned_forward_return, vol_scaled_demeaned_forward_return


def _panel(vals, dates, assets):
    return pd.DataFrame(vals, index=dates, columns=assets)


def test_build_pooled_dataset_aligns_and_demeans():
    dates = pd.date_range("2022-01-01", periods=5, freq="D").strftime("%Y-%m-%d").tolist()
    assets = ["BTC", "ETH", "SOL"]
    rng = np.random.default_rng(0)
    rets = _panel(rng.normal(0, 0.02, (5, 3)), dates, assets)
    f1 = _panel(rng.normal(0, 1, (5, 3)), dates, assets)
    lib = {"f1": f1}
    X, y = build_pooled_dataset(lib, rets, h=1)
    # last date has NaN forward target -> dropped; 4 dates * 3 assets = 12 rows
    assert len(X) == 12 and len(y) == 12
    assert list(X.columns) == ["f1"]
    assert X.index.names == ["date", "asset"]
    # target is cross-sectionally demeaned: per-date sum ~ 0
    per_date = y.groupby(level="date").sum()
    assert np.allclose(per_date.to_numpy(), 0.0, atol=1e-9)


def test_purged_walk_forward_folds_no_overlap_and_embargo():
    dates = pd.date_range("2022-01-01", periods=100, freq="D").strftime("%Y-%m-%d").tolist()
    folds = purged_walk_forward_folds(dates, n_folds=4, embargo_days=2)
    assert len(folds) == 4
    for train, test in folds:
        assert set(train).isdisjoint(set(test))
        # train ends at least embargo_days before test starts
        gap = (pd.Timestamp(test[0]) - pd.Timestamp(train[-1])).days
        assert gap >= 3  # 1 (adjacent) + 2 embargo
    # expanding: later folds have >= earlier train length
    assert len(folds[-1][0]) >= len(folds[0][0])


def test_oos_predictions_recover_planted_signal():
    dates = pd.date_range("2022-01-01", periods=200, freq="D").strftime("%Y-%m-%d").tolist()
    assets = ["BTC", "ETH", "SOL", "AVAX", "LINK", "XRP"]
    rng = np.random.default_rng(0)
    feat = pd.DataFrame(rng.normal(0, 1, (200, 6)), index=dates, columns=assets)
    # next-day return = 0.01 * feature@t + noise  -> feature is genuinely predictive
    ret = 0.01 * feat.shift(1).fillna(0.0) + pd.DataFrame(rng.normal(0, 0.005, (200, 6)), index=dates, columns=assets)
    X = pd.DataFrame({"f": feat.stack()})
    X.index = X.index.set_names(["date", "asset"])
    y = demeaned_forward_return(ret, 1).stack().rename("y")
    y.index = y.index.set_names(["date", "asset"])
    j = X.join(y, how="inner"); j = j[j["y"].notna()]
    pred = oos_predictions(j.drop(columns=["y"]), j["y"], model="linear", n_folds=4)
    ic = rank_ic(pred, ret, h=1)
    assert ic.mean() > 0.05   # planted signal recovered out-of-sample


def test_long_short_weights_dollar_neutral():
    dates = ["2022-01-01", "2022-01-02"]
    assets = ["BTC", "ETH", "SOL", "AVAX"]
    pred = pd.DataFrame([[2.0, 1.0, -1.0, -2.0], [1.0, -1.0, 2.0, -2.0]], index=dates, columns=assets)
    w = long_short_weights(pred)
    assert np.allclose(w.sum(axis=1).to_numpy(), 0.0, atol=1e-9)        # market neutral
    assert np.allclose(w.abs().sum(axis=1).to_numpy(), 1.0, atol=1e-9)  # gross 1


def test_book_pnl_uses_simple_returns():
    """Pin that book_pnl aggregates on simple returns, NOT log returns.

    Deterministic 2-asset, 2-date case with known log returns ℓ_BTC and ℓ_ETH.
    Weights at date 0 earn the return at date 1 (shift(-1)).  Both dates are
    retained in ``gross`` because pandas ``.sum(axis=1, skipna=True)`` returns 0.0
    (not NaN) for the last row whose forward return is all-NaN — this matches the
    existing test_book_pnl_cost_scale_matches_default_cost_bps behaviour.

    The gross value at date 0 must equal Σ wᵢ·(expm1(ℓᵢ)) within 1e-12,
    confirming simple-basis aggregation rather than log-sum.
    """
    dates = ["2022-01-01", "2022-01-02"]
    assets = ["BTC", "ETH"]

    # Constant dollar-neutral weights: +0.6 BTC, -0.6 ETH (already normalised).
    weights = pd.DataFrame(
        [[0.6, -0.6], [0.6, -0.6]],
        index=dates,
        columns=assets,
    )
    # Known log returns at date 1 (the forward return earned by date-0 weights).
    # Date-0 values in returns_panel are ignored because shift(-1) moves them
    # out of scope; only date-1 values contribute to the date-0 gross.
    log_btc = 0.05   # ln(P1/P0) for BTC
    log_eth = -0.03  # ln(P1/P0) for ETH
    returns_panel = pd.DataFrame(
        [[0.0, 0.0], [log_btc, log_eth]],
        index=dates,
        columns=assets,
    )

    gross, _turn, _net = book_pnl(weights, returns_panel)

    # Date 0 earns the forward simple return; date 1 has no t+1 so sum=0 (not NaN).
    # Both dates are retained — we assert on date 0 specifically.
    assert "2022-01-01" in gross.index, "date 0 must be in gross"
    actual_gross_date0 = float(gross["2022-01-01"])
    expected_gross = 0.6 * np.expm1(log_btc) + (-0.6) * np.expm1(log_eth)
    log_sum_approx = 0.6 * log_btc + (-0.6) * log_eth  # what log-aggregation would give

    assert abs(actual_gross_date0 - expected_gross) < 1e-12, (
        f"gross[date0]={actual_gross_date0:.15f} != expected_simple={expected_gross:.15f}  "
        f"(log-sum would have been {log_sum_approx:.15f}). "
        "Confirms simple-return aggregation via expm1, not log-sum."
    )
    # Ensure it is meaningfully different from the log-sum (the bug we are guarding).
    assert abs(actual_gross_date0 - log_sum_approx) > 1e-6, (
        "simple-return gross should differ from log-sum by more than 1e-6 for these inputs"
    )


def test_book_pnl_net_below_gross_with_turnover():
    dates = pd.date_range("2022-01-01", periods=10, freq="D").strftime("%Y-%m-%d").tolist()
    assets = ["BTC", "ETH"]
    rng = np.random.default_rng(0)
    pred = pd.DataFrame(rng.normal(0, 1, (10, 2)), index=dates, columns=assets)
    ret = pd.DataFrame(rng.normal(0, 0.02, (10, 2)), index=dates, columns=assets)
    w = long_short_weights(pred)
    gross, turn, net = book_pnl(w, ret)
    assert (turn >= 0).all()
    assert net.sum() <= gross.sum() + 1e-12     # costs only subtract
    assert np.isfinite(sharpe(net))
    lo, hi = bootstrap_sharpe_ci(net, n=200)
    assert lo <= hi


def test_book_pnl_cost_scale_matches_default_cost_bps():
    """Pin the cost basis to PRISM's canonical DEFAULT_COST_BPS single source of truth.

    Builds a deterministic 2-date BTC+ETH case with known weight changes and
    asserts gross.sum() - net.sum() equals Σ_date Σ_asset |Δw| × DEFAULT_COST_BPS[asset]
    within floating-point tolerance. Catches any future scale drift (e.g. accidental
    division by 1e4 on an already-decimal value, or reversion to the old COST_BPS path).

    Implementation note: pandas (weights * fwd).sum(axis=1) uses skipna=True by
    default, so a zero-return row is NOT dropped by gross.dropna(). Both dates are
    therefore "valid" and we sum cost across BOTH rows.

    Date 0 (entry from cash):  |0.6|×BTC_cost + |0.6|×ETH_cost
    Date 1 (flip):              |1.0|×BTC_cost + |1.0|×ETH_cost
    Total = (0.6 + 1.0) × (BTC_cost + ETH_cost)
    """
    dates = ["2022-01-01", "2022-01-02"]
    assets = ["BTC", "ETH"]

    # Date 0 (entry): BTC=+0.6, ETH=-0.6 → dw = |w| (entry from cash zeros)
    # Date 1 (flip):  BTC=-0.4, ETH=+0.4 → |ΔwBTC|=1.0, |ΔwETH|=1.0
    weights = pd.DataFrame(
        [[0.6, -0.6], [-0.4, 0.4]],
        index=dates,
        columns=assets,
    )
    # Zero returns: gross = 0.0 on both dates (skipna=True → no NaN in gross),
    # so both dates are in 'valid'. Cost is the only source of gross - net.
    ret = pd.DataFrame(
        [[0.0, 0.0], [0.0, 0.0]],
        index=dates,
        columns=assets,
    )

    gross, _turn, net = book_pnl(weights, ret)

    btc_cost = DEFAULT_COST_BPS["BTC"]
    eth_cost = DEFAULT_COST_BPS["ETH"]

    # Sum across both retained dates:
    # Date 0: 0.6×btc + 0.6×eth
    # Date 1: 1.0×btc + 1.0×eth
    expected_cost = (0.6 * btc_cost + 0.6 * eth_cost) + (1.0 * btc_cost + 1.0 * eth_cost)

    actual_cost = float(gross.sum() - net.sum())
    assert abs(actual_cost - expected_cost) < 1e-12, (
        f"Cost scale mismatch: got {actual_cost:.8f}, expected {expected_cost:.8f}. "
        f"DEFAULT_COST_BPS BTC={btc_cost}, ETH={eth_cost}. "
        "Check that DEFAULT_COST_BPS (already decimal) is NOT divided by 1e4 again."
    )


# ---------------------------------------------------------------------------
# Task 13: end-to-end runner smoke test
# ---------------------------------------------------------------------------

def test_run_daily_harness_smoke():
    from src.signals.ml.daily_harness.runner import run_daily_harness
    from tests.test_signals.test_registry_daily import _fs_with_prices
    fs = _fs_with_prices()
    res = run_daily_harness(fs, model="linear", n_folds=3)
    for k in ("ic_mean", "net_sharpe", "gross_sharpe", "mean_turnover", "n_obs", "n_features"):
        assert k in res
    assert res["n_features"] > 0 and res["n_obs"] > 0


def test_vol_scaled_demeaned_forward_return():
    import numpy as np
    dates = pd.date_range("2022-01-01", periods=4, freq="D").strftime("%Y-%m-%d").tolist()
    assets = ["A", "B", "C"]
    rets = pd.DataFrame(
        [[0.02, 0.04, -0.06], [0.01, -0.02, 0.03], [0.00, 0.05, -0.05], [0.0, 0.0, 0.0]],
        index=dates, columns=assets,
    )
    vol = pd.DataFrame(0.02, index=dates, columns=assets)  # constant vol
    out = vol_scaled_demeaned_forward_return(rets, vol, h=1)
    # last date has NaN forward target
    assert out.iloc[:-1].notna().all().all()
    # cross-sectional demean => each row sums to ~0
    assert np.allclose(out.iloc[:-1].sum(axis=1).to_numpy(), 0.0, atol=1e-9)
    # scaling: row0 fwd = rets.row1 = [0.01,-0.02,0.03]; /0.02 = [0.5,-1.0,1.5]; demean(=0.333)
    assert out.iloc[0]["A"] == pytest.approx(0.5 - (0.5 - 1.0 + 1.5) / 3, abs=1e-9)


def test_build_pooled_dataset_vol_scaled_target():
    import numpy as np
    dates = pd.date_range("2022-01-01", periods=6, freq="D").strftime("%Y-%m-%d").tolist()
    assets = ["A", "B", "C"]
    rng = np.random.default_rng(0)
    rets = pd.DataFrame(rng.normal(0, 0.02, (6, 3)), index=dates, columns=assets)
    vol = pd.DataFrame(0.02, index=dates, columns=assets)
    lib = {"f1": pd.DataFrame(rng.normal(0, 1, (6, 3)), index=dates, columns=assets)}
    X, y = build_pooled_dataset(lib, rets, h=1, target="vol_scaled", vol_panel=vol)
    assert len(X) == len(y) > 0
    # demeaned per date => grouped sum ~0
    assert np.allclose(y.groupby(level="date").sum().to_numpy(), 0.0, atol=1e-9)


def test_build_pooled_dataset_vol_scaled_requires_vol_panel():
    dates = ["2022-01-01", "2022-01-02"]
    rets = pd.DataFrame([[0.01, -0.01], [0.0, 0.0]], index=dates, columns=["A", "B"])
    lib = {"f1": pd.DataFrame([[1.0, -1.0], [0.5, -0.5]], index=dates, columns=["A", "B"])}
    with pytest.raises(ValueError):
        build_pooled_dataset(lib, rets, h=1, target="vol_scaled", vol_panel=None)
