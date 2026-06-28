from __future__ import annotations

import numpy as np
import pandas as pd

from src.signals.ml.daily_harness.dataset import build_pooled_dataset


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


from src.signals.ml.daily_harness.cv import purged_walk_forward_folds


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


from src.signals.ml.daily_harness.evaluate import oos_predictions, rank_ic


def test_oos_predictions_recover_planted_signal():
    dates = pd.date_range("2022-01-01", periods=200, freq="D").strftime("%Y-%m-%d").tolist()
    assets = ["BTC", "ETH", "SOL", "AVAX", "LINK", "XRP"]
    rng = np.random.default_rng(0)
    feat = pd.DataFrame(rng.normal(0, 1, (200, 6)), index=dates, columns=assets)
    # next-day return = 0.01 * feature@t + noise  -> feature is genuinely predictive
    ret = 0.01 * feat.shift(1).fillna(0.0) + pd.DataFrame(rng.normal(0, 0.005, (200, 6)), index=dates, columns=assets)
    X = pd.DataFrame({"f": feat.stack()})
    X.index = X.index.set_names(["date", "asset"])
    from src.signals.ml.target import demeaned_forward_return
    y = demeaned_forward_return(ret, 1).stack().rename("y")
    y.index = y.index.set_names(["date", "asset"])
    j = X.join(y, how="inner"); j = j[j["y"].notna()]
    pred = oos_predictions(j.drop(columns=["y"]), j["y"], model="linear", n_folds=4)
    ic = rank_ic(pred, ret, h=1)
    assert ic.mean() > 0.05   # planted signal recovered out-of-sample


from src.signals.ml.daily_harness.metrics import (
    book_pnl, bootstrap_sharpe_ci, long_short_weights, sharpe,
)


def test_long_short_weights_dollar_neutral():
    dates = ["2022-01-01", "2022-01-02"]
    assets = ["BTC", "ETH", "SOL", "AVAX"]
    pred = pd.DataFrame([[2.0, 1.0, -1.0, -2.0], [1.0, -1.0, 2.0, -2.0]], index=dates, columns=assets)
    w = long_short_weights(pred)
    assert np.allclose(w.sum(axis=1).to_numpy(), 0.0, atol=1e-9)        # market neutral
    assert np.allclose(w.abs().sum(axis=1).to_numpy(), 1.0, atol=1e-9)  # gross 1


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
