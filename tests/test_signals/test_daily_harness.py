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
