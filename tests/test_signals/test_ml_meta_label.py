"""Hermetic tests for the meta-labeling layer (AFML Ch. 3 & 10)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.signals.ml.daily_harness.meta_label import (
    apply_meta_sizing,
    bet_size,
    build_meta_features,
    make_meta_labels,
    meta_oos,
)


def _dates(n: int) -> pd.DatetimeIndex:
    return pd.date_range("2022-01-01", periods=n, freq="D")


def test_make_meta_labels_sign_match():
    d = _dates(2)
    cols = ["A", "B", "C"]
    # forecast at t0 signs [+, -, +]
    fc = pd.DataFrame([[0.5, -0.3, 0.2], [0.1, 0.1, 0.1]], index=d, columns=cols)
    # returns: fwd(t0) = ret(t1); demeaned across assets. ret(t1) = [.03,-.01,-.02] (mean 0)
    rets = pd.DataFrame([[0.0, 0.0, 0.0], [0.03, -0.01, -0.02]], index=d, columns=cols)
    lab = make_meta_labels(fc, rets, h=1)
    # only t0 row survives (t1 has NaN forward); demeaned fwd signs [+,-,-]
    # vs forecast signs [+,-,+] -> [1, 1, 0]
    assert lab.loc[(d[0], "A")] == 1
    assert lab.loc[(d[0], "B")] == 1
    assert lab.loc[(d[0], "C")] == 0
    # last date has no forward return -> excluded
    assert d[1] not in lab.index.get_level_values("date")


def test_make_meta_labels_drops_zero_side():
    d = _dates(2)
    cols = ["A", "B"]
    fc = pd.DataFrame([[0.0, 0.4], [0.1, 0.1]], index=d, columns=cols)
    rets = pd.DataFrame([[0.0, 0.0], [0.02, -0.02]], index=d, columns=cols)
    lab = make_meta_labels(fc, rets, h=1)
    # asset A has zero forecast (no side) -> dropped; B kept
    assert (d[0], "A") not in lab.index
    assert (d[0], "B") in lab.index


def test_bet_size_monotone_and_bounded():
    p = np.array([0.0, 0.3, 0.5, 0.7, 1.0])
    for mode in ("dprado", "linear", "prob"):
        s = bet_size(p, mode=mode)
        assert np.all(s >= 0.0) and np.all(s <= 1.0)
        assert np.all(np.diff(s) >= -1e-9), f"{mode} not monotone"
    # p<=0.5 -> 0 for dprado/linear (act/no-act semantics)
    assert bet_size(np.array([0.5]), "dprado")[0] == pytest.approx(0.0, abs=1e-6)
    assert bet_size(np.array([0.5]), "linear")[0] == pytest.approx(0.0, abs=1e-6)
    # full confidence -> full size
    assert bet_size(np.array([1.0]), "dprado")[0] == pytest.approx(1.0, abs=1e-3)


def test_bet_size_unknown_mode():
    with pytest.raises(ValueError):
        bet_size(np.array([0.5]), mode="nope")


def test_build_meta_features_shape_and_regime():
    d = _dates(3)
    cols = ["A", "B"]
    fc = pd.DataFrame(np.array([[0.5, -0.2], [0.1, 0.3], [-0.4, 0.2]]), index=d, columns=cols)
    post = pd.DataFrame(
        {"p_trending": [0.6, 0.5, 0.4], "p_choppy": [0.3, 0.3, 0.4], "p_stress": [0.1, 0.2, 0.2]},
        index=[str(x) for x in d],  # posterior stored str-indexed
    )
    vol = pd.DataFrame(np.full((3, 2), 0.04), index=d, columns=cols)
    feat = build_meta_features(fc, post, vol)
    assert list(feat.index.names) == ["date", "asset"]
    for c in ("conf", "fc", "conf_rank", "vol", "disp", "p_trending", "p_choppy", "p_stress"):
        assert c in feat.columns
    # regime cols must NOT be all-NaN (str/datetime alignment works)
    assert feat["p_trending"].notna().all()
    # conf == |fc|
    np.testing.assert_allclose(feat["conf"].to_numpy(), feat["fc"].abs().to_numpy())


def test_apply_meta_sizing_preserves_sign_and_keeps_unmatched():
    d = _dates(2)
    cols = ["A", "B"]
    fc = pd.DataFrame([[0.8, -0.4], [0.5, -0.5]], index=d, columns=cols)
    # meta prob only for t1; high conf for A, low for B
    p = pd.Series(
        [0.9, 0.2],
        index=pd.MultiIndex.from_tuples([(d[1], "A"), (d[1], "B")], names=["date", "asset"]),
    )
    sized = apply_meta_sizing(fc, p, mode="linear")
    # t0 untouched (no meta prob)
    assert sized.loc[d[0], "A"] == pytest.approx(0.8)
    # t1 A scaled by linear(0.9)=0.8 -> 0.4, sign preserved (+)
    assert sized.loc[d[1], "A"] == pytest.approx(0.5 * 0.8)
    assert np.sign(sized.loc[d[1], "A"]) == 1
    # t1 B: linear(0.2)=0 -> bet dropped
    assert sized.loc[d[1], "B"] == pytest.approx(0.0)


def test_meta_oos_runs_and_bounds():
    rng = np.random.default_rng(0)
    d = _dates(120)
    cols = ["A", "B", "C", "D"]
    # weak real signal: feature 'conf' correlates with label
    rows = []
    idx = []
    y = []
    for t in d:
        for a in cols:
            conf = rng.random()
            label = int(rng.random() < 0.4 + 0.3 * conf)  # higher conf -> more likely correct
            rows.append([conf, rng.normal(), rng.random(), 0.04, 0.01, 0.5, 0.3, 0.2])
            idx.append((t, a))
            y.append(label)
    mi = pd.MultiIndex.from_tuples(idx, names=["date", "asset"])
    X = pd.DataFrame(rows, index=mi, columns=["conf", "fc", "conf_rank", "vol", "disp", "p_trending", "p_choppy", "p_stress"])
    ys = pd.Series(y, index=mi)
    p, aucs = meta_oos(X, ys, model="logit", n_folds=3, embargo_days=2)
    assert not p.empty
    assert p.between(0.0, 1.0).all()
    assert len(aucs) >= 1
    # placebo runs without error and returns bounded probs
    pp, _ = meta_oos(X, ys, model="logit", n_folds=3, embargo_days=2, shuffle=True)
    assert pp.between(0.0, 1.0).all()


def test_meta_oos_embargo_must_cover_horizon():
    # embargo < h would let train labels peek into the test fold (C-1 leak class)
    mi = pd.MultiIndex.from_tuples([(pd.Timestamp("2022-01-01"), "A")], names=["date", "asset"])
    X = pd.DataFrame({"conf": [0.1]}, index=mi)
    y = pd.Series([1], index=mi)
    with pytest.raises(ValueError):
        meta_oos(X, y, model="logit", n_folds=3, embargo_days=2, h=5)
