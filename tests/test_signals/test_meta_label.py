"""Tests for per-book meta-labeling: triple-barrier labels + causal logistic P(act)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.signals.ml.meta_label import (
    MetaLabelPipeline,
    label_from_path,
    triple_barrier_label_matrix,
)


class TestLabelFromPath:
    def test_pt_first(self):  # reaches +barrier before -barrier
        assert label_from_path(np.array([0.2, 0.5]), 0.3) == 1

    def test_sl_first(self):
        assert label_from_path(np.array([-0.4]), 0.3) == 0

    def test_pt_before_sl_same_window(self):
        assert label_from_path(np.array([0.4, -0.9]), 0.3) == 1

    def test_timeout_positive(self):
        assert label_from_path(np.array([0.1, 0.2]), 0.5) == 1

    def test_timeout_negative(self):
        assert label_from_path(np.array([-0.1, -0.2]), 0.5) == 0


def _panels(n=400, seed=0):
    idx = pd.date_range("2020-01-01", periods=n, freq="D")
    rng = np.random.default_rng(seed)
    cols = ["BTC", "ETH", "SOL"]
    rets = pd.DataFrame(rng.normal(0, 0.03, (n, 3)), index=idx, columns=cols)
    sig = pd.DataFrame(np.sign(rng.normal(0, 1, (n, 3))), index=idx, columns=cols)
    vol = pd.DataFrame(0.6, index=idx, columns=cols)  # 60% annualized
    feats = {"f1": rets.rolling(7).mean(), "f2": rets.rolling(21).mean()}
    return idx, cols, rets, sig, vol, feats


class TestMetaLabelPipeline:
    def test_label_matrix_is_binary_and_purged(self):
        idx, cols, rets, sig, vol, _ = _panels()
        tr = idx[:300]
        lab = triple_barrier_label_matrix(sig, rets, vol, horizon=7, k=1.0, train_dates=tr)
        assert lab and all(v in (0, 1) for v in lab.values())
        # purge: every labeled date must leave a full 7-day forward window inside the data
        assert all(idx.get_loc(d) + 7 < len(idx) for (d, _a) in lab)

    def test_fit_predict_shape_and_range(self):
        idx, cols, rets, sig, vol, feats = _panels()
        pipe = MetaLabelPipeline(horizon=7, min_obs=30).fit(
            sig, rets, vol, feats, train_end=str(idx[300])[:10])
        p = pipe.predict(feats)
        assert list(p.columns) == cols and p.index.equals(feats["f1"].index)
        v = p.to_numpy(); v = v[~np.isnan(v)]
        assert v.min() >= 0.0 and v.max() <= 1.0
        assert pipe.last_train_date_ <= str(idx[300])[:10]

    def test_deterministic(self):
        idx, cols, rets, sig, vol, feats = _panels()
        a = MetaLabelPipeline(horizon=7, min_obs=30).fit(sig, rets, vol, feats, str(idx[300])[:10]).predict(feats)
        b = MetaLabelPipeline(horizon=7, min_obs=30).fit(sig, rets, vol, feats, str(idx[300])[:10]).predict(feats)
        pd.testing.assert_frame_equal(a, b)

    def test_fit_with_named_string_date_index(self):
        """Real-data parity: the production caller aligns panels with a *named* string-date
        index (``_to_grid`` sets ``name='date'``), while the label Series built from a
        tuple-keyed dict is unnamed. That level-name mismatch must not break ``X.join(y)``.

        Regression for: ``NotImplementedError: Index._join_level on non-unique index`` —
        pandas falls into a partial level-join (on the repeating ``date`` level) instead of a
        full tuple-join unless X and y share level names. Synthetic ``_panels`` masks this
        because its ``date_range`` index is unnamed (both sides ``[None, None]``)."""
        idx, cols, rets, sig, vol, feats = _panels()
        grid = pd.Index([str(d)[:10] for d in idx], name="date")  # mirrors _to_grid

        def regrid(df: pd.DataFrame) -> pd.DataFrame:
            out = df.copy()
            out.index = grid
            return out

        rets_g, sig_g, vol_g = regrid(rets), regrid(sig), regrid(vol)
        feats_g = {k: regrid(v) for k, v in feats.items()}
        pipe = MetaLabelPipeline(horizon=7, min_obs=30).fit(
            sig_g, rets_g, vol_g, feats_g, train_end=str(grid[300]))
        p = pipe.predict(feats_g)
        assert list(p.columns) == cols
        v = p.to_numpy()[~np.isnan(p.to_numpy())]
        assert v.min() >= 0.0 and v.max() <= 1.0
