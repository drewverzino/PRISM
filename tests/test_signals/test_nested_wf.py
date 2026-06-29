from __future__ import annotations

import numpy as np
import pandas as pd

from src.signals.ml.daily_harness.nested_wf import nested_wf_oos
from src.validation.ic_diagnostics import cross_sectional_ic, forward_returns


def test_nested_wf_recovers_signal_and_records_spans():
    dates = pd.date_range("2021-01-01", periods=400, freq="D").strftime("%Y-%m-%d").tolist()
    assets = ["A", "B", "C", "D", "E", "F"]
    rng = np.random.default_rng(0)
    feat = pd.DataFrame(rng.normal(0, 1, (400, 6)), index=dates, columns=assets)
    ret = 0.01 * feat.shift(1).fillna(0.0) + pd.DataFrame(rng.normal(0, 0.005, (400, 6)), index=dates, columns=assets)
    from src.signals.ml.target import demeaned_forward_return
    X = pd.DataFrame({"f": feat.stack()}); X.index = X.index.set_names(["date", "asset"])
    y = demeaned_forward_return(ret, 1).stack().rename("y"); y.index = y.index.set_names(["date", "asset"])
    j = X.join(y, how="inner"); j = j[j["y"].notna()]
    oos, spans = nested_wf_oos(j.drop(columns=["y"]), j["y"], ret, model="linear", spans=[1, 5, 21], n_outer=4)
    assert not oos.empty
    assert len(spans) >= 1 and all(s in (1, 5, 21) for s in spans)  # per-fold selected span
    ic = cross_sectional_ic(oos, forward_returns(ret, 1))
    assert ic.mean() > 0.03  # planted signal recovered out-of-sample


def test_feature_icir_ranks_signal_above_noise():
    import numpy as np, pandas as pd
    from src.signals.ml.daily_harness.nested_wf import feature_icir
    dates = pd.date_range("2021-01-01", periods=60, freq="D").strftime("%Y-%m-%d").tolist()
    assets = ["A", "B", "C", "D", "E", "F"]
    rng = np.random.default_rng(0)
    # target: cross-sectional demeaned next-dayish value
    tgt = pd.DataFrame(rng.normal(0, 1, (60, 6)), index=dates, columns=assets)
    tgt = tgt.sub(tgt.mean(axis=1), axis=0)
    signal = tgt + 0.1 * pd.DataFrame(rng.normal(0, 1, (60, 6)), index=dates, columns=assets)  # high IC
    noise = pd.DataFrame(rng.normal(0, 1, (60, 6)), index=dates, columns=assets)                # ~0 IC
    X = pd.DataFrame({"sig": signal.stack(), "noise": noise.stack()})
    X.index = X.index.set_names(["date", "asset"])
    y = tgt.stack(); y.index = y.index.set_names(["date", "asset"])
    icir = feature_icir(X, y)
    assert icir.index[0] == "sig"            # signal ranks first
    assert icir["sig"] > icir["noise"]
    assert abs(icir["noise"]) < icir["sig"]
