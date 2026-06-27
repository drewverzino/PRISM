# Per-Book Meta-Labeling (Triple-Barrier) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:subagent-driven-development or superpowers:executing-plans. Steps use `- [ ]`.

**Goal:** Add per-book meta-labeling — keep each hand-built book as the directional primary, train a linear classifier on triple-barrier labels to predict P(act), and gate the book score `= s_b × P_act` — then measure gated-vs-ungated net-of-cost Sharpe + turnover.

**Architecture:** `book.compute()` gives direction (unchanged); `MetaLabelPipeline` predicts `P_act∈[0,1]` from the book's `compute_panels`; gated score `(s_b×P_act).clip(-1,1)` is injected into the unchanged v4 pipeline via `book_scores_override`. Triple-barrier label: time = book horizon, PT/SL = ±k·σ (k=1, σ = Parkinson, daily, scaled to horizon). Linear-first (logistic); no GBT. Spec: `docs/superpowers/specs/2026-06-27-meta-labeling-target-design.md`.

**Tech Stack:** pandas/NumPy, scikit-learn (`LogisticRegression`, `roc_auc_score`), pytest. Reuses `src/signals/ml/coverage.py` (`select_covered_columns`, `zero_impute`), `FeatureStore.parkinson_vol_panel`/`log_returns_panel`, `run_v4_pipeline`, `DEFAULT_FOLDS`.

## File Structure
- `src/signals/ml/meta_label.py` — NEW: `label_from_path`, `triple_barrier_label_matrix`, `MetaLabelPipeline`.
- `scripts/run_book_meta_label.py` — NEW: fold runner, gated-vs-ungated; CT then TF/FC.
- `tests/test_signals/test_meta_label.py` — NEW.

Test cmd: `uv run pytest tests/test_signals/test_meta_label.py -q -o addopts=""`

---

## Task 1: `label_from_path` (pure triple-barrier core)

- [ ] **Step 1: failing test** — `tests/test_signals/test_meta_label.py`:

```python
import numpy as np
import pandas as pd
import pytest
from src.signals.ml.meta_label import label_from_path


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
```

- [ ] **Step 2: run -> fail** (`ModuleNotFoundError`).
- [ ] **Step 3: implement** (top of `src/signals/ml/meta_label.py`):

```python
"""Per-book meta-labeling: triple-barrier labels + a linear P(act) classifier (spec
2026-06-27-meta-labeling-target-design). Causal: labels use only the asset's forward path
within the train window (purged by horizon); features use the existing causal panels."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.signals.ml.coverage import select_covered_columns, zero_impute


def label_from_path(cum_signed: np.ndarray, barrier: float) -> int:
    """Triple-barrier label on a direction-signed cumulative-return path.

    Returns 1 if the path reaches +barrier before -barrier (profit-take first); 0 if -barrier
    first (stop first); on time-out (neither touched), 1 if the final signed return > 0 else 0.
    """
    for v in cum_signed:
        if v >= barrier:
            return 1
        if v <= -barrier:
            return 0
    return 1 if cum_signed[-1] > 0 else 0
```

- [ ] **Step 4: run -> pass.**
- [ ] **Step 5: commit** — `git add src/signals/ml/meta_label.py tests/test_signals/test_meta_label.py && git commit -m "feat(ml): triple-barrier label_from_path (PT/SL/time-out)"`

---

## Task 2: `triple_barrier_label_matrix` + `MetaLabelPipeline`

`triple_barrier_label_matrix(book_signal, returns_panel, vol_panel, horizon, k, train_dates)` →
dict `{(date, asset): 0/1}` for train cells where `s_b≠0`, vol finite, and a full h-forward path
exists (so the label is realized ≤ train end — the purge). `barrier = k·vol·√(h/365)` (vol =
annualized Parkinson; /365 → daily var, ·h → horizon var). `MetaLabelPipeline.fit/predict` wraps it.

- [ ] **Step 1: failing test** (append):

```python
from src.signals.ml.meta_label import MetaLabelPipeline, triple_barrier_label_matrix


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
```

- [ ] **Step 2: run -> fail.**
- [ ] **Step 3: implement** (append to `meta_label.py`):

```python
def triple_barrier_label_matrix(book_signal, returns_panel, vol_panel, horizon, k, train_dates):
    """{(date, asset): 0/1} for train cells with a non-flat signal and a full realized h-path."""
    dates = returns_panel.index
    pos_of = {d: i for i, d in enumerate(dates)}
    arr = returns_panel.to_numpy()
    out: dict[tuple, int] = {}
    scale = math.sqrt(horizon / 365.0)
    for d in train_dates:
        i = pos_of.get(d)
        if i is None or i + 1 + horizon > len(dates):
            continue                                   # no full forward window -> not realized -> skip (purge)
        for j, a in enumerate(returns_panel.columns):
            s = book_signal.at[d, a] if a in book_signal.columns else np.nan
            v = vol_panel.at[d, a] if a in vol_panel.columns else np.nan
            if not np.isfinite(s) or s == 0 or not np.isfinite(v) or v <= 0:
                continue
            path = arr[i + 1: i + 1 + horizon, j]
            if np.isnan(path).any():
                continue
            cum_signed = (1.0 if s > 0 else -1.0) * np.cumsum(path)
            out[(d, a)] = label_from_path(cum_signed, k * v * scale)
    return out


class MetaLabelPipeline:
    """Linear logistic secondary model: features -> P(act). Causal, per-fold refit."""

    def __init__(self, horizon: int, k: float = 1.0, min_coverage: float = 0.60,
                 min_obs: int = 50, embargo: int = 0, C: float = 1.0) -> None:
        self.horizon, self.k = horizon, k
        self.min_coverage, self.min_obs, self.embargo, self.C = min_coverage, min_obs, embargo, C
        self.feature_names_: list[str] = []
        self.last_train_date_: str | None = None
        self.train_base_rate_: float = float("nan")
        self._scaler: StandardScaler | None = None
        self._model = None

    def _stack(self, panels, names, dates):
        return pd.DataFrame({f: panels[f].reindex(index=dates).stack() for f in names})

    def fit(self, book_signal, returns_panel, vol_panel, panels, train_end):
        dates = next(iter(panels.values())).index
        end_pos = int(dates.get_indexer([train_end])[0])
        last_pos = end_pos - self.horizon - self.embargo            # purge: labels realized <= train_end
        if last_pos < 0:
            raise ValueError("train window shorter than horizon")
        train_dates = dates[: last_pos + 1]
        self.last_train_date_ = train_dates[-1]
        labels = triple_barrier_label_matrix(
            book_signal, returns_panel, vol_panel, self.horizon, self.k, train_dates)
        if len(labels) < self.min_obs:
            raise ValueError(f"insufficient labeled rows: {len(labels)} < {self.min_obs}")
        mask = pd.Series(dates.isin(train_dates), index=dates)
        self.feature_names_ = select_covered_columns(panels, mask, self.min_coverage)
        if not self.feature_names_:
            raise ValueError("no panels meet min_coverage on the train window")
        y = pd.Series(labels)                                       # MultiIndex (date, asset)
        X = zero_impute(self._stack(panels, self.feature_names_, train_dates))
        joined = X.join(y.rename("__y__"), how="inner").dropna(subset=["__y__"])
        if joined["__y__"].nunique() < 2:
            raise ValueError("only one label class present on the train window")
        self.train_base_rate_ = float(joined["__y__"].mean())
        self._scaler = StandardScaler().fit(joined[self.feature_names_].to_numpy())
        Xs = self._scaler.transform(joined[self.feature_names_].to_numpy())
        self._model = LogisticRegression(
            C=self.C, max_iter=2000, class_weight="balanced", solver="lbfgs"
        ).fit(Xs, joined["__y__"].astype(int).to_numpy())
        return self

    def predict(self, panels):
        if self._model is None:
            raise RuntimeError("call fit() first")
        ref = next(iter(panels.values()))
        dates, cols = ref.index, ref.columns
        X = zero_impute(self._stack(panels, self.feature_names_, dates))
        p = pd.Series(self._model.predict_proba(self._scaler.transform(X.to_numpy()))[:, 1],
                      index=X.index)
        return p.unstack().reindex(index=dates, columns=cols).fillna(0.0)
```

- [ ] **Step 4: run -> pass.**
- [ ] **Step 5: commit** — `git add src/signals/ml/meta_label.py tests/test_signals/test_meta_label.py && git commit -m "feat(ml): MetaLabelPipeline — triple-barrier labels + causal logistic P(act)"`

---

## Task 3: gated-vs-ungated runner (`scripts/run_book_meta_label.py`)

Per book, per `DEFAULT_FOLDS` (2022-2024 = gate): build `fold_fs`; `s_b = book.compute(fold_fs)`;
`pipe = MetaLabelPipeline(horizon=H).fit(s_b, log_returns_panel, parkinson_vol_panel, book.compute_panels, tr_end)`;
`P = pipe.predict(panels)`; `gated = (s_b*P).clip(-1,1)`. Run `run_v4_pipeline` twice (override `{book: gated|s_b, others: compute}`, empirical $10MM). Per fold record OOS weekly Sharpe (gated & ungated), OOS mean `turnover_per_rebal` (both), and meta-label OOS AUC (`roc_auc_score` of test-fold labels vs P, when both classes present). Emit `docs/presentation/2026-06-27-{book}-metalabel.json` with per-fold gated−ungated ΔSharpe and Δturnover.

- [ ] **Step 1: write the runner.** Mirror `scripts/run_book_ml_phase2.py` structure. Core per fold:

```python
H = {"tf": 5, "ct": 21, "fc": 7}[book]
fold_fs = FeatureStore(store, SYMBOLS, tr_start, te_end)
s_b = base_book.compute(fold_fs)
panels = base_book.compute_panels(fold_fs)
rets = fold_fs.log_returns_panel(horizon=1)
vol = fold_fs.parkinson_vol_panel(window=21)              # annualized
pipe = MetaLabelPipeline(horizon=H, embargo=14).fit(s_b, rets, vol, panels, tr_end)
P = pipe.predict(panels)
gated = (s_b * P).reindex_like(s_b).clip(-1.0, 1.0)
def _sharpe(res):
    d = res.daily_returns.copy(); d.index = pd.to_datetime(d.index)
    oos = d[(d.index >= pd.Timestamp(te_start)) & (d.index <= pd.Timestamp(te_end))]
    w = oos.resample("W-FRI").sum()
    return float(w.mean()/w.std()*math.sqrt(52)) if len(w) > 2 and w.std() else 0.0
def _turn(res):
    t = res.turnover_per_rebal
    if t is None or t.empty: return float("nan")
    t = t.copy(); t.index = pd.to_datetime(t.index)
    o = t[(t.index >= pd.Timestamp(te_start)) & (t.index <= pd.Timestamp(te_end))]
    return float(o.mean()) if len(o) else float("nan")
ovr = lambda sc: {n: (sc if n == book else _BOOKS[n]().compute(fold_fs)) for n in _BOOKS}
res_g = run_v4_pipeline(fold_fs, SYMBOLS, enable_daily_mode=True, cost_model="empirical",
                        cost_nav=1e7, participation_cap=0.10, book_scores_override=ovr(gated))
res_u = run_v4_pipeline(fold_fs, SYMBOLS, enable_daily_mode=True, cost_model="empirical",
                        cost_nav=1e7, participation_cap=0.10, book_scores_override=ovr(s_b))
# AUC on test fold (causal labels realized within test, available data permitting)
```
For AUC: build labels on the **test** dates via `triple_barrier_label_matrix(s_b, rets, vol, H, 1.0, te_dates)`, align to `P`, `roc_auc_score` when both classes present (else NaN). `_BOOKS = {"tf":TFBook,"ct":CTBook,"fc":FCBook}`.

- [ ] **Step 2: run CT** — `uv run python scripts/run_book_meta_label.py ct`. **Apply the Rule-3 checklist**: a gated>ungated Sharpe with turnover DOWN is the hypothesis; a Sharpe jump with turnover UP or unchanged is a red flag (re-check the purge / label). Honest near-null is a valid outcome.
- [ ] **Step 3: run TF + FC** (same frozen pipeline).
- [ ] **Step 4: full gate** — `uv run pytest tests/test_signals tests/test_validation tests/test_data -q -o addopts=""` (existing suites unaffected; meta_label covered).
- [ ] **Step 5: commit** — script + 3 JSONs.

---

## Task 4: summary (`docs/presentation/2026-06-27-metalabel-summary.md`)
Per book: gated vs ungated net-of-cost Sharpe (2022-2024), turnover Δ, meta-label AUC. State plainly whether gating improves net-of-cost **via** turnover reduction, or is a null (ship ungated). Note 2025/26 are spent/partial context only. Commit.

---

## Self-Review
- **Spec coverage:** primary=book signal (Task 3 `s_b`), output=`s_b×P` continuous (Task 3 `gated`), triple-barrier time=horizon/PT-SL=±k·σ (Task 1/2), linear logistic no-GBT (Task 2), purge=horizon+embargo (Task 2 `last_pos`), gate=gated-vs-ungated Sharpe+turnover over 2022-2024 (Task 3), CT-first (Task 3 order). ✓
- **Causality:** labels only from train cells with a full realized forward window ≤ train_end (`triple_barrier_label_matrix` skip + `last_pos = end_pos - horizon - embargo`); `test_label_matrix_is_binary_and_purged` enforces. ✓
- **Placeholders:** none; Task 1/2 code complete; Task 3 is integration glue with the exact per-fold core given. ✓
- **Types:** `MetaLabelPipeline.fit(book_signal, returns_panel, vol_panel, panels, train_end)` / `predict(panels)->DataFrame[0,1]`; `triple_barrier_label_matrix(book_signal, returns_panel, vol_panel, horizon, k, train_dates)->dict`; `label_from_path(cum_signed, barrier)->int` — consistent across tasks. ✓
