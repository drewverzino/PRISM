# Per-Book ML — Phase 1 Implementation Plan (CT-first vertical slice)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a causal, linear-only (elastic-net + PLS) per-book ML pipeline plus a nested walk-forward harness that measures, **net-of-cost**, whether a learned aggregation of a book's *existing* per-signal columns beats an equal-weight de-contaminated baseline — delivered end-to-end on the **CT** book first, then generalized to TF/FC.

**Architecture:** Each book already builds a dict of per-signal `[-1,+1]` panels and then collapses it via `weighted_composite → tanh`. We (1) expose that panels dict, (2) replace the collapse with a per-fold-refit linear model predicting cross-sectionally-demeaned forward return, and (3) measure it by injecting the ML book scores into the *unchanged* v4 pipeline via the existing `book_scores_override` kwarg and running it with `cost_model="empirical"`. The combiner, regime, conviction, sizing, risk, and cost layers are untouched.

**Tech Stack:** Python 3, pandas/numpy, scikit-learn ≥1.3 (`ElasticNetCV`, `PLSRegression`, `StandardScaler`), pytest. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-06-26-causal-per-book-ml-design.md` (with the 2026-06-27 cost-realism amendment). This plan implements **Phase 1 only** (linear-only, existing columns, net-of-cost gate). Phase 2 (378-pool feature families) and Phase 3 (GBT) are separate later plans, gated on Phase 1 results.

**Honest framing (from the amendment):** This is a *measurement program, not a rescue*. The prior is that net-of-cost edge is marginal; the harness is built to be able to return "no edge." Tasks that run on real data therefore record the per-fold distribution — they do **not** assert a target Sharpe.

---

## File Structure

**New module `src/signals/ml/`** (one responsibility per file):
- `src/signals/ml/__init__.py` — package marker + public exports.
- `src/signals/ml/target.py` — cross-sectionally demeaned forward-return target + causal winsorization.
- `src/signals/ml/coverage.py` — per-fold column coverage drop + causal zero-impute for centered signals (spec §6).
- `src/signals/ml/models.py` — the linear model menu (elastic-net, PLS) behind one fit/predict interface, deterministic.
- `src/signals/ml/pipeline.py` — `MLBookPipeline`: stack panels → causal scale → model → score in `[-1,+1]`. Validation-mode fit-once.
- `src/signals/ml/baseline.py` — equal-weight de-contaminated book score (the per-book floor benchmark).
- `src/signals/ml/book_ml.py` — `MLBook(BaseBook)`: wraps a base book's panels + an `MLBookPipeline` in an expanding-window monthly-refit loop (production scoring), same interface.
- `src/signals/ml/selection.py` — inner-loop forward-chaining model selection by OOS rank IC + turnover tiebreaker.

**New harness:**
- `src/validation/nested_wf.py` — outer annual folds; per fold: inner-select → fit on train → score → inject via `book_scores_override` → `run_v4_pipeline(cost_model="empirical")` → filter OOS → metrics + baseline + BTC B&H.

**Modified (small, safe refactors — expose panels without changing output):**
- `src/signals/books/ct.py` — split `compute()` into `compute_panels(fs) -> dict` + `compute()` (bit-exact output).
- `src/signals/books/tf.py`, `src/signals/books/fc.py` — same split (Task 10).

**Tests:**
- `tests/test_signals/test_ml_target.py`, `test_ml_coverage.py`, `test_ml_models.py`, `test_ml_pipeline.py`, `test_ml_baseline.py`, `test_ml_book.py`, `test_ml_selection.py`, `test_ct_compute_panels.py`
- `tests/test_validation/test_nested_wf.py`

**Scripts:**
- `scripts/run_ct_ml_phase1.py` — runs the CT nested-WF and writes the comparison artifact.

---

## Task 1: Expose CT's feature panels (`compute_panels`) without changing output

**Files:**
- Modify: `src/signals/books/ct.py`
- Test: `tests/test_signals/test_ct_compute_panels.py`

The ML design matrix *is* the dict of per-signal panels CT already builds before `weighted_composite`. We extract that into a public `compute_panels(fs)` method and make `compute()` call it, so `compute()` output stays bit-exact. **This mirrors TF's existing `compute_panels` (`tf.py:89`)** — use the identical name and signature. CT has a *dormant* Kalman scaler between `weighted_composite` and `tanh` (no-op at the default `_KALMAN_COEFF = 0.0`), so the bit-exact derivation `tanh(weighted_composite(compute_panels)/2).clip(-1,1)` holds at default config; `compute_panels` returns only the additive panels and `compute()` keeps the (no-op) scaler.

- [ ] **Step 1: Write the failing test (panels exposed + compute unchanged)**

```python
# tests/test_signals/test_ct_compute_panels.py
import numpy as np
import pandas as pd

from src.signals.books.ct import CTBook, CT_PRIOR_WEIGHTS


class TestCTBuildPanels:
    def test_compute_panels_returns_all_prior_weight_keys(self, fs):
        panels = CTBook().compute_panels(fs)
        assert isinstance(panels, dict)
        # Every weighted feature must have a panel (active AND ablated).
        for name in CT_PRIOR_WEIGHTS:
            assert name in panels, f"missing panel {name}"
            assert isinstance(panels[name], pd.DataFrame)

    def test_panels_share_index_and_columns(self, fs):
        panels = CTBook().compute_panels(fs)
        ref = next(iter(panels.values()))
        for name, p in panels.items():
            assert list(p.columns) == list(ref.columns), name
            assert p.index.equals(ref.index), name

    def test_compute_is_bit_exact_after_refactor(self, fs):
        # Golden: compute() must equal weighted_composite(compute_panels)->tanh->clip.
        from src.signals.signal_processing import weighted_composite
        book = CTBook()
        out = book.compute(fs)
        panels = book.compute_panels(fs)
        expected = np.tanh(weighted_composite(panels, CT_PRIOR_WEIGHTS) / 2).clip(-1.0, 1.0)
        pd.testing.assert_frame_equal(out, expected)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_signals/test_ct_compute_panels.py -v`
Expected: FAIL — `AttributeError: 'CTBook' object has no attribute 'compute_panels'`.

- [ ] **Step 3: Refactor `ct.py` — extract `compute_panels`**

In `src/signals/books/ct.py`, move the body of `compute()` that builds the per-signal panels (through the `panels = {fname: pd.DataFrame(sym_dict) ...}` construction) into a new method `compute_panels(self, fs) -> dict[str, pd.DataFrame]` that returns the `panels` dict (the same dict currently passed to `weighted_composite`). Then make `compute()`:

```python
    def compute_panels(self, fs: FeatureStore) -> dict[str, pd.DataFrame]:
        """Return the per-signal feature panels (the ML design matrix).

        Each value is a (dates × symbols) DataFrame of causal, standardized
        signal values keyed by the names in ``CT_PRIOR_WEIGHTS``. This is the
        exact dict that ``compute()`` collapses via ``weighted_composite``.
        Exposed so the per-book ML pipeline can learn the aggregation.
        """
        # ... existing panel-building logic from compute() ...
        # (every name in CT_PRIOR_WEIGHTS must be a key in `panels`)
        return panels

    def compute(self, fs: FeatureStore) -> pd.DataFrame:
        panels = self.compute_panels(fs)
        composite = weighted_composite(panels, CT_PRIOR_WEIGHTS)
        result = np.tanh(composite / 2)
        result = result.clip(-1.0, 1.0)
        validate_forecast(result, book_name="ct")
        return result
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_signals/test_ct_compute_panels.py -v`
Expected: PASS (all three).

- [ ] **Step 5: Run the existing CT/pipeline regression tests to confirm no behavior change**

Run: `uv run pytest tests/test_signals -k "ct or book" -q`
Expected: PASS — `compute()` output is unchanged, so any golden CT tests stay green.

- [ ] **Step 6: Commit**

```bash
git add src/signals/books/ct.py tests/test_signals/test_ct_compute_panels.py
git commit -m "refactor(ct): expose compute_panels() seam for per-book ML (output bit-exact)"
```

---

## Task 2: Demeaned forward-return target + causal winsorization

**Files:**
- Create: `src/signals/ml/__init__.py`
- Create: `src/signals/ml/target.py`
- Test: `tests/test_signals/test_ml_target.py`

Target = cross-sectionally demeaned forward return at the book horizon (predict idiosyncratic alpha, not market beta). Winsorization uses **train-fold** quantiles only (causal).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_signals/test_ml_target.py
import numpy as np
import pandas as pd

from src.signals.ml.target import demeaned_forward_return, winsorize_causal


def _returns_panel(n=60, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-01", periods=n, freq="D").strftime("%Y-%m-%d")
    return pd.DataFrame(rng.normal(0, 0.02, (n, 4)),
                        index=dates, columns=["BTC", "ETH", "SOL", "LINK"])


class TestTarget:
    def test_demean_rows_sum_to_zero(self):
        rp = _returns_panel()
        tgt = demeaned_forward_return(rp, h=7)
        # Each fully-observed row of the demeaned target sums to ~0 across assets.
        row_means = tgt.dropna(how="any").mean(axis=1)
        assert np.allclose(row_means.values, 0.0, atol=1e-12)

    def test_forward_and_causal(self):
        rp = _returns_panel()
        tgt = demeaned_forward_return(rp, h=7)
        # Last h rows have no realized forward window -> NaN.
        assert tgt.iloc[-7:].isna().all().all()
        assert tgt.index.equals(rp.index)

    def test_winsorize_uses_train_quantiles_only(self):
        s = pd.Series(np.arange(-50, 50, dtype=float))
        # Fit clip bounds on first 50 obs, apply to all.
        clipped, lo, hi = winsorize_causal(s, train_mask=s.index < 50, q=0.05)
        train = s[s.index < 50]
        assert lo == train.quantile(0.05)
        assert hi == train.quantile(0.95)
        assert clipped.max() <= hi and clipped.min() >= lo
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_signals/test_ml_target.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.signals.ml'`.

- [ ] **Step 3: Create the package marker and the target module**

```python
# src/signals/ml/__init__.py
"""Per-book ML pipeline (Phase 1: causal linear aggregation of existing signals)."""
```

```python
# src/signals/ml/target.py
"""ML targets: cross-sectionally demeaned forward return + causal winsorization.

The model predicts the *idiosyncratic* component of forward return (the market
factor is ~66% of variance and is not forecastable per-asset), so the target is
demeaned across the cross-section at each date. Winsorization bounds are fit on
the training mask only — never the full sample — to stay causal.
"""
from __future__ import annotations

import pandas as pd

from src.validation.ic_diagnostics import forward_returns


def demeaned_forward_return(returns_panel: pd.DataFrame, h: int) -> pd.DataFrame:
    """Forward h-day log return (t+1..t+h), demeaned across assets per date.

    Reuses the causal ``forward_returns`` helper (rolling(h).sum().shift(-h)),
    then subtracts the per-date cross-sectional mean so rows sum to ~0.
    """
    fwd = forward_returns(returns_panel, h)
    return fwd.sub(fwd.mean(axis=1), axis=0)


def winsorize_causal(
    s: pd.Series, train_mask: pd.Series, q: float = 0.05
) -> tuple[pd.Series, float, float]:
    """Clip *s* to the [q, 1-q] quantiles computed on the training rows only.

    Returns (clipped_series, lo, hi). ``train_mask`` is a boolean Series aligned
    to ``s.index`` selecting the in-train observations whose quantiles define the
    bounds. Applying train bounds to the whole series introduces no lookahead.
    """
    train = s[train_mask]
    lo = float(train.quantile(q))
    hi = float(train.quantile(1.0 - q))
    return s.clip(lo, hi), lo, hi
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_signals/test_ml_target.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/signals/ml/__init__.py src/signals/ml/target.py tests/test_signals/test_ml_target.py
git commit -m "feat(ml): demeaned forward-return target + causal winsorization"
```

---

## Task 3: Per-fold coverage handling (drop sparse columns, causal zero-impute)

**Files:**
- Create: `src/signals/ml/coverage.py`
- Test: `tests/test_signals/test_ml_coverage.py`

Spec §6: per training fold, drop feature columns whose coverage is below a threshold, then causally impute the remainder. Because the panels are centered z-scores, the causal impute value is 0.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_signals/test_ml_coverage.py
import numpy as np
import pandas as pd

from src.signals.ml.coverage import select_covered_columns, zero_impute


def _panels():
    idx = pd.RangeIndex(10)
    full = pd.DataFrame(np.ones((10, 2)), index=idx, columns=["BTC", "ETH"])
    sparse = full.copy()
    sparse.iloc[:8] = np.nan  # 20% coverage
    return {"good": full, "bad": sparse}


class TestCoverage:
    def test_drops_low_coverage_columns(self):
        panels = _panels()
        train_mask = pd.Series(True, index=panels["good"].index)
        kept = select_covered_columns(panels, train_mask, min_coverage=0.60)
        assert "good" in kept and "bad" not in kept

    def test_zero_impute_fills_nan_only(self):
        df = pd.DataFrame({"a": [1.0, np.nan, 3.0]})
        out = zero_impute(df)
        assert out["a"].tolist() == [1.0, 0.0, 3.0]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_signals/test_ml_coverage.py -v`
Expected: FAIL — module missing.

- [ ] **Step 3: Implement coverage module**

```python
# src/signals/ml/coverage.py
"""Per-fold coverage handling for the per-book ML design matrix (spec §6).

Drop feature columns whose non-NaN coverage on the *training* rows is below a
threshold, then zero-impute the survivors. Centered z-score signals impute to 0,
which is causal (no future information used)."""
from __future__ import annotations

import pandas as pd


def select_covered_columns(
    panels: dict[str, pd.DataFrame], train_mask: pd.Series, min_coverage: float = 0.60
) -> list[str]:
    """Names of panels whose train-row coverage >= ``min_coverage``.

    Coverage = fraction of non-NaN cells across all assets on training dates.
    """
    kept = []
    for name, panel in panels.items():
        train_block = panel.loc[train_mask[train_mask].index]
        coverage = float(train_block.notna().mean().mean())
        if coverage >= min_coverage:
            kept.append(name)
    return kept


def zero_impute(df: pd.DataFrame) -> pd.DataFrame:
    """Fill NaN with 0.0 (valid for centered z-score features)."""
    return df.fillna(0.0)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_signals/test_ml_coverage.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/signals/ml/coverage.py tests/test_signals/test_ml_coverage.py
git commit -m "feat(ml): per-fold coverage drop + causal zero-impute (spec §6)"
```

---

## Task 4: Linear model menu (elastic-net + PLS) behind one interface

**Files:**
- Create: `src/signals/ml/models.py`
- Test: `tests/test_signals/test_ml_models.py`

Two linear families, deterministic, one `make_model(name)` factory returning a sklearn-compatible regressor. Elastic-net is the primary tool for the deliberately near-collinear families (L1+L2 grouped selection); PLS is the supervised reducer-regressor.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_signals/test_ml_models.py
import numpy as np

from src.signals.ml.models import MODEL_NAMES, make_model


class TestModels:
    def test_known_names(self):
        assert set(MODEL_NAMES) == {"elastic_net", "pls"}

    def test_fit_predict_shape_and_determinism(self):
        rng = np.random.default_rng(0)
        X = rng.normal(0, 1, (200, 5))
        y = X[:, 0] * 0.3 + rng.normal(0, 0.1, 200)
        for name in MODEL_NAMES:
            m1 = make_model(name).fit(X, y)
            m2 = make_model(name).fit(X, y)
            p1, p2 = m1.predict(X), m2.predict(X)
            assert p1.shape == (200,)
            assert np.allclose(p1, p2), f"{name} not deterministic"

    def test_unknown_name_raises(self):
        import pytest
        with pytest.raises(ValueError, match="unknown model"):
            make_model("xgboost")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_signals/test_ml_models.py -v`
Expected: FAIL — module missing.

- [ ] **Step 3: Implement the model menu**

```python
# src/signals/ml/models.py
"""Linear model menu for Phase-1 per-book ML.

elastic_net: ElasticNetCV — L1+L2 with internal CV over the l1_ratio/alpha grid,
    correct for the pool's deliberately near-collinear families.
pls: PLSRegression — supervised dimensionality reduction + regression; components
    chosen to covary with the target (does not project the signal away like PCA).

Both are deterministic (fixed CV folds / no randomness) and expose the sklearn
fit/predict interface. GBT is intentionally absent — it is Phase 3 only."""
from __future__ import annotations

import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import ElasticNetCV

MODEL_NAMES = ("elastic_net", "pls")


class _PLSWrapper:
    """PLSRegression with a 1-D predict() (sklearn returns (n, 1))."""

    def __init__(self, n_components: int = 2) -> None:
        self._pls = PLSRegression(n_components=n_components, scale=False)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_PLSWrapper":
        self._pls.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._pls.predict(X).ravel()


def make_model(name: str):
    """Return a fresh sklearn-compatible regressor for *name*."""
    if name == "elastic_net":
        # Deterministic: no random_state needed (coordinate descent on a fixed
        # cv grid). l1_ratio grid spans ridge-like (.1) to lasso-like (.9).
        return ElasticNetCV(
            l1_ratio=[0.1, 0.5, 0.7, 0.9, 0.95],
            n_alphas=50,
            cv=3,
            max_iter=5000,
            fit_intercept=True,
        )
    if name == "pls":
        return _PLSWrapper(n_components=2)
    raise ValueError(f"unknown model: {name!r}")
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_signals/test_ml_models.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/signals/ml/models.py tests/test_signals/test_ml_models.py
git commit -m "feat(ml): linear model menu (elastic-net + PLS), deterministic"
```

---

## Task 5: `MLBookPipeline` — stack panels, fit causally, score in [-1,+1]

**Files:**
- Create: `src/signals/ml/pipeline.py`
- Test: `tests/test_signals/test_ml_pipeline.py`

The core unit. `fit(panels, returns_panel, train_end)` stacks `(asset, date)` rows over the train window — **only dates whose forward window is realized by `train_end`** — fits StandardScaler(train) + model. `predict(panels)` scores any span → per-date cross-sectional z → tanh → `[-1,+1]`.

- [ ] **Step 1: Write the failing test (leakage + interface)**

```python
# tests/test_signals/test_ml_pipeline.py
import numpy as np
import pandas as pd

from src.signals.ml.pipeline import MLBookPipeline


def _toy(n=200, seed=1):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-01", periods=n, freq="D").strftime("%Y-%m-%d")
    cols = ["BTC", "ETH", "SOL", "LINK"]
    rp = pd.DataFrame(rng.normal(0, 0.02, (n, 4)), index=dates, columns=cols)
    # A signal that genuinely correlates with next-7d demeaned return.
    sig = rp.shift(-7).rolling(7).sum().shift(0).sub(
        rp.shift(-7).rolling(7).sum().mean(axis=1), axis=0).fillna(0.0)
    panels = {"good": (sig + rng.normal(0, 0.5, (n, 4))).clip(-3, 3),
              "noise": pd.DataFrame(rng.normal(0, 1, (n, 4)), index=dates, columns=cols)}
    return panels, rp, dates


class TestPipeline:
    def test_fit_does_not_use_unrealized_rows(self):
        panels, rp, dates = _toy()
        pipe = MLBookPipeline(model_name="elastic_net", horizon=7)
        train_end = dates[100]
        pipe.fit(panels, rp, train_end=train_end)
        # The training X must exclude dates within `horizon` of train_end
        # (their forward return is not realized by train_end).
        assert pipe.last_train_date_ <= dates[100 - 7]

    def test_predict_interface_contract(self):
        panels, rp, dates = _toy()
        pipe = MLBookPipeline(model_name="elastic_net", horizon=7).fit(
            panels, rp, train_end=dates[150])
        scores = pipe.predict(panels)
        from src.signals.base import validate_forecast
        assert list(scores.columns) == list(rp.columns)
        assert scores.index.equals(rp.index)
        valid = scores.stack().dropna()
        assert (valid.abs() <= 1.0 + 1e-6).all()
        validate_forecast(scores, book_name="ct_ml")  # must not raise

    def test_drops_sparse_columns(self):
        panels, rp, dates = _toy()
        panels["allnan"] = panels["good"] * np.nan
        pipe = MLBookPipeline(model_name="elastic_net", horizon=7).fit(
            panels, rp, train_end=dates[150])
        assert "allnan" not in pipe.feature_names_
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_signals/test_ml_pipeline.py -v`
Expected: FAIL — module missing.

- [ ] **Step 3: Implement `MLBookPipeline`**

```python
# src/signals/ml/pipeline.py
"""Per-book ML pipeline: panels -> causal scale -> linear model -> [-1,+1] score.

Validation/fit-once mode. The expanding-window production wrapper lives in
``book_ml.py`` and reuses this fit/predict. Causality: training rows are only
those (asset, date) pairs whose forward target window is realized by
``train_end`` (mirrors ``signal_weight_opt.learn_signal_weights_at``)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.signals.ml.coverage import select_covered_columns, zero_impute
from src.signals.ml.models import make_model
from src.signals.ml.target import demeaned_forward_return, winsorize_causal


class MLBookPipeline:
    """Fit a linear aggregation of a book's per-signal panels, causally."""

    def __init__(
        self,
        model_name: str = "elastic_net",
        horizon: int = 21,
        min_coverage: float = 0.60,
        winsor_q: float = 0.01,
        min_obs: int = 200,
        embargo: int = 0,
    ) -> None:
        self.model_name = model_name
        self.horizon = horizon
        self.min_coverage = min_coverage
        self.winsor_q = winsor_q
        self.min_obs = min_obs
        self.embargo = embargo               # extra purge days after the horizon (spec §6 embargo)
        self.feature_names_: list[str] = []
        self.last_train_date_: str | None = None
        self._scaler: StandardScaler | None = None
        self._model = None

    def _stack(self, panels, names, dates):
        """Stack selected panels into a long (row, feature) frame indexed by (date, asset)."""
        cols = {f: panels[f].reindex(index=dates).loc[dates].stack(dropna=False) for f in names}
        X = pd.DataFrame(cols)
        return X

    def fit(self, panels: dict[str, pd.DataFrame], returns_panel: pd.DataFrame,
            train_end: str) -> "MLBookPipeline":
        ref = next(iter(panels.values()))
        dates = ref.index
        end_pos = int(dates.get_indexer([train_end])[0])
        last_train_pos = end_pos - self.horizon - self.embargo   # purge horizon + embargo (spec §6)
        if last_train_pos < 0:
            raise ValueError("train window shorter than horizon")
        train_dates = dates[: last_train_pos + 1]
        self.last_train_date_ = train_dates[-1]

        train_mask = pd.Series(dates.isin(train_dates), index=dates)
        self.feature_names_ = select_covered_columns(panels, train_mask, self.min_coverage)

        target = demeaned_forward_return(returns_panel, self.horizon)
        X = zero_impute(self._stack(panels, self.feature_names_, train_dates))
        y = target.reindex(index=dates).loc[train_dates].stack(dropna=False)
        long = X.join(y.rename("__y__")).dropna(subset=["__y__"])
        if len(long) < self.min_obs:
            raise ValueError(f"insufficient training rows: {len(long)} < {self.min_obs}")

        y_w, _, _ = winsorize_causal(
            long["__y__"], pd.Series(True, index=long.index), q=self.winsor_q)
        self._scaler = StandardScaler().fit(long[self.feature_names_].to_numpy())
        Xs = self._scaler.transform(long[self.feature_names_].to_numpy())
        self._model = make_model(self.model_name).fit(Xs, y_w.to_numpy())
        return self

    def predict(self, panels: dict[str, pd.DataFrame]) -> pd.DataFrame:
        ref = next(iter(panels.values()))
        dates, cols = ref.index, ref.columns
        X = zero_impute(self._stack(panels, self.feature_names_, dates))
        raw = pd.Series(self._model.predict(self._scaler.transform(X.to_numpy())),
                        index=X.index)
        pred = raw.unstack()                      # (dates × assets)
        pred = pred.reindex(index=dates, columns=cols)
        # Causal cross-sectional z then tanh squash to [-1, +1].
        mu = pred.mean(axis=1)
        sd = pred.std(axis=1).clip(lower=1e-8)
        z = pred.sub(mu, axis=0).div(sd, axis=0).clip(-3, 3)
        return np.tanh(z / 2).clip(-1.0, 1.0)
```

> Note: `stack(dropna=False)` produces a MultiIndex `(date, asset)`; `.unstack()` inverts it. `last_train_pos = end_pos - horizon` is the same purge rule as `signal_weight_opt.learn_signal_weights_at` (only rows whose forward window is realized by `train_end` are trained on).

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_signals/test_ml_pipeline.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/signals/ml/pipeline.py tests/test_signals/test_ml_pipeline.py
git commit -m "feat(ml): MLBookPipeline — causal stack/fit/score in [-1,+1]"
```

---

## Task 6: Equal-weight de-contaminated baseline

**Files:**
- Create: `src/signals/ml/baseline.py`
- Test: `tests/test_signals/test_ml_baseline.py`

The per-book floor (spec §8): an equal-weight aggregation of the *same* feature family, run causally (no hindsight selection, no fitted weights). This is what the ML model must beat to prove learned aggregation adds value.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_signals/test_ml_baseline.py
import numpy as np
import pandas as pd

from src.signals.ml.baseline import equal_weight_book_score


class TestBaseline:
    def test_equal_weight_mean_then_tanh(self):
        idx = pd.RangeIndex(5)
        a = pd.DataFrame(np.ones((5, 2)), index=idx, columns=["BTC", "ETH"])
        b = pd.DataFrame(-np.ones((5, 2)), index=idx, columns=["BTC", "ETH"])
        out = equal_weight_book_score({"a": a, "b": b})
        # equal-weight mean of +1 and -1 = 0 -> tanh(0)=0
        assert np.allclose(out.values, 0.0)

    def test_output_in_range_and_nan_aware(self):
        idx = pd.RangeIndex(5)
        a = pd.DataFrame(np.full((5, 2), 3.0), index=idx, columns=["BTC", "ETH"])
        a.iloc[0, 0] = np.nan
        out = equal_weight_book_score({"a": a})
        valid = out.stack().dropna()
        assert (valid.abs() <= 1.0 + 1e-6).all()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_signals/test_ml_baseline.py -v`
Expected: FAIL — module missing.

- [ ] **Step 3: Implement baseline (reuse `weighted_composite` with unit weights)**

```python
# src/signals/ml/baseline.py
"""Equal-weight de-contaminated book score — the per-book ML floor (spec §8).

Equal-weight (unit-weight) NaN-aware average of the SAME feature panels the ML
model sees, squashed by tanh into [-1,+1]. No hindsight selection, no fitted
weights: isolates whether learned aggregation beats naive pooling."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.signals.signal_processing import weighted_composite


def equal_weight_book_score(panels: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """tanh(equal_weight_mean(panels) / 2), clipped to [-1, +1]."""
    weights = {name: 1.0 for name in panels}
    composite = weighted_composite(panels, weights)
    return np.tanh(composite / 2).clip(-1.0, 1.0)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_signals/test_ml_baseline.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/signals/ml/baseline.py tests/test_signals/test_ml_baseline.py
git commit -m "feat(ml): equal-weight de-contaminated baseline (per-book floor)"
```

---

## Task 7: Inner-loop model selection (OOS rank IC + turnover tiebreaker)

**Files:**
- Create: `src/signals/ml/selection.py`
- Test: `tests/test_signals/test_ml_selection.py`

Forward-chaining time-series CV *inside a train window* picks the model (elastic_net vs pls) by mean OOS rank IC, breaking near-ties by lower turnover (Decision 4). Never touches the outer test fold.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_signals/test_ml_selection.py
import numpy as np
import pandas as pd

from src.signals.ml.selection import select_model


def _signal_panels(n=400, seed=3):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2021-01-01", periods=n, freq="D").strftime("%Y-%m-%d")
    cols = ["BTC", "ETH", "SOL", "LINK"]
    rp = pd.DataFrame(rng.normal(0, 0.02, (n, 4)), index=dates, columns=cols)
    fwd = rp.rolling(7).sum().shift(-7)
    good = fwd.sub(fwd.mean(axis=1), axis=0).fillna(0.0).clip(-3, 3)  # leak-free? see note
    panels = {"good": (good + rng.normal(0, 0.3, (n, 4))).clip(-3, 3),
              "noise": pd.DataFrame(rng.normal(0, 1, (n, 4)), index=dates, columns=cols)}
    return panels, rp, dates


class TestSelection:
    def test_returns_a_known_model_and_score(self):
        panels, rp, dates = _signal_panels()
        choice = select_model(panels, rp, horizon=7,
                              train_dates=dates[: 300], n_inner=3)
        assert choice["model_name"] in ("elastic_net", "pls")
        assert "mean_ic" in choice and "turnover" in choice

    def test_does_not_use_dates_after_train(self):
        panels, rp, dates = _signal_panels()
        # Corrupt everything after index 300 with NaN; selection must still work
        # using only train_dates -> proves it never reads beyond the train window.
        for p in panels.values():
            p.iloc[300:] = np.nan
        choice = select_model(panels, rp, horizon=7,
                              train_dates=dates[: 300], n_inner=3)
        assert choice["model_name"] in ("elastic_net", "pls")
```

> Note for the executor: the synthetic `good` panel above is intentionally constructed to carry signal; it is *test* data, not production. The leakage guard under test is `select_model` only consuming `train_dates`.

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_signals/test_ml_selection.py -v`
Expected: FAIL — module missing.

- [ ] **Step 3: Implement selection**

```python
# src/signals/ml/selection.py
"""Inner-loop model selection by OOS rank IC + turnover tiebreaker (Decision 4).

Forward-chaining CV inside a single outer training window. For each candidate
model we fit on an inner-train prefix and score the inner-test slice, accumulate
rank IC (Spearman, cross-sectional) and signal turnover. Selection = highest mean
IC; ties within IC_TIE are broken by lower turnover so we never pick a high-churn
model that would die net-of-cost."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.signals.ml.models import MODEL_NAMES
from src.signals.ml.pipeline import MLBookPipeline
from src.validation.ic_diagnostics import cross_sectional_ic, forward_returns

IC_TIE = 0.005  # IC differences below this are "ties" -> use turnover


def _turnover(scores: pd.DataFrame) -> float:
    """Mean absolute week-over-week change of the score panel (annualized-free)."""
    return float(scores.diff().abs().mean().mean())


def select_model(
    panels: dict[str, pd.DataFrame],
    returns_panel: pd.DataFrame,
    horizon: int,
    train_dates: pd.Index,
    n_inner: int = 3,
) -> dict:
    """Return {model_name, mean_ic, turnover} chosen on inner forward-chaining CV."""
    fwd = forward_returns(returns_panel, horizon)
    # Forward-chaining splits over the train window: growing prefix -> next slice.
    fold_size = len(train_dates) // (n_inner + 1)
    results = []
    for name in MODEL_NAMES:
        ics, turns = [], []
        for k in range(1, n_inner + 1):
            inner_train_end = train_dates[fold_size * k - 1]
            inner_test = train_dates[fold_size * k: fold_size * (k + 1)]
            if len(inner_test) == 0:
                continue
            try:
                pipe = MLBookPipeline(model_name=name, horizon=horizon).fit(
                    {f: p.loc[: inner_train_end] for f, p in panels.items()},
                    returns_panel.loc[: inner_train_end],
                    train_end=inner_train_end,
                )
                scores = pipe.predict({f: p.loc[inner_test] for f, p in panels.items()})
            except ValueError:
                continue
            ic = cross_sectional_ic(scores, fwd.loc[inner_test])
            if len(ic):
                ics.append(float(ic.mean()))
                turns.append(_turnover(scores))
        if ics:
            results.append({"model_name": name,
                            "mean_ic": float(np.mean(ics)),
                            "turnover": float(np.mean(turns))})

    if not results:
        # Degenerate fallback: default to elastic_net.
        return {"model_name": "elastic_net", "mean_ic": float("nan"), "turnover": float("nan")}

    best_ic = max(r["mean_ic"] for r in results)
    contenders = [r for r in results if best_ic - r["mean_ic"] <= IC_TIE]
    return min(contenders, key=lambda r: r["turnover"])
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_signals/test_ml_selection.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/signals/ml/selection.py tests/test_signals/test_ml_selection.py
git commit -m "feat(ml): inner-loop selection by OOS rank IC + turnover tiebreaker"
```

---

## Task 8: `MLBook` — expanding-window production scoring behind the BaseBook interface

**Files:**
- Create: `src/signals/ml/book_ml.py`
- Test: `tests/test_signals/test_ml_book.py`

Wraps a base book's `compute_panels` + a *frozen* model choice in an expanding-window monthly refit (mirrors `rolling_signal_weights` / `compute_rolling_book_ic_weights`) so `score[t]` uses only data ≤ `t − purge`. Emits the `(dates × assets)` `[-1,+1]` panel the pipeline expects via `book_scores_override`.

- [ ] **Step 1: Write the failing test (causality + interface)**

```python
# tests/test_signals/test_ml_book.py
import numpy as np
import pandas as pd

from src.signals.books.ct import CTBook
from src.signals.ml.book_ml import MLBook


class TestMLBook:
    def test_emits_valid_forecast_panel(self, fs):
        book = MLBook(base_book=CTBook(), model_name="elastic_net",
                      horizon=21, refit_freq=21, min_obs=150)
        scores = book.compute(fs)
        from src.signals.base import validate_forecast
        assert isinstance(scores, pd.DataFrame)
        validate_forecast(scores, book_name="ct_ml")  # must not raise

    def test_score_is_causal_under_future_corruption(self, fs):
        # Corrupting future returns must not change a past score (no lookahead).
        book = MLBook(base_book=CTBook(), model_name="elastic_net",
                      horizon=21, refit_freq=21, min_obs=150)
        s_full = book.compute(fs)
        mid = s_full.index[len(s_full) // 2]
        # Rerun with the panels truncated after `mid`; past scores must match.
        book2 = MLBook(base_book=CTBook(), model_name="elastic_net",
                       horizon=21, refit_freq=21, min_obs=150, score_end=mid)
        s_trunc = book2.compute(fs)
        common = s_full.loc[:mid].index.intersection(s_trunc.index)
        pd.testing.assert_frame_equal(
            s_full.loc[common].iloc[:-21], s_trunc.loc[common].iloc[:-21])
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_signals/test_ml_book.py -v`
Expected: FAIL — module missing.

- [ ] **Step 3: Implement `MLBook`**

```python
# src/signals/ml/book_ml.py
"""MLBook: expanding-window production scoring for a per-book ML model.

Wraps a BaseBook's compute_panels() and a FROZEN model_name in a monthly-refit
expanding-window loop (mirrors signal_weight_opt.rolling_signal_weights). At each
refit date the model is refit on data <= cutoff (purged by horizon); scores
between refits use the last fitted model. Output is the (dates × assets) [-1,+1]
panel consumed by pipeline_v4 via book_scores_override."""
from __future__ import annotations

import pandas as pd

from src.signals.base import BaseBook
from src.signals.ml.pipeline import MLBookPipeline


class MLBook(BaseBook):
    """Per-book ML score with causal expanding-window refit."""

    name: str = "ml"

    def __init__(self, base_book: BaseBook, model_name: str, horizon: int,
                 refit_freq: int = 21, min_obs: int = 150,
                 score_end: str | None = None) -> None:
        self.base_book = base_book
        self.name = f"{base_book.name}_ml"
        self.model_name = model_name
        self.horizon = horizon
        self.refit_freq = refit_freq
        self.min_obs = min_obs
        self.score_end = score_end

    def compute(self, fs) -> pd.DataFrame:
        panels = self.base_book.compute_panels(fs)
        returns_panel = fs.log_returns_panel(horizon=1)
        ref = next(iter(panels.values()))
        dates = ref.index
        if self.score_end is not None:
            dates = dates[dates <= self.score_end]

        out = pd.DataFrame(index=dates, columns=ref.columns, dtype=float)
        pipe: MLBookPipeline | None = None
        # Refit on an expanding window every refit_freq days; first refit once
        # enough realized rows exist (min_obs + horizon).
        for i in range(0, len(dates), self.refit_freq):
            cutoff = dates[i]
            if i < self.min_obs + self.horizon:
                continue
            try:
                pipe = MLBookPipeline(model_name=self.model_name, horizon=self.horizon,
                                      min_obs=self.min_obs).fit(
                    {f: p.loc[:cutoff] for f, p in panels.items()},
                    returns_panel.loc[:cutoff], train_end=cutoff)
            except ValueError:
                continue
            # Score the block up to the next refit with this frozen model.
            block_end = dates[min(i + self.refit_freq, len(dates)) - 1]
            block = {f: p.loc[:block_end] for f, p in panels.items()}
            scores = pipe.predict(block)
            seg = scores.loc[cutoff:block_end]
            out.loc[seg.index] = seg
        return out.fillna(0.0).clip(-1.0, 1.0)
```

> The first `min_obs + horizon` rows have no model → 0.0 (neutral), which passes `validate_forecast` as long as later rows vary. This matches how `compute_rolling_book_ic_weights` seeds uniform weights before `min_obs`.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_signals/test_ml_book.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/signals/ml/book_ml.py tests/test_signals/test_ml_book.py
git commit -m "feat(ml): MLBook expanding-window production scoring (causal, BaseBook iface)"
```

---

## Task 9: Nested walk-forward harness (net-of-cost gate)

**Files:**
- Create: `src/validation/nested_wf.py`
- Test: `tests/test_validation/test_nested_wf.py`

The Phase-1 deliverable. Outer annual folds (reuse `walk_forward.DEFAULT_FOLDS`). Per fold: inner-select the model on the train window → fit frozen → produce ML scores over `[train_start, test_end]` → inject `{tf, ct_ml, fc}` via `book_scores_override` → `run_v4_pipeline(cost_model="empirical", cost_nav=10_000_000)` → filter OOS returns → net-of-cost Sharpe + OOS IC + equal-weight-baseline IC + BTC B&H.

- [ ] **Step 1: Write the failing test (structure + leakage)**

```python
# tests/test_validation/test_nested_wf.py
import pandas as pd

from src.validation.nested_wf import run_nested_wf, NestedWFResult


def test_nested_wf_runs_and_reports(monkeypatch, fs):
    # Use a tiny 1-fold setup over the synthetic `fs` window to keep it fast.
    folds = [("2022-01-01", "2022-09-30", "2022-10-01", "2022-12-31")]
    result = run_nested_wf(
        fs=fs, symbols=list(fs._symbols), book_name="ct",
        folds=folds, cost_model="flat", cost_nav=None, n_inner=2, min_obs=80)
    assert isinstance(result, NestedWFResult)
    assert len(result.fold_results) == 1
    fr = result.fold_results[0]
    # Each fold reports the four required net-of-cost / IC numbers.
    for key in ("oos_sharpe_net", "oos_ic_ml", "oos_ic_baseline", "btc_bh_sharpe"):
        assert key in fr
    assert result.n_folds_positive in (0, 1)


def test_train_window_excludes_test_dates(fs):
    # The model is fit with train_end = fold train_end; assert the harness never
    # passes test-window dates into the fit (guard against an off-by-one).
    folds = [("2022-01-01", "2022-09-30", "2022-10-01", "2022-12-31")]
    result = run_nested_wf(
        fs=fs, symbols=list(fs._symbols), book_name="ct",
        folds=folds, cost_model="flat", cost_nav=None, n_inner=2, min_obs=80)
    fr = result.fold_results[0]
    assert fr["last_train_date"] <= "2022-09-30"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_validation/test_nested_wf.py -v`
Expected: FAIL — module missing.

- [ ] **Step 3: Implement the harness**

```python
# src/validation/nested_wf.py
"""Nested walk-forward harness for per-book ML (spec §6, cost amendment).

Outer = annual folds (per-fold retrain, frozen for test). Inner = forward-chaining
model selection (OOS rank IC + turnover tiebreaker). Each outer fold is scored
NET-OF-COST by injecting the ML book score into the unchanged v4 pipeline via
book_scores_override and running with cost_model='empirical'. Reports per-fold:
net-of-cost OOS Sharpe, ML OOS IC, equal-weight-baseline OOS IC, BTC B&H Sharpe."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.data.features import FeatureStore
from src.portfolio.pipeline_v4 import run_v4_pipeline
from src.signals.books.ct import CTBook
from src.signals.books.fc import FCBook
from src.signals.books.tf import TFBook
from src.signals.ml.baseline import equal_weight_book_score
from src.signals.ml.pipeline import MLBookPipeline
from src.signals.ml.selection import select_model
from src.validation.ic_diagnostics import cross_sectional_ic, forward_returns
from src.validation.walk_forward import DEFAULT_FOLDS

_BOOK_CLASSES = {"tf": TFBook, "ct": CTBook, "fc": FCBook}
_BOOK_HORIZON = {"tf": 5, "ct": 21, "fc": 7}   # canonical (ic_estimator.py)


@dataclass
class NestedWFResult:
    book_name: str
    fold_results: list[dict]
    n_folds_positive: int
    mean_oos_sharpe_net: float
    beats_baseline_folds: int = 0
    config: dict = field(default_factory=dict)


def _sharpe_weekly(weekly: pd.Series) -> float:
    w = weekly.dropna()
    if len(w) < 3 or w.std() == 0:
        return 0.0
    return float(w.mean() / w.std() * math.sqrt(52))


def run_nested_wf(
    fs, symbols, book_name: str,
    folds: list[tuple[str, str, str, str]] | None = None,
    cost_model: str = "empirical",
    cost_nav: float | None = 10_000_000.0,
    participation_cap: float | None = 0.10,
    n_inner: int = 3,
    min_obs: int = 150,
    embargo_weeks: int = 2,
) -> NestedWFResult:
    folds = folds or DEFAULT_FOLDS
    horizon = _BOOK_HORIZON[book_name]
    base_book = _BOOK_CLASSES[book_name]()

    fold_results: list[dict] = []
    for (tr_start, tr_end, te_start, te_end) in folds:
        # Per-fold FeatureStore truncated to test_end — the pipeline and the ML
        # model never see data beyond the fold (matches walk_forward._run_single_fold).
        fold_fs = FeatureStore(fs.store, list(symbols), tr_start, te_end)
        panels = base_book.compute_panels(fold_fs)
        returns_panel = fold_fs.log_returns_panel(horizon=1)
        fwd = forward_returns(returns_panel, horizon)
        btc_rets = returns_panel["BTC"] if "BTC" in returns_panel.columns else None
        all_dates = panels[next(iter(panels))].index
        train_dates = all_dates[(all_dates >= tr_start) & (all_dates <= tr_end)]

        # Inner-loop model selection on the train window only.
        choice = select_model(panels, returns_panel, horizon, train_dates, n_inner=n_inner)
        # Fit the frozen model on the train window (purged by horizon + embargo).
        pipe = MLBookPipeline(model_name=choice["model_name"], horizon=horizon,
                              min_obs=min_obs, embargo=embargo_weeks * 7).fit(
            panels, returns_panel, train_end=tr_end)
        ml_scores = pipe.predict(panels)               # causal over [tr_start, te_end]

        # Build the override: ML for this book, default compute for the others.
        override = {}
        for name, cls in _BOOK_CLASSES.items():
            override[name] = ml_scores if name == book_name else cls().compute(fold_fs)

        result = run_v4_pipeline(
            fold_fs, symbols, enable_daily_mode=True, cost_model=cost_model,
            cost_nav=cost_nav, participation_cap=participation_cap,
            book_scores_override=override)
        daily = result.daily_returns.copy()
        daily.index = pd.to_datetime(daily.index)
        oos = daily[(daily.index >= pd.Timestamp(te_start)) & (daily.index <= pd.Timestamp(te_end))]
        weekly = oos.resample("W-FRI").sum()
        sharpe_net = _sharpe_weekly(weekly)

        te_dates = all_dates[(all_dates >= te_start) & (all_dates <= te_end)]
        ic_ml = cross_sectional_ic(ml_scores.loc[te_dates], fwd.loc[te_dates])
        base_scores = equal_weight_book_score(panels)
        ic_base = cross_sectional_ic(base_scores.loc[te_dates], fwd.loc[te_dates])

        btc_sharpe = 0.0
        if btc_rets is not None:
            bt = btc_rets.copy(); bt.index = pd.to_datetime(bt.index)
            bt_oos = bt[(bt.index >= pd.Timestamp(te_start)) & (bt.index <= pd.Timestamp(te_end))]
            btc_sharpe = _sharpe_weekly(bt_oos.resample("W-FRI").sum())

        fold_results.append({
            "test_period": f"{te_start}..{te_end}",
            "model_name": choice["model_name"],
            "last_train_date": pipe.last_train_date_,
            "oos_sharpe_net": sharpe_net,
            "oos_ic_ml": float(ic_ml.mean()) if len(ic_ml) else float("nan"),
            "oos_ic_baseline": float(ic_base.mean()) if len(ic_base) else float("nan"),
            "btc_bh_sharpe": btc_sharpe,
        })

    n_pos = sum(1 for f in fold_results if f["oos_sharpe_net"] > 0)
    beats_base = sum(1 for f in fold_results
                     if f["oos_ic_ml"] > f["oos_ic_baseline"])
    mean_sharpe = float(np.mean([f["oos_sharpe_net"] for f in fold_results]))
    return NestedWFResult(
        book_name=book_name, fold_results=fold_results,
        n_folds_positive=n_pos, mean_oos_sharpe_net=mean_sharpe,
        beats_baseline_folds=beats_base,
        config={"cost_model": cost_model, "cost_nav": cost_nav,
                "participation_cap": participation_cap, "horizon": horizon,
                "embargo_weeks": embargo_weeks})
```

> **Fold count & the "≥3/4" gate (reconcile with spec §6/§8).** `DEFAULT_FOLDS` ships **3** folds (test 2022/2023/2024); **2025 is reserved as the holdout (Rule 7) and is NOT a fold here.** The spec's "≥3/4 folds" assumes the 4-fold (2022–2025) layout. With 3 folds, apply the gate as **positive in ≥⌈0.75 × n_folds⌉** (= 3 of 3 here) and the per-book floor as **ML IC > baseline IC in ≥⌈0.75 × n_folds⌉**. Adding a 2025 fold to reach a true 4-fold ≥3/4 requires an explicit holdout-release decision (spec Rule 7) and is out of scope for this plan. `run_nested_wf` reports raw counts (`n_folds_positive`, `beats_baseline_folds`); the gate fraction is applied by the reader, not hard-coded, so the holdout decision stays explicit.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_validation/test_nested_wf.py -v`
Expected: PASS (synthetic `fs`, flat cost, 1 fold).

- [ ] **Step 5: Run the leakage-audit suite to confirm no new lookahead**

Run: `uv run pytest tests/test_validation -k "leak or causal" -q`
Expected: PASS — the harness only ever fits with `train_end = fold train_end`.

- [ ] **Step 6: Commit**

```bash
git add src/validation/nested_wf.py tests/test_validation/test_nested_wf.py
git commit -m "feat(validation): nested walk-forward harness — net-of-cost per-book ML gate"
```

---

## Task 10: CT end-to-end run script + honest comparison artifact

**Files:**
- Create: `scripts/run_ct_ml_phase1.py`
- (No new test — this runs the harness on real data and records results.)

This produces the Phase-1 CT result: per-fold net-of-cost OOS Sharpe, ML OOS IC vs equal-weight baseline IC, vs BTC B&H, with the current hand-built CT book's OOS IC printed as a *hindsight-advantaged reference* (not a gate).

- [ ] **Step 1: Write the run script**

```python
# scripts/run_ct_ml_phase1.py
"""Run the CT per-book ML Phase-1 nested walk-forward on real data.

Honest framing: this REPORTS the per-fold distribution. It does not assert a
target Sharpe. Records net-of-cost OOS Sharpe, ML OOS IC vs equal-weight
baseline IC, vs BTC B&H, plus the hindsight-advantaged current-book IC."""
import json

import pandas as pd

from src.data.features import FeatureStore
from src.data.store import DataStore
from src.signals.books.ct import CTBook
from src.validation.ic_diagnostics import cross_sectional_ic, forward_returns
from src.validation.nested_wf import run_nested_wf

DB = "data/prism.db"
SYMBOLS = ["BTC", "ETH", "SOL", "AVAX", "LINK", "XRP", "DOT", "DOGE", "LTC", "ADA",
           "BCH", "UNI", "NEAR", "RUNE", "ICP", "AAVE", "FIL", "INJ"]


def main() -> None:
    store = DataStore(DB)
    fs = FeatureStore(store, SYMBOLS, "2020-01-01", "2025-12-31")
    result = run_nested_wf(
        fs=fs, symbols=SYMBOLS, book_name="ct",
        cost_model="empirical", cost_nav=10_000_000.0, participation_cap=0.10)

    # Hindsight-advantaged reference: current hand-built CT book OOS IC per fold.
    fwd = forward_returns(fs.log_returns_panel(horizon=1), 21)
    cur = CTBook().compute(fs)
    for fr in result.fold_results:
        te = fr["test_period"].split("..")
        idx = cur.index[(cur.index >= te[0]) & (cur.index <= te[1])]
        ic = cross_sectional_ic(cur.loc[idx], fwd.loc[idx])
        fr["current_book_ic_hindsight"] = float(ic.mean()) if len(ic) else float("nan")

    print(json.dumps({
        "book": "ct",
        "n_folds_positive_net_of_cost": result.n_folds_positive,
        "mean_oos_sharpe_net": result.mean_oos_sharpe_net,
        "beats_baseline_folds": result.beats_baseline_folds,
        "folds": result.fold_results,
    }, indent=2, default=float))
    store.close()


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run it (records the honest result; no assertion)**

Run: `uv run python scripts/run_ct_ml_phase1.py`
Expected: prints a JSON report with 3 fold rows. **Interpretation per the amendment:** CT clears its floor only if `oos_ic_ml > oos_ic_baseline` in ≥3/4 folds AND `n_folds_positive_net_of_cost >= 3` of the folds run. Record the numbers in `docs/presentation/` and the wiki; do not tune anything to improve them (Rule 6/9). If CT fails the floor, it falls back to the equal-weight de-contaminated book (`equal_weight_book_score`), flagged for redesign — never the contaminated original.

- [ ] **Step 3: Commit the script**

```bash
git add scripts/run_ct_ml_phase1.py
git commit -m "feat(ml): CT Phase-1 nested-WF run script + honest comparison artifact"
```

---

## Task 11: Generalize to TF and FC

**Files:**
- Modify: `src/signals/books/fc.py` (add `compute_panels`, output bit-exact — same pattern as Task 1)
- **TF: no change** — `TFBook.compute_panels` already exists (`tf.py:89`, byte-for-byte identical output, already consumed by `signal_weight_opt`; verified green in the baseline `test_signal_weight_opt.py`). Do **not** touch `tf.py`.
- Test: `tests/test_signals/test_fc_compute_panels.py` (+ a light TF sanity check)

The harness is book-agnostic (it keys off `_BOOK_CLASSES` / `_BOOK_HORIZON`). CT got `compute_panels` in Task 1, TF already has it — only **FC** needs it added here.

- [ ] **Step 1: Write the FC `compute_panels` test (the TDD driver) + a TF sanity check**

The FC test drives red→green (FC has no `compute_panels` yet). The TF test is a *sanity check only* — TF's method already exists, so it passes immediately. Assert: all prior-weight keys present, shared index/columns, and (FC only) `compute()` bit-exact vs `tanh(weighted_composite(compute_panels)/2).clip(-1,1)`.

```python
# tests/test_signals/test_tf_compute_panels.py
import numpy as np
import pandas as pd
from src.signals.books.tf import TFBook, TF_PRIOR_WEIGHTS
from src.signals.signal_processing import weighted_composite

class TestTFComputePanelsSanity:
    # TF.compute_panels already exists (tf.py:89); these just confirm it.
    def test_compute_panels_returns_all_prior_weight_keys(self, fs):
        panels = TFBook().compute_panels(fs)
        for name in TF_PRIOR_WEIGHTS:
            assert name in panels

    def test_compute_runs_and_is_shaped(self, fs):
        # TF applies multiplicative scalers (_apply_tf_scalers) between
        # weighted_composite and tanh, so compute() is NOT a plain re-derivation
        # of compute_panels — just assert it produces a valid panel.
        out = TFBook().compute(fs)
        assert out.shape[1] == len(fs._symbols)
```

```python
# tests/test_signals/test_fc_compute_panels.py
import numpy as np
import pandas as pd
from src.signals.books.fc import FCBook, FC_PRIOR_WEIGHTS
from src.signals.signal_processing import weighted_composite

class TestFCBuildPanels:
    def test_compute_panels_returns_all_prior_weight_keys(self, fs):
        panels = FCBook().compute_panels(fs)
        for name in FC_PRIOR_WEIGHTS:
            assert name in panels, f"missing panel {name}"

    def test_panels_share_index_and_columns(self, fs):
        panels = FCBook().compute_panels(fs)
        ref = next(iter(panels.values()))
        for name, p in panels.items():
            assert list(p.columns) == list(ref.columns), name
            assert p.index.equals(ref.index), name

    def test_compute_is_bit_exact_after_refactor(self, fs):
        # FC has no multiplicative scalers — same derivation golden as CT.
        book = FCBook()
        out = book.compute(fs)
        panels = book.compute_panels(fs)
        expected = np.tanh(weighted_composite(panels, FC_PRIOR_WEIGHTS) / 2).clip(-1.0, 1.0)
        pd.testing.assert_frame_equal(out, expected)
```

> **Important TF caveat (read `tf.py` first):** TF inserts `_apply_tf_scalers(composite, fs, symbols)` between `weighted_composite` and `tanh` (per the architecture map). For TF, `compute_panels` returns only the additive feature panels; the scalers stay inside `compute()`. The bit-exact golden for TF compares full `compute()` output before/after the refactor (snapshot the current output to a fixture, then assert equality) rather than re-deriving from `compute_panels`. FC has no scalers and uses the CT-style derivation golden.

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_signals/test_tf_compute_panels.py tests/test_signals/test_fc_compute_panels.py -v`
Expected: FC tests FAIL (`compute_panels` not defined on FC); TF sanity tests PASS (method already exists).

- [ ] **Step 3: Add `compute_panels` to `fc.py`** (TF already has it — do not touch `tf.py`)

Apply the Task-1 pattern to FC only: move the per-signal panel construction (through the `panels = {fname: pd.DataFrame(...) ...}` step) into `compute_panels(self, fs) -> dict[str, pd.DataFrame]` returning the `panels` dict; `compute()` then calls it → `weighted_composite(panels, FC_PRIOR_WEIGHTS)` → `tanh` → clip → `validate_forecast`. FC has no scalers, so the derivation golden holds.

- [ ] **Step 4: Run tests to verify they pass + full signal regression**

Run: `uv run pytest tests/test_signals -q`
Expected: PASS — all books' `compute()` outputs unchanged.

- [ ] **Step 5: Run TF and FC nested-WF (clone the CT script)**

Create `scripts/run_tf_ml_phase1.py` and `scripts/run_fc_ml_phase1.py` by changing `book_name="ct"` → `"tf"` / `"fc"` in `scripts/run_ct_ml_phase1.py` (and the hindsight book + horizon: TF h=5, FC h=7). Run both; record per-fold results. Each book is judged on its own floor (spec §8) — a book failing falls back to its equal-weight de-contaminated panel.

- [ ] **Step 6: Commit**

```bash
git add src/signals/books/fc.py \
        tests/test_signals/test_tf_compute_panels.py tests/test_signals/test_fc_compute_panels.py \
        scripts/run_tf_ml_phase1.py scripts/run_fc_ml_phase1.py
git commit -m "feat(ml): generalize per-book ML harness to TF and FC (compute_panels + run scripts)"
```

---

## Done criteria (Phase 1)

- `src/signals/ml/` + `src/validation/nested_wf.py` exist, all unit tests green, leakage tests green.
- All three books expose `compute_panels` with bit-exact `compute()` (golden regression unaffected).
- The nested-WF harness produces, per book, a net-of-cost OOS table: per-fold Sharpe, ML IC vs equal-weight-baseline IC, vs BTC B&H, with the hindsight current-book IC as a labeled reference.
- The CT / TF / FC results are recorded honestly (no tuning to improve them). Floor decision per book per spec §8; failing books fall back to equal-weight de-contaminated, flagged for redesign.

**Out of scope (separate later plans):** Phase 2 (378-pool feature families, admitted by family as causal net-of-cost OOS increments) and Phase 3 (GBT for books that cleared the floor linearly).
