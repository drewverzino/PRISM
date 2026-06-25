# HMM Robustness Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make `RegimeHMM` the project's most robust model by replacing MLE with MAP estimation (priors that prevent the singular-covariance collapse) plus a sticky transition prior, and add a robustness scorecard as the acceptance bar.

**Architecture:** `hmmlearn`'s `GaussianHMM` already supports MAP priors. We thread `covars_prior`/`covars_weight` (Inverse-Gamma/NIW-style emission regularization), a sticky `transmat_prior` (Dirichlet with boosted diagonal), and `means_prior`/`means_weight` through `RegimeHMM` into every `_fit_single` fit. We add a `regime_scorecard()` diagnostic and wire the robust defaults into the pipeline. The 5-feature design, rolling window, monthly refit, state labeling, and the blender/templates interface are unchanged.

**Tech Stack:** Python, `hmmlearn` (`GaussianHMM`), NumPy/pandas, pytest. Workstream 1 of `docs/superpowers/specs/2026-06-24-regime-aware-ic-optimization-design.md`.

---

## Background the engineer needs

- `src/regime/hmm.py` is the only file with the model. `RegimeHMM.fit_predict()` loops over monthly refit dates; each refit calls `_fit_single(X)`, which runs `n_restarts` random-init `GaussianHMM` fits plus one warm-start, keeps the best log-likelihood, labels states via `_label_states_by_means`, and saves params for the next warm-start.
- **The bug:** EM/MLE on short windows where the stress regime is rare drives an emission covariance toward singular; `_post_refit_sanity_checks` then sees min state occupancy < 5% and *rejects* the refit (`"retaining previous model"`). Earlier this session a single backtest logged this **~33 times** — the model is silently running on stale parameters.
- **The fix:** `GaussianHMM` accepts `covars_prior`, `covars_weight`, `means_prior`, `means_weight`, `transmat_prior`, `startprob_prior`. With these set, `hmmlearn`'s M-step does **MAP**, not MLE: the diag covariance update becomes `(covars_prior + Σsq) / (covars_weight + denom)`, which is bounded *away from zero* — the collapse can't happen. `transmat_prior` adds Dirichlet pseudo-counts: a diagonal-boosted prior makes self-transitions sticky.
- `hmmlearn` already initializes means with k-means++ (sklearn `KMeans` default) when `init_params` contains `"m"`, so no separate init change is needed.
- Tests: mirror `tests/` (e.g. `tests/test_regime/`). Use `uv run pytest`. Prefer small synthetic arrays for unit tests; mark real-data fits `@pytest.mark.slow` (they fit HMMs and are seconds-scale).

## File structure

| File | Responsibility | Change |
|---|---|---|
| `src/regime/hmm.py` | `RegimeHMM` params + MAP priors threaded into `_fit_single`; new `regime_scorecard()` | modify |
| `tests/test_regime/test_hmm_robustness.py` | Unit + integration tests for priors, stickiness, scorecard, crisis alignment | create |
| `src/portfolio/pipeline_v4.py` | Construct `RegimeHMM(...)` with robust defaults at the call site (~line 719) | modify |

---

### Task 1: Add MAP prior parameters to `RegimeHMM.__init__`

**Files:**
- Modify: `src/regime/hmm.py` (`RegimeHMM.__init__`, lines 179-196)
- Test: `tests/test_regime/test_hmm_robustness.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_regime/test_hmm_robustness.py
import numpy as np
import pandas as pd
import pytest
from src.regime.hmm import RegimeHMM


def test_regimehmm_stores_prior_params():
    m = RegimeHMM(
        covars_prior=0.5, covars_weight=2.0,
        means_prior=0.0, means_weight=1e-3,
        sticky_kappa=10.0,
    )
    assert m.covars_prior == 0.5
    assert m.covars_weight == 2.0
    assert m.means_prior == 0.0
    assert m.means_weight == 1e-3
    assert m.sticky_kappa == 10.0


def test_regimehmm_prior_defaults_are_robust():
    # Defaults must be MAP-on (non-trivial regularization), not MLE.
    m = RegimeHMM()
    assert m.covars_prior > 0.0
    assert m.covars_weight >= 1.0
    assert m.sticky_kappa > 0.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_regime/test_hmm_robustness.py -k prior -v`
Expected: FAIL — `TypeError: __init__() got an unexpected keyword argument 'covars_prior'`

- [ ] **Step 3: Add the parameters**

In `src/regime/hmm.py`, change the `__init__` signature and body to add the prior params (keep all existing params):

```python
    def __init__(
        self,
        n_states: int = 3,
        n_restarts: int = 20,
        n_restarts_subsequent: int | None = None,
        window_days: int = 504,
        refit_freq: int = 21,
        thin_factor: int = 5,
        n_iter: int = 1000,
        # --- MAP priors (robustness): defaults turn MAP on. ---
        covars_prior: float = 0.5,    # Inverse-Gamma scale; floors emission variance > 0
        covars_weight: float = 2.0,   # prior strength on covariance
        means_prior: float = 0.0,     # standardized features -> 0 mean prior
        means_weight: float = 1e-3,   # weak prior on means (don't over-shrink)
        sticky_kappa: float = 10.0,   # extra Dirichlet pseudo-counts on self-transitions
    ) -> None:
        self.n_states = n_states
        self.n_restarts = n_restarts
        self.n_restarts_subsequent = n_restarts_subsequent if n_restarts_subsequent is not None else n_restarts
        self.window_days = window_days
        self.refit_freq = refit_freq
        self.thin_factor = thin_factor
        self.n_iter = n_iter
        self.covars_prior = covars_prior
        self.covars_weight = covars_weight
        self.means_prior = means_prior
        self.means_weight = means_weight
        self.sticky_kappa = sticky_kappa
        self._last_params: dict | None = None
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_regime/test_hmm_robustness.py -k prior -v`
Expected: PASS (both tests)

- [ ] **Step 5: Commit**

```bash
git add src/regime/hmm.py tests/test_regime/test_hmm_robustness.py
git commit -m "feat(regime): add MAP prior params to RegimeHMM"
```

---

### Task 2: Build the sticky transition prior matrix

**Files:**
- Modify: `src/regime/hmm.py` (add `_sticky_transmat_prior` helper)
- Test: `tests/test_regime/test_hmm_robustness.py`

- [ ] **Step 1: Write the failing test**

```python
def test_sticky_transmat_prior_shape_and_diagonal():
    m = RegimeHMM(n_states=3, sticky_kappa=10.0)
    prior = m._sticky_transmat_prior()
    assert prior.shape == (3, 3)
    # Off-diagonal pseudo-counts are 1.0; diagonal is 1 + kappa.
    assert np.allclose(np.diag(prior), 1.0 + 10.0)
    off = prior[~np.eye(3, dtype=bool)]
    assert np.allclose(off, 1.0)


def test_sticky_kappa_zero_is_uniform_prior():
    m = RegimeHMM(n_states=3, sticky_kappa=0.0)
    prior = m._sticky_transmat_prior()
    assert np.allclose(prior, 1.0)  # uniform Dirichlet == hmmlearn default
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_regime/test_hmm_robustness.py -k sticky -v`
Expected: FAIL — `AttributeError: 'RegimeHMM' object has no attribute '_sticky_transmat_prior'`

- [ ] **Step 3: Add the helper**

In `src/regime/hmm.py`, add this method to `RegimeHMM` (place after `__init__`):

```python
    def _sticky_transmat_prior(self) -> np.ndarray:
        """Dirichlet prior for the transition matrix with sticky self-transitions.

        hmmlearn's M-step uses (transmat_prior - 1) as pseudo-counts. A uniform
        prior of 1.0 adds nothing; boosting the diagonal by ``sticky_kappa`` adds
        self-transition pseudo-counts so regimes persist and the rare state is not
        starved by rapid switching.
        """
        prior = np.ones((self.n_states, self.n_states), dtype=float)
        prior += self.sticky_kappa * np.eye(self.n_states)
        return prior
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_regime/test_hmm_robustness.py -k sticky -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/regime/hmm.py tests/test_regime/test_hmm_robustness.py
git commit -m "feat(regime): sticky transition prior helper"
```

---

### Task 3: Thread the priors into every `GaussianHMM` fit

**Files:**
- Modify: `src/regime/hmm.py` (`_fit_single`, lines 350-392 — both the random-restart and warm-start `GaussianHMM(...)` constructions)
- Test: `tests/test_regime/test_hmm_robustness.py`

- [ ] **Step 1: Write the failing test**

This is the core robustness test: data engineered so one state is near-constant (MLE drives its diag covariance toward 0). With the prior, the fitted covariances must stay bounded above a floor.

```python
def _degenerate_dataset(seed=0):
    """3 'regimes' where regime 2 is near-constant -> MLE wants ~0 covariance."""
    rng = np.random.default_rng(seed)
    a = rng.normal(0.0, 1.0, size=(200, 5))
    b = rng.normal(3.0, 1.0, size=(200, 5))
    c = rng.normal(-3.0, 1e-4, size=(15, 5))   # rare + near-constant
    X = np.vstack([a, b, c])
    return X


def test_priors_prevent_singular_covariance():
    m = RegimeHMM(n_states=3, n_restarts=5, covars_prior=0.5, covars_weight=2.0)
    X = m._standardize(_degenerate_dataset())
    model = m._fit_single(X, feature_names=None)
    assert model is not None
    diag = np.array([np.diag(model.covars_[i]) for i in range(model.n_components)])
    # No emission variance collapses toward zero under the prior.
    assert diag.min() > 1e-3, f"covariance collapsed: min diag {diag.min()}"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_regime/test_hmm_robustness.py -k singular -v`
Expected: FAIL — without the prior wired in, the near-constant state's diag covariance collapses below `1e-3` (or the fit returns a degenerate model).

- [ ] **Step 3: Wire the priors into both fits**

In `src/regime/hmm.py` `_fit_single`, update the **random-restart** `GaussianHMM(...)` (currently lines 351-357):

```python
            model = GaussianHMM(
                n_components=self.n_states,
                covariance_type="diag",
                n_iter=self.n_iter,
                random_state=seed,
                tol=1e-4,
                covars_prior=self.covars_prior,
                covars_weight=self.covars_weight,
                means_prior=self.means_prior,
                means_weight=self.means_weight,
                transmat_prior=self._sticky_transmat_prior(),
            )
```

And update the **warm-start** `GaussianHMM(...)` (currently lines 372-379) the same way:

```python
                model_w = GaussianHMM(
                    n_components=self.n_states,
                    covariance_type="diag",
                    n_iter=self.n_iter,
                    init_params="",
                    tol=1e-4,
                    covars_prior=self.covars_prior,
                    covars_weight=self.covars_weight,
                    means_prior=self.means_prior,
                    means_weight=self.means_weight,
                    transmat_prior=self._sticky_transmat_prior(),
                )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_regime/test_hmm_robustness.py -k singular -v`
Expected: PASS — `model.covars_` diag stays above `1e-3`.

- [ ] **Step 5: Commit**

```bash
git add src/regime/hmm.py tests/test_regime/test_hmm_robustness.py
git commit -m "feat(regime): MAP estimation via emission + sticky transition priors"
```

---

### Task 4: Stickiness reduces spurious state flips

**Files:**
- Test: `tests/test_regime/test_hmm_robustness.py` (no src change — validates Task 3's prior behavior)

- [ ] **Step 1: Write the failing-then-passing test**

```python
def _two_regime_sequence(seed=1):
    """Two well-separated regimes in long contiguous blocks (should rarely flip)."""
    rng = np.random.default_rng(seed)
    blocks = []
    for _ in range(6):
        blocks.append(rng.normal(0.0, 0.5, size=(60, 5)))
        blocks.append(rng.normal(4.0, 0.5, size=(60, 5)))
    return np.vstack(blocks)


def _flip_count(model, X):
    s = model.predict(X)
    return int(np.sum(s[1:] != s[:-1]))


def test_stickiness_reduces_flips():
    X = RegimeHMM._standardize(_two_regime_sequence())
    loose = RegimeHMM(n_states=3, n_restarts=8, sticky_kappa=0.0)._fit_single(X, None)
    sticky = RegimeHMM(n_states=3, n_restarts=8, sticky_kappa=25.0)._fit_single(X, None)
    assert loose is not None and sticky is not None
    assert _flip_count(sticky, X) <= _flip_count(loose, X)
```

- [ ] **Step 2: Run test**

Run: `uv run pytest tests/test_regime/test_hmm_robustness.py -k flips -v`
Expected: PASS (Task 3 already wired stickiness; this locks the behavior). If it fails because both flip-counts are equal at 0, raise the noise std in `_two_regime_sequence` to `1.5` so the loose model flips more.

- [ ] **Step 3: Commit**

```bash
git add tests/test_regime/test_hmm_robustness.py
git commit -m "test(regime): stickiness reduces spurious regime flips"
```

---

### Task 5: Robustness scorecard

**Files:**
- Modify: `src/regime/hmm.py` (add module-level `regime_scorecard()`)
- Test: `tests/test_regime/test_hmm_robustness.py`

- [ ] **Step 1: Write the failing test**

```python
from src.regime.hmm import regime_scorecard


def test_regime_scorecard_metrics():
    # states with a known flip count and occupancy
    idx = pd.date_range("2022-01-01", periods=10, freq="D").astype(str)
    states = pd.Series([0, 0, 0, 1, 1, 2, 2, 2, 0, 0], index=idx, dtype="Int64")
    card = regime_scorecard(states, n_states=3, crisis_windows=[("2022-01-06", "2022-01-08")])
    assert card["flip_count"] == 3            # 0->1, 1->2, 2->0
    assert card["flip_rate"] == 3 / 9
    assert card["min_occupancy"] == pytest.approx(2 / 10)  # state 1 appears twice
    # stress (state 2) is present in the crisis window -> aligned
    assert card["crisis_alignment"]["2022-01-06:2022-01-08"] is True
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_regime/test_hmm_robustness.py -k scorecard -v`
Expected: FAIL — `ImportError: cannot import name 'regime_scorecard'`

- [ ] **Step 3: Implement `regime_scorecard`**

Add to `src/regime/hmm.py` (module level, after the class):

```python
def regime_scorecard(
    states: pd.Series,
    n_states: int = 3,
    crisis_windows: list[tuple[str, str]] | None = None,
    stress_state: int = 2,
) -> dict:
    """Robustness diagnostics for a fitted regime sequence.

    Returns a dict with:
      flip_count       — number of state changes between consecutive non-NaN days
      flip_rate        — flip_count / (#transitions)
      min_occupancy    — smallest fraction of days held by any state
      occupancy        — per-state occupancy fractions
      crisis_alignment — {"start:end": bool} whether STRESS appears in each window
    """
    s = states.dropna().astype(int)
    arr = s.to_numpy()
    flip_count = int(np.sum(arr[1:] != arr[:-1])) if len(arr) > 1 else 0
    flip_rate = flip_count / max(len(arr) - 1, 1)
    counts = np.bincount(arr, minlength=n_states)
    occupancy = counts / max(len(arr), 1)
    crisis = {}
    for start, end in (crisis_windows or []):
        window = s.loc[(s.index >= start) & (s.index <= end)]
        crisis[f"{start}:{end}"] = bool((window == stress_state).any())
    return {
        "flip_count": flip_count,
        "flip_rate": flip_rate,
        "min_occupancy": float(occupancy.min()),
        "occupancy": occupancy.tolist(),
        "crisis_alignment": crisis,
    }
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_regime/test_hmm_robustness.py -k scorecard -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/regime/hmm.py tests/test_regime/test_hmm_robustness.py
git commit -m "feat(regime): robustness scorecard diagnostics"
```

---

### Task 6: Integration — zero degenerate refits + crisis alignment on real data

**Files:**
- Test: `tests/test_regime/test_hmm_robustness.py` (slow integration test)

- [ ] **Step 1: Write the integration test**

This is the acceptance bar from the spec. It fits the real rolling HMM and asserts the degeneracy is gone and stress aligns with a known crisis. Capture the `"sanity FAIL"` warning count via `caplog`.

```python
@pytest.mark.slow
def test_real_hmm_zero_degenerate_refits(caplog):
    import logging
    from src.config import DB_PATH, DEFAULT_SYMBOLS
    from src.data.store import DataStore
    from src.data.features import FeatureStore
    from src.regime.hmm import build_hmm_features, RegimeHMM, regime_scorecard

    store = DataStore(DB_PATH)
    fs = FeatureStore(store=store, symbols=DEFAULT_SYMBOLS, start="2019-11-01", end="2026-06-13")
    feats = build_hmm_features(fs)
    with caplog.at_level(logging.WARNING, logger="src.regime.hmm"):
        states, _post, _trans = RegimeHMM().fit_predict(feats)
    store.close()

    degenerate = sum("sanity FAIL" in r.message for r in caplog.records)
    assert degenerate == 0, f"{degenerate} degenerate refits (target 0)"

    card = regime_scorecard(
        states, crisis_windows=[("2022-05-09", "2022-05-20"),   # LUNA
                                ("2022-11-08", "2022-11-21")],  # FTX
    )
    assert card["min_occupancy"] > 0.02
    assert any(card["crisis_alignment"].values()), "stress never lit up in a known crisis"
```

- [ ] **Step 2: Run the integration test**

Run: `uv run pytest tests/test_regime/test_hmm_robustness.py -k degenerate -v -s`
Expected: PASS — zero degenerate refits and stress aligned with at least one crisis. If `degenerate > 0`, increase `covars_prior` (e.g. 0.5 → 1.0) and/or `covars_weight` (2.0 → 4.0) in the defaults (Task 1) and re-run; if stress never lights up, lower `sticky_kappa` (10 → 5) so the stress state isn't over-smoothed away.

- [ ] **Step 3: Commit**

```bash
git add tests/test_regime/test_hmm_robustness.py
git commit -m "test(regime): real-data zero-degenerate-refit + crisis alignment gate"
```

---

### Task 7: Wire robust defaults into the pipeline

**Files:**
- Modify: `src/portfolio/pipeline_v4.py` (the `RegimeHMM(...)` construction, ~line 719)

- [ ] **Step 1: Update the call site**

The pipeline currently builds `RegimeHMM(n_restarts=5, n_restarts_subsequent=2, n_iter=500)`. The robust defaults now live in `RegimeHMM.__init__`, so simplify to use them and a healthy restart budget:

```python
            _, hmm_post, hmm_trans = RegimeHMM(n_restarts=20, n_restarts_subsequent=8).fit_predict(features)
```

(Leave the surrounding `rule_states` / `RegimeBlender().blend_v4(...)` lines unchanged — the interface is identical.)

- [ ] **Step 2: Smoke-test the pipeline still runs and is no longer degenerate**

Run:
```bash
uv run python - <<'PY'
import warnings, logging; warnings.filterwarnings("ignore")
from io import StringIO
buf = StringIO(); h = logging.StreamHandler(buf)
logging.getLogger("src.regime.hmm").addHandler(h); logging.getLogger("src.regime.hmm").setLevel(logging.WARNING)
from src.config import DB_PATH, DEFAULT_SYMBOLS
from src.data.store import DataStore; from src.data.features import FeatureStore
from src.portfolio.pipeline_v4 import run_v4_pipeline, _compute_books_parallel
fs = FeatureStore(store=DataStore(DB_PATH), symbols=DEFAULT_SYMBOLS, start="2019-11-01", end="2026-06-13")
bs = _compute_books_parallel(fs)
res = run_v4_pipeline(fs, DEFAULT_SYMBOLS, book_scores_override=bs, base_vol_target=0.26,
    regime_conditional_cusum={"trending":0.06,"choppy":0.06,"stress":0.08},
    max_rebal_interval_days=14, enable_cusum_gating=True, enable_daily_mode=True, enable_risk_manager=False)
from src.validation.cpcv import _annualized_sharpe
print("Sharpe:", round(float(_annualized_sharpe(res.weekly_returns.dropna().values)),3))
print("degenerate refits:", buf.getvalue().count("sanity FAIL"))
PY
```
Expected: prints a Sharpe (near ~0.85, may shift slightly with the more stable regimes) and **`degenerate refits: 0`**.

- [ ] **Step 3: Commit**

```bash
git add src/portfolio/pipeline_v4.py
git commit -m "feat(pipeline): use robust MAP RegimeHMM defaults"
```

---

## Self-review

**Spec coverage (WS1 of the design doc):** MAP estimation via NIW-style emission prior → Tasks 1,3. Sticky Dirichlet transition prior → Tasks 2,3,4. More restarts → Task 7. k-means++ init → already `hmmlearn` default (noted in Background). Occupancy floor backstop → retained (`_post_refit_sanity_checks` unchanged). Robustness scorecard (zero degenerate refits, flip rate, crisis alignment, occupancy) → Tasks 5,6. ✓ All WS1 requirements map to a task.

**Placeholder scan:** none — every code/test step shows complete code and exact commands.

**Type consistency:** `regime_scorecard(states, n_states, crisis_windows, stress_state)` defined in Task 5, used identically in Tasks 5 and 6. `_sticky_transmat_prior()` defined Task 2, used Task 3. New `__init__` params (`covars_prior`, `covars_weight`, `means_prior`, `means_weight`, `sticky_kappa`) defined Task 1, used Tasks 2,3. Consistent. ✓

**Note:** This plan is WS1 only. WS0 (data extension), WS2 (within-book weights), and WS3 (C3) get their own plans, written in that order once the robust HMM is merged.
