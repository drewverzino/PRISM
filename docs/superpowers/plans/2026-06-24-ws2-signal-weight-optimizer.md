# WS2 — Within-book signal-weight optimizer (build + OOS evaluation)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Build a causal, prior-shrunk optimizer that learns within-book sub-signal weights to maximize out-of-sample rank-IC, and evaluate on the TF book whether learned weights beat the hand-set `TF_PRIOR_WEIGHTS` **out of sample** — without yet touching the live pipeline.

**Architecture:** New module `src/signals/signal_weight_opt.py`. A panel ridge regression of forward returns on the standardized sub-signal panels, refit on an expanding monthly window (causal: training rows only where the forward return is realized by the cutoff). Coefficients are clipped non-negative, normalized, then shrunk toward the prior weights. An evaluation function compares the OOS IC of the learned-weight composite vs the prior-weight composite. **No book or pipeline file is modified in this plan** — we only ship the wiring (WS2-plan-2) if this proves it helps OOS.

**Tech Stack:** Python, NumPy/pandas, scikit-learn `Ridge`, `scipy.stats.spearmanr`, pytest. WS2 of `docs/superpowers/specs/2026-06-24-regime-aware-ic-optimization-design.md`.

---

## Background the engineer needs
- A "book" (e.g. TF in `src/signals/books/tf.py`) builds a dict `panels = {feature_name: DataFrame(dates × symbols)}` of standardized sub-signals, then combines them with fixed weights: `composite = weighted_composite(panels, TF_PRIOR_WEIGHTS)` (`tf.py:265`). `TF_PRIOR_WEIGHTS` (`tf.py:51`) is `{feature_name: float}`.
- `weighted_composite(panels, weights)` (`src/signals/signal_processing.py:62`) is a NaN-aware weighted average: per (date,asset), `sum(w_f·z_f over non-NaN f) / sum(w_f over non-NaN f)`. Weights need not sum to 1.
- Forward return convention (matches `book_diagnostics.py:93`): `fwd = returns_panel.rolling(h).sum().shift(-h)` — the value at date `d` is the return realized over `(d, d+h]`. **Causality rule:** at a refit cutoff `t`, only train on dates `d` where `d+h ≤ t` (the label is realized and ≤ t).
- IC = `spearmanr` between the composite and the forward returns, pooled over (date,asset).
- Tests: `uv run pytest`. Create `tests/test_signals/test_signal_weight_opt.py` (create `tests/test_signals/` + `__init__.py` if absent — check sibling test dirs first).

## File structure
| File | Responsibility | Change |
|---|---|---|
| `src/signals/signal_weight_opt.py` | optimizer (`learn_signal_weights_at`, `rolling_signal_weights`) + evaluator (`evaluate_learned_weights`) | create |
| `tests/test_signals/test_signal_weight_opt.py` | unit + integration tests | create |

---

### Task 1: `learn_signal_weights_at` — single-cutoff weight learner

**Files:** Create `src/signals/signal_weight_opt.py`; Test `tests/test_signals/test_signal_weight_opt.py`

- [ ] **Step 1: Write the failing test** (a clearly-predictive signal must earn more weight than pure noise):
```python
import numpy as np
import pandas as pd
import pytest
from src.signals.signal_weight_opt import learn_signal_weights_at


def _toy(n_dates=400, n_assets=6, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2018-01-01", periods=n_dates, freq="D")
    cols = [f"A{i}" for i in range(n_assets)]
    good = pd.DataFrame(rng.normal(size=(n_dates, n_assets)), index=dates, columns=cols)
    noise = pd.DataFrame(rng.normal(size=(n_dates, n_assets)), index=dates, columns=cols)
    # forward 1d return is driven by `good` shifted: ret_{t+1} ~ 0.5*good_t + noise
    fwd_driver = 0.5 * good + rng.normal(scale=1.0, size=(n_dates, n_assets))
    returns = fwd_driver.shift(-1)  # so good_t predicts return over (t, t+1]
    panels = {"good": good, "noise": noise}
    prior = {"good": 1.0, "noise": 1.0}  # equal prior -> learner must tilt toward good
    return panels, returns, prior, dates


def test_learner_upweights_predictive_signal():
    panels, returns, prior, dates = _toy()
    w = learn_signal_weights_at(panels, returns, prior, cutoff=dates[-1],
                                ic_horizon=1, shrinkage_lambda=0.0, ridge_alpha=1.0)
    assert set(w) == {"good", "noise"}
    assert abs(sum(w.values()) - 1.0) < 1e-9          # normalized
    assert w["good"] > w["noise"]                      # predictive signal wins
    assert all(v >= 0 for v in w.values())             # non-negative


def test_learner_burn_in_returns_prior():
    panels, returns, prior, dates = _toy(n_dates=20)
    w = learn_signal_weights_at(panels, returns, prior, cutoff=dates[5],
                                ic_horizon=1, min_obs=500)   # not enough data
    # equal normalized prior
    assert w["good"] == pytest.approx(0.5)
    assert w["noise"] == pytest.approx(0.5)
```

- [ ] **Step 2: Run, confirm FAIL:** `uv run pytest tests/test_signals/test_signal_weight_opt.py -k learner -v` → `ImportError`.

- [ ] **Step 3: Implement** `src/signals/signal_weight_opt.py`:
```python
"""Causal within-book signal-weight optimizer (WS2).

Learns per-feature weights that maximize out-of-sample predictive content, via a
panel ridge regression of forward returns on the standardized sub-signal panels,
refit on an expanding monthly window. Coefficients are clipped non-negative,
normalized, and shrunk toward the hand-set prior weights (lambda=1 recovers the
prior). Negative coefficients -> weight 0: a signal cannot earn negative weight
(that would re-derive it); an anti-predictive signal is simply dropped.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge


def _normalize(vec: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    s = vec.sum()
    return vec / s if s > 0 else fallback


def learn_signal_weights_at(
    panels: dict[str, pd.DataFrame],
    returns_panel: pd.DataFrame,
    prior_weights: dict[str, float],
    cutoff,
    ic_horizon: int = 14,
    shrinkage_lambda: float = 0.3,
    ridge_alpha: float = 1.0,
    min_obs: int = 200,
) -> dict[str, float]:
    """Learn normalized, prior-shrunk feature weights using only data <= cutoff.

    Causality: trains on (date, asset) rows where the forward return over
    (date, date+ic_horizon] is realized by `cutoff` (i.e. date+ic_horizon <= cutoff).
    """
    feats = list(prior_weights.keys())
    prior_vec = np.array([prior_weights[f] for f in feats], dtype=float)
    prior_norm = _normalize(prior_vec, np.ones(len(feats)) / len(feats))

    ref = next(iter(panels.values()))
    dates = ref.index
    fwd = returns_panel.rolling(ic_horizon).sum().shift(-ic_horizon)

    # Causal cutoff on the LABEL: only dates whose forward window closes by `cutoff`.
    pos = dates.get_indexer([cutoff])
    cut_pos = int(pos[0]) if pos[0] != -1 else len(dates) - 1
    last_train_pos = cut_pos - ic_horizon
    if last_train_pos < 0:
        return dict(zip(feats, prior_norm))
    train_dates = dates[: last_train_pos + 1]

    # Stack to a long (date,asset) frame; complete cases only.
    cols = {f: panels[f].reindex(index=dates, columns=ref.columns).loc[train_dates].stack(dropna=False)
            for f in feats}
    long = pd.DataFrame(cols)
    long["__y__"] = fwd.reindex(index=dates, columns=ref.columns).loc[train_dates].stack(dropna=False)
    long = long.dropna()

    if len(long) < min_obs:
        return dict(zip(feats, prior_norm))

    X = long[feats].to_numpy()
    y = long["__y__"].to_numpy()
    mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-8
    Xs = (X - mu) / sd
    beta = Ridge(alpha=ridge_alpha, fit_intercept=True).fit(Xs, y).coef_

    w_learned = _normalize(np.clip(beta, 0.0, None), prior_norm)
    w = (1.0 - shrinkage_lambda) * w_learned + shrinkage_lambda * prior_norm
    w = _normalize(w, prior_norm)
    return dict(zip(feats, w))
```

- [ ] **Step 4: Run, confirm PASS:** `uv run pytest tests/test_signals/test_signal_weight_opt.py -k learner -v`.

- [ ] **Step 5: Commit:**
```bash
git add src/signals/signal_weight_opt.py tests/test_signals/test_signal_weight_opt.py
git commit -m "feat(signals): causal single-cutoff signal-weight learner (WS2)"
```

---

### Task 2: `rolling_signal_weights` — expanding-window monthly refit

**Files:** Modify `src/signals/signal_weight_opt.py`; Test same test file.

- [ ] **Step 1: Write the failing test:**
```python
from src.signals.signal_weight_opt import rolling_signal_weights


def test_rolling_weights_shape_and_causality():
    panels, returns, prior, dates = _toy(n_dates=400)
    W = rolling_signal_weights(panels, returns, prior, ic_horizon=1, refit_freq=30,
                               shrinkage_lambda=0.0, min_obs=100)
    assert list(W.columns) == ["good", "noise"]
    assert W.index.equals(dates)                       # one weight row per date
    assert np.allclose(W.sum(axis=1).dropna(), 1.0)     # each row normalized
    # Causality: the weight active at an early date (pre-min_obs) is the prior (0.5/0.5)
    assert W.iloc[0]["good"] == pytest.approx(0.5)
    # By the end, the learner has tilted toward the predictive signal
    assert W.iloc[-1]["good"] > W.iloc[-1]["noise"]
```

- [ ] **Step 2: Run, confirm FAIL.** `uv run pytest tests/test_signals/test_signal_weight_opt.py -k rolling -v`.

- [ ] **Step 3: Implement** — append to `signal_weight_opt.py`:
```python
def rolling_signal_weights(
    panels: dict[str, pd.DataFrame],
    returns_panel: pd.DataFrame,
    prior_weights: dict[str, float],
    ic_horizon: int = 14,
    refit_freq: int = 21,
    shrinkage_lambda: float = 0.3,
    ridge_alpha: float = 1.0,
    min_obs: int = 200,
) -> pd.DataFrame:
    """Time-varying feature weights, expanding window refit every `refit_freq` days.

    Returns a DataFrame (index = panel dates, columns = feature names). Weights are
    forward-filled between refits; the pre-min_obs period uses the prior. Causal by
    construction (each refit calls `learn_signal_weights_at` with that cutoff).
    """
    feats = list(prior_weights.keys())
    ref = next(iter(panels.values()))
    dates = ref.index
    W = pd.DataFrame(np.nan, index=dates, columns=feats)

    for i in range(0, len(dates), refit_freq):
        cutoff = dates[i]
        w = learn_signal_weights_at(
            panels, returns_panel, prior_weights, cutoff,
            ic_horizon=ic_horizon, shrinkage_lambda=shrinkage_lambda,
            ridge_alpha=ridge_alpha, min_obs=min_obs,
        )
        W.iloc[i] = [w[f] for f in feats]
    return W.ffill().bfill()
```

- [ ] **Step 4: Run, confirm PASS.**

- [ ] **Step 5: Commit:**
```bash
git add src/signals/signal_weight_opt.py tests/test_signals/test_signal_weight_opt.py
git commit -m "feat(signals): expanding-window rolling signal weights (WS2)"
```

---

### Task 3: Shrinkage behavior

**Files:** Test only.

- [ ] **Step 1: Write the test:**
```python
def test_shrinkage_endpoints():
    panels, returns, prior, dates = _toy()
    w_prior = learn_signal_weights_at(panels, returns, prior, cutoff=dates[-1],
                                      ic_horizon=1, shrinkage_lambda=1.0)
    assert w_prior["good"] == pytest.approx(0.5) and w_prior["noise"] == pytest.approx(0.5)
    w_pure = learn_signal_weights_at(panels, returns, prior, cutoff=dates[-1],
                                     ic_horizon=1, shrinkage_lambda=0.0)
    # pure-learned tilts further from 0.5 than a half-shrunk version
    w_half = learn_signal_weights_at(panels, returns, prior, cutoff=dates[-1],
                                     ic_horizon=1, shrinkage_lambda=0.5)
    assert w_pure["good"] >= w_half["good"] >= 0.5
```

- [ ] **Step 2: Run, confirm PASS** (Task 1 already implements shrinkage): `uv run pytest tests/test_signals/test_signal_weight_opt.py -k shrinkage -v`. If `w_half` ties `w_pure`, it's because both clip identically — acceptable; relax to `>=`.

- [ ] **Step 3: Commit:**
```bash
git add tests/test_signals/test_signal_weight_opt.py
git commit -m "test(signals): shrinkage endpoints (lambda=1 -> prior)"
```

---

### Task 4: `evaluate_learned_weights` — does it beat the prior OOS?

**Files:** Modify `src/signals/signal_weight_opt.py`; Test same file.

- [ ] **Step 1: Write the test:**
```python
from src.signals.signal_weight_opt import evaluate_learned_weights


def test_evaluate_returns_both_ics_and_learned_wins_on_toy():
    panels, returns, prior, dates = _toy(n_dates=500)
    out = evaluate_learned_weights(panels, returns, prior, ic_horizon=1,
                                   refit_freq=30, shrinkage_lambda=0.0, min_obs=100)
    assert set(out) >= {"prior_oos_ic", "learned_oos_ic", "n_obs"}
    assert np.isfinite(out["prior_oos_ic"]) and np.isfinite(out["learned_oos_ic"])
    # On data where one signal genuinely predicts, learned should not be worse OOS
    assert out["learned_oos_ic"] >= out["prior_oos_ic"] - 1e-3
```

- [ ] **Step 2: Run, confirm FAIL.**

- [ ] **Step 3: Implement** — append to `signal_weight_opt.py`:
```python
from scipy.stats import spearmanr


def _composite_with_row_weights(panels: dict[str, pd.DataFrame], W: pd.DataFrame) -> pd.DataFrame:
    """NaN-aware composite where each DATE uses that date's weight row (from W).

    Mirrors weighted_composite but with time-varying weights: per (date,asset),
    sum(w_f[date]*z_f) / sum(w_f[date]) over non-NaN features.
    """
    feats = list(W.columns)
    ref = next(iter(panels.values()))
    num = pd.DataFrame(0.0, index=ref.index, columns=ref.columns)
    den = pd.DataFrame(0.0, index=ref.index, columns=ref.columns)
    for f in feats:
        a = panels[f].reindex(index=ref.index, columns=ref.columns)
        wf = W[f].reindex(ref.index)                       # weight per date
        valid = a.notna()
        num = num.add(a.fillna(0.0).mul(wf, axis=0))
        den = den.add(valid.astype(float).mul(wf, axis=0))
    out = num / den.clip(lower=1e-12)
    out[den == 0] = np.nan
    return out


def _pooled_ic(composite: pd.DataFrame, returns_panel: pd.DataFrame,
               ic_horizon: int, oos_mask: pd.Series) -> tuple[float, int]:
    fwd = returns_panel.rolling(ic_horizon).sum().shift(-ic_horizon)
    fwd = fwd.reindex(index=composite.index, columns=composite.columns)
    s = composite[oos_mask].stack(dropna=False)
    y = fwd[oos_mask].stack(dropna=False)
    df = pd.DataFrame({"s": s, "y": y}).dropna()
    if len(df) < 30:
        return float("nan"), len(df)
    rho, _ = spearmanr(df["s"], df["y"])
    return float(rho), len(df)


def evaluate_learned_weights(
    panels: dict[str, pd.DataFrame],
    returns_panel: pd.DataFrame,
    prior_weights: dict[str, float],
    ic_horizon: int = 14,
    refit_freq: int = 21,
    shrinkage_lambda: float = 0.3,
    ridge_alpha: float = 1.0,
    min_obs: int = 200,
) -> dict:
    """Compare OOS pooled rank-IC of the learned-weight vs prior-weight composite.

    OOS = dates after the learner has enough data (first date where weights differ
    from the burn-in prior). Both composites are scored on the same OOS dates.
    """
    W = rolling_signal_weights(panels, returns_panel, prior_weights, ic_horizon=ic_horizon,
                               refit_freq=refit_freq, shrinkage_lambda=shrinkage_lambda,
                               ridge_alpha=ridge_alpha, min_obs=min_obs)
    feats = list(prior_weights.keys())
    prior_vec = np.array([prior_weights[f] for f in feats], dtype=float)
    prior_norm = prior_vec / prior_vec.sum()
    Wp = pd.DataFrame(np.tile(prior_norm, (len(W), 1)), index=W.index, columns=feats)

    learned_comp = _composite_with_row_weights(panels, W)
    prior_comp = _composite_with_row_weights(panels, Wp)

    # OOS = where learned weights have departed from the prior (post burn-in).
    departed = (W.sub(prior_norm, axis=1).abs().sum(axis=1) > 1e-6)
    oos_mask = departed

    l_ic, n = _pooled_ic(learned_comp, returns_panel, ic_horizon, oos_mask)
    p_ic, _ = _pooled_ic(prior_comp, returns_panel, ic_horizon, oos_mask)
    return {"learned_oos_ic": l_ic, "prior_oos_ic": p_ic, "n_obs": n}
```

- [ ] **Step 4: Run, confirm PASS.**

- [ ] **Step 5: Commit:**
```bash
git add src/signals/signal_weight_opt.py tests/test_signals/test_signal_weight_opt.py
git commit -m "feat(signals): OOS learned-vs-prior weight evaluator (WS2)"
```

---

### Task 5: Real-data verdict on the TF book

**Files:** Test only (slow integration).

- [ ] **Step 1: Write the integration test** — runs the actual TF sub-signal panels through the evaluator and prints the verdict (learned vs prior OOS IC). This is the research answer WS2 exists to produce.
```python
@pytest.mark.slow
def test_tf_book_learned_vs_prior_oos():
    from src.config import DB_PATH, DEFAULT_SYMBOLS
    from src.data.store import DataStore
    from src.data.features import FeatureStore
    from src.signals.books.tf import TFBook, TF_PRIOR_WEIGHTS
    from src.signals.signal_weight_opt import evaluate_learned_weights

    store = DataStore(DB_PATH)
    fs = FeatureStore(store=store, symbols=DEFAULT_SYMBOLS, start="2019-11-01", end="2026-06-13")
    # Build the TF sub-signal panels exactly as the book does, then expose them.
    # TFBook.compute builds `panels` internally; add a `compute_panels(fs)` that
    # returns that dict BEFORE weighting (see note below).
    panels = TFBook().compute_panels(fs)               # {feature: DataFrame}
    returns_panel = fs.log_returns_panel(horizon=1)
    out = evaluate_learned_weights(panels, returns_panel, TF_PRIOR_WEIGHTS,
                                   ic_horizon=14, refit_freq=21, shrinkage_lambda=0.3, min_obs=200)
    store.close()
    print(f"\nTF OOS IC — prior {out['prior_oos_ic']:.4f} | learned {out['learned_oos_ic']:.4f} "
          f"(n={out['n_obs']})")
    # We only assert it RAN and produced finite numbers; the verdict (does learned
    # beat prior?) is the research output, reported not asserted.
    assert np.isfinite(out["prior_oos_ic"]) and np.isfinite(out["learned_oos_ic"])
```

**Note for the implementer:** `TFBook.compute` builds the `panels` dict internally then calls `weighted_composite(panels, TF_PRIOR_WEIGHTS)` (`tf.py:265`). To expose the panels without duplicating logic, add a small method `compute_panels(self, fs) -> dict[str, pd.DataFrame]` to `TFBook` that returns the `panels` dict (refactor: have `compute` call `compute_panels` then weight). Keep `compute`'s output bit-identical — only extract the panel-building into `compute_panels`. If that refactor is risky, instead rebuild the panels in the test by calling the same `fs` feature accessors TF uses; but the method extraction is cleaner and is the sanctioned change here.

- [ ] **Step 2: Run it** (slow): `uv run pytest tests/test_signals/test_signal_weight_opt.py -k tf_book -v -s`. Record the printed `prior` vs `learned` OOS IC.

- [ ] **Step 3: Commit:**
```bash
git add tests/test_signals/test_signal_weight_opt.py src/signals/books/tf.py
git commit -m "test(signals): TF learned-vs-prior OOS IC verdict (WS2)"
```

---

## Self-review
**Spec coverage (WS2):** constrained (non-negative, ridge) optimizer maximizing causal IC → Tasks 1-2. Prior shrinkage with chooseable strength → Tasks 1,3. Expanding-window monthly refit → Task 2. OOS evaluation (the ship-only-if-it-wins gate) → Tasks 4-5. The live book wiring is intentionally deferred to WS2-plan-2, gated on the Task 5 verdict. ✓
**Placeholder scan:** every step has complete code/commands. ✓
**Type consistency:** `learn_signal_weights_at(panels, returns_panel, prior_weights, cutoff, ic_horizon, shrinkage_lambda, ridge_alpha, min_obs)` and `rolling_signal_weights(...)` / `evaluate_learned_weights(...)` signatures are consistent across Tasks 1-5; `_composite_with_row_weights`/`_pooled_ic` defined in Task 4 and used there. ✓
**Decision gate:** WS2-plan-2 (wire learned weights into the live books + pipeline) proceeds ONLY if Task 5 shows learned OOS IC ≥ prior OOS IC on TF; otherwise we keep the priors and record that the hand-set weights are not improvable — itself a valid finding.
