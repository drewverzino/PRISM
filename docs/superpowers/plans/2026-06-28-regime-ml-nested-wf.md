# Regime-Augmented ML — Nested-WF Validation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Validate (or refute) the swept-best 0.855 honestly — a regime-augmented pooled ML model, smoothing-span selected per outer fold (nested walk-forward, removing selection bias), monetized through the cost-aware cvx optimizer under the empirical cost model, vol-matched and compared apples-to-apples vs the books.

**Architecture:** Add regime posteriors (+interactions) from the pipeline's causal `blended_posterior` to the combined 374-feature pool; a nested-WF harness that selects the smoothing span per outer fold via an inner naive-book-Sharpe proxy; evaluate the assembled unbiased OOS forecast and the books baseline through `run_v4_pipeline(sizer="cvx", cost_model="empirical", cost_nav=1e7)`; report the per-fold distribution + CI.

**Tech Stack:** Python, pandas, numpy, scikit-learn, pytest. Reuses `src/signals/ml/daily_harness/{dataset,evaluate,cv,pipeline_eval,metrics}.py`, `src/signals/ml/feature_pool/library.py`, `src/portfolio/pipeline_v4.py`.

## Global Constraints

- **Regime (D1):** add 3 causal regime posteriors (p_trending/p_choppy/p_stress) as broadcast features; linear arm also gets `feature×posterior` interactions; GBT gets base+posteriors (learns interactions).
- **Pool (D2):** combined 374 (`build_combined_feature_library`) + regime. Fixed, not tuned.
- **Bias removal (D3):** nested WF — smoothing span selected **per outer fold** by inner CV (naive-book net Sharpe on an inner-val split of the outer-train). No global tuning.
- **Optimizer (D4):** `sizer="cvx"` for the outer evaluation.
- **Cost (D5):** `cost_model="empirical"`, `cost_nav=1e7` ($10MM), `participation_cap=0.10`, identical for ML and books.
- **Vol budget (D6):** same `base_vol_target` for both; verify realized-vol parity; ex-post vol-normalize CAGR/MaxDD.
- **Causality:** regime posterior is causal (pipeline HMM rolling refit); inner span selection uses only outer-train; smoothing is causal EWMA; outer folds purged/embargoed.
- **Holdout (D7):** untouched.
- **Apples-to-apples:** ML and books use identical `sizer`/`cost_model`/`cost_nav`/`participation_cap`/`base_vol_target`/window/outer-test union.

---

## File Structure

| File | Responsibility |
|------|----------------|
| `src/signals/ml/daily_harness/regime_features.py` (new) | `regime_posterior_panel` (extract causal posterior from a books run) + `augment_with_regime` (broadcast posteriors + interactions into a library). |
| `src/signals/ml/daily_harness/nested_wf.py` (new) | `nested_wf_oos` — outer folds + inner per-fold span selection → unbiased OOS panel + chosen spans. |
| `scripts/run_nested_wf_validation.py` (new) | Build regime-aug pool per model → `nested_wf_oos` → evaluate (cvx, empirical) vs books; report. |
| `tests/test_signals/test_regime_features.py` (new) | `augment_with_regime` (hermetic) + `regime_posterior_panel` (real-DB skipif). |
| `tests/test_signals/test_nested_wf.py` (new) | `nested_wf_oos` planted-signal + chosen-spans + no-leakage. |
| `tests/test_signals/test_pipeline_eval.py` (modify) | `format_validation_table` hermetic test. |

---

## Task 1: Regime-augmented features

**Files:**
- Create: `src/signals/ml/daily_harness/regime_features.py`
- Test: `tests/test_signals/test_regime_features.py`

**Interfaces:**
- Consumes: `run_v4_pipeline` (for `result.blended_posterior`).
- Produces:
  - `regime_posterior_panel(fs, symbols, **pipeline_kwargs) -> pd.DataFrame` — string-date-indexed frame with columns `p_trending, p_choppy, p_stress` (causal).
  - `augment_with_regime(library: dict, posterior: pd.DataFrame, symbols: list[str], interactions: bool) -> dict` — library + 3 broadcast posterior panels (+ `feature×posterior` panels when `interactions`).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_signals/test_regime_features.py
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

from src.signals.ml.daily_harness.regime_features import augment_with_regime


def _panel(dates, assets, val):
    return pd.DataFrame(val, index=dates, columns=assets)


def test_augment_with_regime_no_interactions():
    dates = ["2022-01-01", "2022-01-02", "2022-01-03"]
    assets = ["BTC", "ETH"]
    lib = {"f1": _panel(dates, assets, 1.0)}
    post = pd.DataFrame(
        {"p_trending": [0.7, 0.6, 0.5], "p_choppy": [0.2, 0.3, 0.3], "p_stress": [0.1, 0.1, 0.2]},
        index=dates,
    )
    out = augment_with_regime(lib, post, assets, interactions=False)
    # base + 3 broadcast posteriors
    assert set(out) == {"f1", "regime_p_trending", "regime_p_choppy", "regime_p_stress"}
    # posterior broadcast to every asset column
    assert out["regime_p_trending"].loc["2022-01-01", "ETH"] == pytest.approx(0.7)
    assert list(out["regime_p_trending"].columns) == assets


def test_augment_with_regime_interactions():
    dates = ["2022-01-01", "2022-01-02"]
    assets = ["BTC", "ETH"]
    lib = {"f1": _panel(dates, assets, 2.0)}
    post = pd.DataFrame(
        {"p_trending": [0.5, 0.4], "p_choppy": [0.3, 0.4], "p_stress": [0.2, 0.2]}, index=dates,
    )
    out = augment_with_regime(lib, post, assets, interactions=True)
    # base + 3 posteriors + (1 feature × 3 regimes) interactions
    assert "f1_x_p_trending" in out
    assert out["f1_x_p_trending"].loc["2022-01-01", "BTC"] == pytest.approx(2.0 * 0.5)
    assert len(out) == 1 + 3 + 3


@pytest.mark.skipif(not os.path.exists(__import__("src.config", fromlist=["DB_PATH"]).DB_PATH),
                    reason="needs real prism.db")
def test_regime_posterior_panel_smoke():
    from src.config import DB_PATH, DEFAULT_SYMBOLS
    from src.data.features import FeatureStore
    from src.data.store import DataStore
    from src.signals.ml.daily_harness.regime_features import regime_posterior_panel
    fs = FeatureStore(DataStore(str(DB_PATH)), DEFAULT_SYMBOLS, "2022-01-01", "2023-06-01")
    post = regime_posterior_panel(fs, DEFAULT_SYMBOLS)
    assert set(["p_trending", "p_choppy", "p_stress"]).issubset(post.columns)
    assert len(post) > 0 and isinstance(post.index[0], str)
    # posteriors are probabilities in [0,1]
    sub = post[["p_trending", "p_choppy", "p_stress"]].to_numpy()
    assert np.nanmin(sub) >= -1e-9 and np.nanmax(sub) <= 1 + 1e-9
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /Users/amv10802/Desktop/PRISM && uv run pytest tests/test_signals/test_regime_features.py -q`
Expected: FAIL — `ModuleNotFoundError: ...regime_features`.

- [ ] **Step 3: Implement**

```python
# src/signals/ml/daily_harness/regime_features.py
"""Regime-augmented features: add the pipeline's causal regime posterior (and
feature×regime interactions) to a feature library, so the pooled model learns
regime-conditional signal weighting (mirroring the books' regime routing)."""
from __future__ import annotations

import pandas as pd

from src.portfolio.pipeline_v4 import run_v4_pipeline

_REGIMES = ["p_trending", "p_choppy", "p_stress"]


def regime_posterior_panel(fs, symbols, **pipeline_kwargs) -> pd.DataFrame:
    """Causal regime posterior (p_trending/p_choppy/p_stress) from a books pipeline run.

    The posterior is computed by the pipeline's rule+HMM regime layer (rolling monthly
    refit — causal) and is independent of the cost model / forecast, so this runs with
    pipeline defaults. Returns a string-date-indexed frame.
    """
    result = run_v4_pipeline(fs, symbols, enable_daily_mode=True, **pipeline_kwargs)
    bp = result.blended_posterior
    post = bp[_REGIMES].copy()
    post.index = [str(d) for d in post.index]
    return post


def augment_with_regime(
    library: dict[str, pd.DataFrame],
    posterior: pd.DataFrame,
    symbols: list[str],
    interactions: bool,
) -> dict[str, pd.DataFrame]:
    """Return library + 3 broadcast regime-posterior panels (+ feature×posterior panels).

    Each posterior column is broadcast to every asset column. When ``interactions`` is
    True (linear arm), also add ``{feature}_x_{regime}`` panels (base × broadcast posterior).
    GBT arm passes ``interactions=False`` (it learns interactions from the posteriors).
    """
    out = dict(library)
    bcast: dict[str, pd.DataFrame] = {}
    for r in _REGIMES:
        col = posterior[r]
        panel = pd.DataFrame({s: col for s in symbols})
        bcast[r] = panel
        out[f"regime_{r}"] = panel
    if interactions:
        for name, panel in library.items():
            for r in _REGIMES:
                b = bcast[r].reindex(index=panel.index, columns=panel.columns)
                out[f"{name}_x_{r}"] = panel * b
    return out
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /Users/amv10802/Desktop/PRISM && uv run pytest tests/test_signals/test_regime_features.py -q`
Expected: PASS (hermetic tests always; smoke runs given the real DB).

- [ ] **Step 5: Commit**

```bash
git add src/signals/ml/daily_harness/regime_features.py tests/test_signals/test_regime_features.py
git commit -m "feat(harness): regime-augmented features (posterior + interactions)"
```

---

## Task 2: Nested walk-forward (per-fold span selection)

**Files:**
- Create: `src/signals/ml/daily_harness/nested_wf.py`
- Test: `tests/test_signals/test_nested_wf.py`

**Interfaces:**
- Consumes: `purged_walk_forward_folds` (cv), `_fit_predict` (evaluate), `_smooth_predictions` (pipeline_eval), `long_short_weights`/`book_pnl`/`sharpe` (metrics).
- Produces: `nested_wf_oos(X, y, returns_panel, *, model, spans, n_outer=5, embargo_days=2) -> tuple[pd.DataFrame, list[int]]` — assembled unbiased OOS prediction panel (per-fold-selected smoothing) + the list of chosen spans.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_signals/test_nested_wf.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /Users/amv10802/Desktop/PRISM && uv run pytest tests/test_signals/test_nested_wf.py -q`
Expected: FAIL — `ModuleNotFoundError: ...nested_wf`.

- [ ] **Step 3: Implement**

```python
# src/signals/ml/daily_harness/nested_wf.py
"""Nested walk-forward: select the smoothing span per OUTER fold (inner CV) so the
span is never tuned on the OOS path. Produces an unbiased OOS prediction panel."""
from __future__ import annotations

import pandas as pd

from src.signals.ml.daily_harness.cv import purged_walk_forward_folds
from src.signals.ml.daily_harness.evaluate import _fit_predict
from src.signals.ml.daily_harness.metrics import book_pnl, long_short_weights, sharpe
from src.signals.ml.daily_harness.pipeline_eval import _smooth_predictions


def _predict_panel(model, X, y, train_mask, test_mask) -> pd.DataFrame:
    yhat = _fit_predict(model, X[train_mask], y[train_mask], X[test_mask])
    return pd.Series(yhat, index=X[test_mask].index).unstack("asset").sort_index()


def nested_wf_oos(
    X: pd.DataFrame,
    y: pd.Series,
    returns_panel: pd.DataFrame,
    *,
    model: str,
    spans: list[int],
    n_outer: int = 5,
    embargo_days: int = 2,
) -> tuple[pd.DataFrame, list[int]]:
    """Assemble OOS predictions with the smoothing span chosen per outer fold.

    For each outer fold: inner-split the outer-train, score each span by the cheap
    naive-book net Sharpe on the inner-val, pick the best, refit on the full outer-train,
    predict the outer-test, and smooth with the selected span. The span is therefore
    never selected using outer-test data. Returns (OOS panel, chosen spans per fold).
    """
    date_lvl = X.index.get_level_values("date")
    dates = sorted(set(date_lvl))
    outer = purged_walk_forward_folds(dates, n_folds=n_outer, embargo_days=embargo_days)
    pieces: list[pd.DataFrame] = []
    chosen: list[int] = []
    for tr, te in outer:
        # --- inner span selection (train-only) ---
        best_span, best_score = spans[0], float("-inf")
        inner = purged_walk_forward_folds(tr, n_folds=1, embargo_days=embargo_days)
        if inner:
            itr, iva = inner[0]
            itr_m = date_lvl.isin(itr)
            iva_m = date_lvl.isin(iva)
            if itr_m.sum() and iva_m.sum():
                pva = _predict_panel(model, X, y, itr_m, iva_m)
                for sp in spans:
                    _, _, net = book_pnl(long_short_weights(_smooth_predictions(pva, sp)), returns_panel)
                    sc = sharpe(net)
                    if pd.notna(sc) and sc > best_score:
                        best_score, best_span = sc, sp
        chosen.append(best_span)
        # --- refit on full outer-train, predict outer-test, smooth with chosen span ---
        tr_m = date_lvl.isin(tr)
        te_m = date_lvl.isin(te)
        if tr_m.sum() == 0 or te_m.sum() == 0:
            continue
        pte = _predict_panel(model, X, y, tr_m, te_m)
        pieces.append(_smooth_predictions(pte, best_span))
    if not pieces:
        return pd.DataFrame(), chosen
    return pd.concat(pieces).sort_index(), chosen
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /Users/amv10802/Desktop/PRISM && uv run pytest tests/test_signals/test_nested_wf.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/signals/ml/daily_harness/nested_wf.py tests/test_signals/test_nested_wf.py
git commit -m "feat(harness): nested walk-forward with per-fold smoothing-span selection"
```

---

## Task 3: Validation runner

**Files:**
- Create: `scripts/run_nested_wf_validation.py`
- Test: `tests/test_signals/test_pipeline_eval.py`

**Interfaces:**
- Consumes: `build_combined_feature_library`, `regime_posterior_panel`, `augment_with_regime`, `build_pooled_dataset`, `nested_wf_oos`, `evaluate_via_pipeline`, `evaluate_books_baseline`.
- Produces: `format_validation_table(rows: list[dict]) -> str` and `run_validation(fs, symbols, models, n_outer=5) -> list[dict]` and `main()`.

- [ ] **Step 1: Write the failing test**

```python
# append to tests/test_signals/test_pipeline_eval.py
def test_format_validation_table():
    from scripts.run_nested_wf_validation import format_validation_table
    rows = [
        {"label": "books (cvx, empirical $10MM)", "net_sharpe": 0.31, "net_ci": (-0.5, 1.1),
         "mean_turnover": 0.55, "cagr": 0.06, "max_dd": -0.28, "spans": "—"},
        {"label": "linear (regime, nested-WF)", "net_sharpe": 0.12, "net_ci": (-0.7, 0.9),
         "mean_turnover": 0.7, "cagr": 0.02, "max_dd": -0.45, "spans": "[21, 42, 21, 10, 21]"},
    ]
    md = format_validation_table(rows)
    assert "books" in md and "net Sharpe" in md and "spans" in md and "0.12" in md
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /Users/amv10802/Desktop/PRISM && uv run pytest tests/test_signals/test_pipeline_eval.py::test_format_validation_table -q`
Expected: FAIL — `ModuleNotFoundError: scripts.run_nested_wf_validation`.

- [ ] **Step 3: Implement**

```python
# scripts/run_nested_wf_validation.py
"""Nested-WF validation: regime-augmented ML (per-fold span selection) vs the books,
both through the cvx cost-aware sizer under the empirical cost model at $10MM.

Usage:
    uv run python scripts/run_nested_wf_validation.py --start 2020-09-01 --end 2026-06-26
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DB_PATH, DEFAULT_SYMBOLS  # noqa: E402
from src.data.features import FeatureStore  # noqa: E402
from src.data.store import DataStore  # noqa: E402
from src.signals.ml.daily_harness.dataset import build_pooled_dataset  # noqa: E402
from src.signals.ml.daily_harness.nested_wf import nested_wf_oos  # noqa: E402
from src.signals.ml.daily_harness.pipeline_eval import (  # noqa: E402
    evaluate_books_baseline,
    evaluate_via_pipeline,
)
from src.signals.ml.daily_harness.regime_features import (  # noqa: E402
    augment_with_regime,
    regime_posterior_panel,
)
from src.signals.ml.feature_pool.library import build_combined_feature_library  # noqa: E402

# Identical pipeline config for ML and books (apples-to-apples).
EVAL_KW = dict(sizer="cvx", cost_model="empirical", cost_nav=1e7, participation_cap=0.10)
SPANS = [1, 5, 10, 21, 42]


def format_validation_table(rows: list[dict]) -> str:
    head = (
        "| config | net Sharpe | net 95% CI | turnover | CAGR | MaxDD | per-fold spans |\n"
        "|---|--:|--:|--:|--:|--:|---|\n"
    )
    body = ""
    for r in rows:
        lo, hi = r["net_ci"]
        body += (
            f"| {r['label']} | {r['net_sharpe']:.3f} | [{lo:.2f}, {hi:.2f}] | "
            f"{r['mean_turnover']:.3f} | {r['cagr']:.2%} | {r['max_dd']:.2%} | {r.get('spans', '—')} |\n"
        )
    return head + body


def run_validation(fs, symbols, models=("linear", "gbt"), n_outer: int = 5) -> list[dict]:
    base = build_combined_feature_library(fs)
    returns_panel = fs.log_returns_panel(1)
    vol_panel = fs.parkinson_vol_panel(21)
    posterior = regime_posterior_panel(fs, symbols)  # causal, cost-independent

    rows: list[dict] = []
    first_oos = None
    for model in models:
        lib = augment_with_regime(base, posterior, symbols, interactions=(model == "linear"))
        X, y = build_pooled_dataset(lib, returns_panel, h=1, target="vol_scaled", vol_panel=vol_panel)
        oos, spans = nested_wf_oos(X, y, returns_panel, model=model, spans=SPANS, n_outer=n_outer)
        if oos.empty:
            continue
        first_oos = oos.index.min() if first_oos is None else min(first_oos, oos.index.min())
        m = evaluate_via_pipeline(fs, symbols, oos, **EVAL_KW)  # smoothing already applied per fold
        m["label"] = f"{model} (regime, nested-WF)"
        m["spans"] = str(spans)
        rows.append(m)

    if first_oos is not None:
        bk = evaluate_books_baseline(fs, symbols, first_oos, **EVAL_KW)
        bk["label"] = "books (cvx, empirical $10MM)"
        rows = [bk] + rows
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2020-09-01")
    p.add_argument("--end", default="2026-06-26")
    p.add_argument("--n-outer", type=int, default=5)
    args = p.parse_args()
    fs = FeatureStore(DataStore(str(DB_PATH)), DEFAULT_SYMBOLS, args.start, args.end)
    rows = run_validation(fs, DEFAULT_SYMBOLS, n_outer=args.n_outer)
    print(f"\n## Nested-WF validation ({args.start} -> {args.end})\n\n{format_validation_table(rows)}")
    print("\n> Regime-augmented, per-fold span selection, cvx sizer, empirical cost $10MM."
          " Verdict = fold-consistent net vs the books under the identical setup.")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /Users/amv10802/Desktop/PRISM && uv run pytest tests/test_signals/test_pipeline_eval.py -q`
Expected: PASS (hermetic formatter; `run_validation`/`main` exercised in Task 4).

- [ ] **Step 5: Commit**

```bash
git add scripts/run_nested_wf_validation.py tests/test_signals/test_pipeline_eval.py
git commit -m "feat(harness): nested-WF validation runner (regime ML vs books, cvx + empirical)"
```

---

## Task 4: Run the validation + results doc

**Files:** Create `docs/research/2026-06-28-nested-wf-validation-results.md` (operational task).

- [ ] **Step 1: Run the validation (background — empirical cost + nested WF, ~20–40 min)**

Run:
```
cd /Users/amv10802/Desktop/PRISM && uv run python scripts/run_nested_wf_validation.py --start 2020-09-01 --end 2026-06-26 --n-outer 5 2>&1 | grep -vE "RuntimeWarning|getattr|divide by zero|RegimeHMM|UserWarning|warnings.warn|ConstantInput|spearmanr|min state occupancy|retaining previous" | tee /tmp/nested_wf.txt
```
Expected: a table — rows {books (cvx, empirical), linear (regime, nested-WF), gbt (regime, nested-WF)} with net Sharpe, CI, turnover, CAGR, MaxDD, and the per-fold selected spans.

- [ ] **Step 2: Per-fold distribution + realized-vol parity**

For the best ML track and the books, also pull the per-fold OOS net Sharpe (split the OOS book by outer-fold date ranges) and the realized vol of each daily return series. Confirm realized vols are within ~10% (vol-budget parity); if not, ex-post scale both return series to a common vol before comparing CAGR/MaxDD. Capture these for the doc.

- [ ] **Step 3: Interpret per the backtest checklist (Rule 3/4)**

Answer explicitly: (1) Under **per-fold span selection** (no global tuning), is the regime-augmented ML net Sharpe still positive, and is it **fold-consistent** (positive in most outer folds, not one)? (2) Does it clear the **books** under the *identical* cvx + empirical $10MM setup (the books drop from the flat-cost 0.559 under empirical)? (3) Did **regime** features help (compare to the non-regime frontier numbers)? Apply the checklist: causality (regime causal, inner-selection train-only, embargo), cost realism (empirical $10MM + cvx), sample size (per-fold dist + CI), regime coverage. Do NOT celebrate the mean — require fold-consistency. State the honest verdict.

- [ ] **Step 4: Write the results doc**

Create `docs/research/2026-06-28-nested-wf-validation-results.md`: the table, the per-fold distribution, realized-vol parity note, the regime-helped-or-not read, the bias-removed verdict (did 0.855 survive honest nested selection under empirical cost?), IS/OOS status, and the holdout-untouched confirmation (Rule 7) + the holdout as the next gate only if this holds.

- [ ] **Step 5: Commit**

```bash
git add docs/research/2026-06-28-nested-wf-validation-results.md
git commit -m "docs(research): nested-WF validation — regime ML vs books (cvx + empirical $10MM)"
```

---

## Self-Review

**1. Spec coverage:**
- D1 regime posterior + interactions → Task 1 (`augment_with_regime`, interactions for linear). ✓
- D2 combined 374 + regime pool → Task 3 (`build_combined_feature_library` + `augment_with_regime`). ✓
- D3 nested WF per-fold span selection → Task 2 (`nested_wf_oos`, inner naive-book-Sharpe). ✓
- D4 cvx sizer → Task 3 `EVAL_KW sizer="cvx"`. ✓
- D5 empirical cost $10MM + participation_cap → Task 3 `EVAL_KW`. ✓
- D6 vol parity → Task 4 Step 2. ✓
- D7 holdout untouched → no holdout task; Task 4 Step 4 confirms. ✓
- Apples-to-apples (same EVAL_KW for ML + books) → Task 3. ✓
- Causality (regime causal, inner-train-only selection, embargo) → Tasks 1/2. ✓

**2. Placeholder scan:** No TBD/"handle edge cases"/"similar to Task N"; every code step complete. Task 4 Step 2's per-fold split is described concretely (split OOS book by outer-fold date ranges). ✓

**3. Type consistency:** `regime_posterior_panel(fs, symbols, **kw) -> DataFrame[p_trending,p_choppy,p_stress]` and `augment_with_regime(library, posterior, symbols, interactions) -> dict` (Task 1) consumed by Task 3. `nested_wf_oos(X, y, returns_panel, *, model, spans, n_outer, embargo_days) -> (DataFrame, list[int])` (Task 2) consumed by Task 3. `evaluate_via_pipeline(fs, symbols, panel, smooth_span=1, **pipeline_kwargs)` and `evaluate_books_baseline(fs, symbols, oos_start, **pipeline_kwargs)` — EVAL_KW flows as `**pipeline_kwargs` to `run_v4_pipeline` (which accepts `sizer`/`cost_model`/`cost_nav`/`participation_cap`). `build_pooled_dataset(lib, rp, h=1, target="vol_scaled", vol_panel=)` matches. `_fit_predict`/`_smooth_predictions`/`long_short_weights`/`book_pnl`/`sharpe` reused with their existing signatures. ✓

**Known follow-ups (not blocking):**
- `regime_posterior_panel` runs one extra books pipeline (for the posterior) beyond the books baseline run — a minor redundancy; could be unified later.
- Linear interaction pool is large (374×3 + base + 3 ≈ 1500 cols); ridge regularization handles it, but it's the heaviest fit — acceptable.
- Holdout + Calmar + overlay-orthogonality are follow-ups if the nested WF holds (per the spec).
