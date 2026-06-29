# Causal Per-Fold ICIR Feature Filter — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a causal, per-fold ICIR feature filter to the nested-WF harness — prune the regime-augmented pool to the top-ICIR features per outer fold (K + smoothing span chosen jointly by inner CV) — and re-validate the ML at $25K vs the books to see whether concentrating the signal lifts the standalone +0.264 / the overlay.

**Architecture:** A train-only `feature_icir` ranker + a `k_grid` extension to `nested_wf_oos` that, per outer fold, ranks features by train ICIR and selects (K, span) jointly by inner-CV naive-book Sharpe. A new runner re-uses the validation + overlay paths with the filter active. Default `k_grid=(None,)` keeps the existing unfiltered behavior bit-exact.

**Tech Stack:** Python, pandas, numpy, scikit-learn, pytest. Extends `src/signals/ml/daily_harness/nested_wf.py`; reuses `evaluate_via_pipeline`/`evaluate_books_baseline`, the overlay logic, `metrics`, `regime_features`, `build_combined_feature_library`.

## Global Constraints

- **Causal (the whole point):** ICIR ranked on the TRAIN block only; (K, span) selected **per outer fold by inner CV**; NO full-sample feature selection anywhere. `None` (keep-all) is always in the grid so the filter is opt-in.
- **Rank metric:** ICIR = mean(per-date cross-sectional IC) / std(per-date IC), train rows only.
- **K grid (experiment):** `(50, 150, None)`. **Function default:** `k_grid=(None,)` (bit-exact with current nested_wf_oos — no filter, prior baseline preserved).
- **Scale:** $25K only; same `EVAL_KW = dict(sizer="cvx", cost_model="empirical", cost_nav=25_000, participation_cap=0.10)` for ML and books.
- **Model arms:** linear (regime interactions) + gbt, separate tracks.
- **Honesty:** report per-fold (K, span) choices, fold distribution + CI; if inner CV mostly keeps all (K=None), say the filter didn't help.

---

## File Structure

| File | Responsibility |
|------|----------------|
| `src/signals/ml/daily_harness/nested_wf.py` (modify) | Add `feature_icir`; extend `nested_wf_oos` with `k_grid` (per-fold ICIR rank + joint (K,span) inner selection); return per-fold `(K, span)`. |
| `tests/test_signals/test_nested_wf.py` (modify) | `feature_icir` ranking test; `k_grid` backward-compat + filter-selection + planted-signal tests; update existing test for the new `(K,span)` return. |
| `scripts/run_nested_wf_validation.py` (modify) | Update the one consumer of the return (`spans` → `(K,span)` display). |
| `scripts/run_icir_filter_validation.py` (new) | Run the filtered validation ($25K) + placebo overlay; report. |

---

## Task 1: `feature_icir` train-only ranker

**Files:**
- Modify: `src/signals/ml/daily_harness/nested_wf.py`
- Test: `tests/test_signals/test_nested_wf.py`

**Interfaces:**
- Produces: `feature_icir(X_train: pd.DataFrame, y_train: pd.Series) -> pd.Series` — per-feature ICIR (descending), index = feature names. Causal (uses only the passed rows). NaN/constant features → 0.

- [ ] **Step 1: Write the failing test**

```python
# append to tests/test_signals/test_nested_wf.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /Users/amv10802/Desktop/PRISM && uv run pytest tests/test_signals/test_nested_wf.py::test_feature_icir_ranks_signal_above_noise -q`
Expected: FAIL — `ImportError: cannot import name 'feature_icir'`.

- [ ] **Step 3: Implement**

```python
# add to src/signals/ml/daily_harness/nested_wf.py (imports: numpy as np already needed)
import numpy as np


def feature_icir(X_train: pd.DataFrame, y_train: pd.Series) -> pd.Series:
    """Per-feature cross-sectional ICIR on the TRAIN block (causal feature ranking).

    For each date, cross-sectionally rank each feature and the target across assets,
    z-score the ranks within the date, and take the per-date IC as the mean product
    (= Pearson corr of ranks = Spearman). ICIR = mean / std of the per-date IC across
    train dates. Returns features sorted by descending ICIR. Constant/empty features → 0.
    Used only to RANK features for the per-fold filter, so a monotone proxy of Spearman
    suffices (the exact normalisation constant does not change the ordering).
    """
    y = y_train.reindex(X_train.index)

    def _zrank(obj):
        r = obj.groupby(level="date").rank()
        mu = r.groupby(level="date").transform("mean")
        sd = r.groupby(level="date").transform("std").replace(0.0, np.nan)
        return (r - mu) / sd

    xz = _zrank(X_train)
    yz = _zrank(y)
    ic_by_date = xz.mul(yz, axis=0).groupby(level="date").mean()   # (dates x features)
    mu = ic_by_date.mean()
    sd = ic_by_date.std(ddof=1).replace(0.0, np.nan)
    icir = (mu / sd).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return icir.sort_values(ascending=False)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /Users/amv10802/Desktop/PRISM && uv run pytest tests/test_signals/test_nested_wf.py::test_feature_icir_ranks_signal_above_noise -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/signals/ml/daily_harness/nested_wf.py tests/test_signals/test_nested_wf.py
git commit -m "feat(harness): feature_icir — train-only per-feature cross-sectional ICIR ranker"
```

---

## Task 2: `k_grid` extension of `nested_wf_oos`

**Files:**
- Modify: `src/signals/ml/daily_harness/nested_wf.py`, `scripts/run_nested_wf_validation.py`
- Test: `tests/test_signals/test_nested_wf.py`

**Interfaces:**
- Consumes: `feature_icir` (Task 1), `_predict_panel`, `_smooth_predictions`, `long_short_weights`/`book_pnl`/`sharpe`, `purged_walk_forward_folds`.
- Produces: `nested_wf_oos(X, y, returns_panel, *, model, spans, n_outer=5, embargo_days=2, k_grid=(None,)) -> tuple[pd.DataFrame, list[tuple[int | None, int]]]` — OOS panel + per-fold `(K, span)`. `k_grid=(None,)` is bit-exact with the prior span-only behavior.

- [ ] **Step 1: Write the failing test**

```python
# append to tests/test_signals/test_nested_wf.py
def test_nested_wf_kgrid_filters_and_records():
    import numpy as np, pandas as pd
    from src.signals.ml.daily_harness.nested_wf import nested_wf_oos
    from src.signals.ml.target import demeaned_forward_return
    from src.validation.ic_diagnostics import cross_sectional_ic, forward_returns
    dates = pd.date_range("2021-01-01", periods=400, freq="D").strftime("%Y-%m-%d").tolist()
    assets = ["A", "B", "C", "D", "E", "F"]
    rng = np.random.default_rng(1)
    feat = pd.DataFrame(rng.normal(0, 1, (400, 6)), index=dates, columns=assets)
    ret = 0.01 * feat.shift(1).fillna(0.0) + pd.DataFrame(rng.normal(0, 0.005, (400, 6)), index=dates, columns=assets)
    # one real feature + many noise features (the filter should help)
    cols = {"f": feat.stack()}
    for j in range(8):
        cols[f"n{j}"] = pd.DataFrame(rng.normal(0, 1, (400, 6)), index=dates, columns=assets).stack()
    X = pd.DataFrame(cols); X.index = X.index.set_names(["date", "asset"])
    y = demeaned_forward_return(ret, 1).stack().rename("y"); y.index = y.index.set_names(["date", "asset"])
    j = X.join(y, how="inner"); j = j[j["y"].notna()]
    Xc, yc = j.drop(columns=["y"]), j["y"]
    # filtered run records (K, span) tuples; recovers the planted signal OOS
    oos, choices = nested_wf_oos(Xc, yc, ret, model="linear", spans=[1, 5], n_outer=4, k_grid=(3, None))
    assert not oos.empty
    assert all(isinstance(c, tuple) and len(c) == 2 for c in choices)
    assert all((k in (3, None)) and (s in (1, 5)) for (k, s) in choices)
    ic = cross_sectional_ic(oos, forward_returns(ret, 1))
    assert ic.mean() > 0.03


def test_nested_wf_default_kgrid_is_keep_all():
    import numpy as np, pandas as pd
    from src.signals.ml.daily_harness.nested_wf import nested_wf_oos
    from src.signals.ml.target import demeaned_forward_return
    dates = pd.date_range("2021-01-01", periods=300, freq="D").strftime("%Y-%m-%d").tolist()
    assets = ["A", "B", "C", "D", "E", "F"]
    rng = np.random.default_rng(2)
    feat = pd.DataFrame(rng.normal(0, 1, (300, 6)), index=dates, columns=assets)
    ret = 0.01 * feat.shift(1).fillna(0.0) + pd.DataFrame(rng.normal(0, 0.005, (300, 6)), index=dates, columns=assets)
    X = pd.DataFrame({"f": feat.stack()}); X.index = X.index.set_names(["date", "asset"])
    y = demeaned_forward_return(ret, 1).stack().rename("y"); y.index = y.index.set_names(["date", "asset"])
    jn = X.join(y, how="inner"); jn = jn[jn["y"].notna()]
    _, choices = nested_wf_oos(jn.drop(columns=["y"]), jn["y"], ret, model="linear", spans=[1, 5], n_outer=4)
    assert all(k is None for (k, s) in choices)  # default k_grid=(None,) => keep-all every fold
```

Also UPDATE the existing `test_nested_wf_recovers_signal_and_records_spans`: the return's second element is now `(K, span)` tuples — change `all(s in (1, 5, 21) for s in spans)` to `all(s in (1, 5, 21) for (k, s) in spans)`.

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /Users/amv10802/Desktop/PRISM && uv run pytest tests/test_signals/test_nested_wf.py -q`
Expected: FAIL — `nested_wf_oos() got an unexpected keyword argument 'k_grid'` (and the updated existing test fails on tuple unpacking until impl).

- [ ] **Step 3: Implement (replace the body of `nested_wf_oos`)**

```python
def nested_wf_oos(
    X: pd.DataFrame,
    y: pd.Series,
    returns_panel: pd.DataFrame,
    *,
    model: str,
    spans: list[int],
    n_outer: int = 5,
    embargo_days: int = 2,
    k_grid: tuple[int | None, ...] = (None,),
) -> tuple[pd.DataFrame, list[tuple[int | None, int]]]:
    """Assemble OOS predictions with (feature-count K, smoothing span) chosen per outer fold.

    Per outer fold: rank features by TRAIN-only ICIR, then inner-CV over the (K, span) grid
    (K = top-K features by ICIR; None = keep all) scored by naive-book net Sharpe on the
    inner-val; pick the best (K, span); refit on the full outer-train with the top-K features
    and predict the outer-test, smoothing with the chosen span. Neither K nor span ever sees
    outer-test data. ``k_grid=(None,)`` reproduces the prior span-only behavior bit-for-bit
    (no ICIR computed). Returns (OOS panel, list of (K, span) per fold).
    """
    date_lvl = X.index.get_level_values("date")
    dates = sorted(set(date_lvl))
    outer = purged_walk_forward_folds(dates, n_folds=n_outer, embargo_days=embargo_days)
    needs_rank = any(k is not None for k in k_grid)
    pieces: list[pd.DataFrame] = []
    chosen: list[tuple[int | None, int]] = []
    for tr, te in outer:
        tr_m = date_lvl.isin(tr)
        ranked = feature_icir(X[tr_m], y[tr_m]) if needs_rank else None

        def cols_for(k):
            if k is None:
                return X.columns
            return ranked.index[:k]

        best, best_score = (k_grid[0], spans[0]), float("-inf")
        inner = purged_walk_forward_folds(tr, n_folds=1, embargo_days=embargo_days)
        if inner:
            itr, iva = inner[0]
            itr_m = date_lvl.isin(itr)
            iva_m = date_lvl.isin(iva)
            if itr_m.sum() and iva_m.sum():
                for k in k_grid:
                    cols = cols_for(k)
                    pva = _predict_panel(model, X[cols], y, itr_m, iva_m)
                    for sp in spans:
                        _, _, net = book_pnl(long_short_weights(_smooth_predictions(pva, sp)), returns_panel)
                        sc = sharpe(net)
                        if pd.notna(sc) and sc > best_score:
                            best_score, best = sc, (k, sp)
        chosen.append(best)
        te_m = date_lvl.isin(te)
        if tr_m.sum() == 0 or te_m.sum() == 0:
            continue
        k_best, span_best = best
        pte = _predict_panel(model, X[cols_for(k_best)], y, tr_m, te_m)
        pieces.append(_smooth_predictions(pte, span_best))
    if not pieces:
        return pd.DataFrame(), chosen
    return pd.concat(pieces).sort_index(), chosen
```

Then in `scripts/run_nested_wf_validation.py`, the call `oos, spans = nested_wf_oos(...)` now yields `(K, span)` tuples; change the display line `m["spans"] = str(spans)` to `m["spans"] = str([s for (_k, s) in spans])` (keeps the prior span-only display intact).

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /Users/amv10802/Desktop/PRISM && uv run pytest tests/test_signals/test_nested_wf.py -q`
Expected: PASS (new + updated existing).

- [ ] **Step 5: Commit**

```bash
git add src/signals/ml/daily_harness/nested_wf.py tests/test_signals/test_nested_wf.py scripts/run_nested_wf_validation.py
git commit -m "feat(harness): per-fold ICIR feature filter (k_grid) in nested_wf_oos"
```

---

## Task 3: Filtered-validation runner

**Files:**
- Create: `scripts/run_icir_filter_validation.py`
- Test: `tests/test_signals/test_pipeline_eval.py`

**Interfaces:**
- Consumes: `build_combined_feature_library`, `regime_posterior_panel`/`augment_with_regime`, `build_pooled_dataset`, `nested_wf_oos(k_grid=...)`, `evaluate_via_pipeline`/`evaluate_books_baseline`, `predictions_to_forecast`, `metrics.sharpe`.
- Produces: `format_filter_table(rows)` + `run_filter_validation(fs, symbols, k_grid=(50,150,None), n_outer=5) -> list[dict]` + `main()`.

- [ ] **Step 1: Write the failing test**

```python
# append to tests/test_signals/test_pipeline_eval.py
def test_format_filter_table():
    from scripts.run_icir_filter_validation import format_filter_table
    rows = [
        {"label": "books", "net_sharpe": 0.74, "net_ci": (-0.1, 1.6), "mean_turnover": 0.99,
         "cagr": 0.21, "max_dd": -0.47, "choices": "—"},
        {"label": "linear (regime, IC-filtered)", "net_sharpe": 0.31, "net_ci": (-0.6, 1.2),
         "mean_turnover": 0.55, "cagr": 0.04, "max_dd": -0.27, "choices": "[(50,42),(150,42)]"},
    ]
    md = format_filter_table(rows)
    assert "books" in md and "net Sharpe" in md and "(K,span)" in md and "0.31" in md
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /Users/amv10802/Desktop/PRISM && uv run pytest tests/test_signals/test_pipeline_eval.py::test_format_filter_table -q`
Expected: FAIL — `ModuleNotFoundError: scripts.run_icir_filter_validation`.

- [ ] **Step 3: Implement**

```python
# scripts/run_icir_filter_validation.py
"""IC-filtered nested-WF validation: regime ML with per-fold ICIR feature filtering vs books,
at $25K (cvx + empirical). Reports the per-fold (K, span) choices — if the inner CV mostly
keeps K=None, the filter didn't help.

Usage: uv run python scripts/run_icir_filter_validation.py --start 2020-09-01 --end 2026-06-26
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

EVAL_KW = dict(sizer="cvx", cost_model="empirical", cost_nav=25_000, participation_cap=0.10)
SPANS = [1, 5, 10, 21, 42]
K_GRID = (50, 150, None)


def format_filter_table(rows: list[dict]) -> str:
    head = (
        "| config | net Sharpe | net 95% CI | turnover | CAGR | MaxDD | per-fold (K,span) |\n"
        "|---|--:|--:|--:|--:|--:|---|\n"
    )
    body = ""
    for r in rows:
        lo, hi = r["net_ci"]
        body += (
            f"| {r['label']} | {r['net_sharpe']:.3f} | [{lo:.2f}, {hi:.2f}] | "
            f"{r['mean_turnover']:.3f} | {r['cagr']:.2%} | {r['max_dd']:.2%} | {r.get('choices', '—')} |\n"
        )
    return head + body


def run_filter_validation(fs, symbols, k_grid=K_GRID, n_outer: int = 5) -> list[dict]:
    base = build_combined_feature_library(fs)
    rp = fs.log_returns_panel(1)
    vp = fs.parkinson_vol_panel(21)
    post = regime_posterior_panel(fs, symbols)
    rows: list[dict] = []
    first_oos = None
    for model in ("linear", "gbt"):
        lib = augment_with_regime(base, post, symbols, interactions=(model == "linear"))
        X, y = build_pooled_dataset(lib, rp, h=1, target="vol_scaled", vol_panel=vp)
        oos, choices = nested_wf_oos(X, y, rp, model=model, spans=SPANS, n_outer=n_outer, k_grid=k_grid)
        if oos.empty:
            continue
        first_oos = oos.index.min() if first_oos is None else min(first_oos, oos.index.min())
        m = evaluate_via_pipeline(fs, symbols, oos, **EVAL_KW)
        m["label"] = f"{model} (regime, IC-filtered)"
        m["choices"] = str(choices)
        rows.append(m)
    if first_oos is not None:
        bk = evaluate_books_baseline(fs, symbols, first_oos, **EVAL_KW)
        bk["label"] = "books (cvx, empirical $25K)"
        rows = [bk] + rows
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2020-09-01")
    p.add_argument("--end", default="2026-06-26")
    p.add_argument("--n-outer", type=int, default=5)
    args = p.parse_args()
    fs = FeatureStore(DataStore(str(DB_PATH)), DEFAULT_SYMBOLS, args.start, args.end)
    rows = run_filter_validation(fs, DEFAULT_SYMBOLS, n_outer=args.n_outer)
    print(f"\n## IC-filtered validation @ $25K ({args.start} -> {args.end})\n\n{format_filter_table(rows)}")
    print("\n> Per-fold ICIR filter (K,span) selected by inner CV. If K=None dominates, filter didn't help.")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /Users/amv10802/Desktop/PRISM && uv run pytest tests/test_signals/test_pipeline_eval.py -q`
Expected: PASS (hermetic formatter; `run_filter_validation`/`main` exercised in Task 4).

- [ ] **Step 5: Commit**

```bash
git add scripts/run_icir_filter_validation.py tests/test_signals/test_pipeline_eval.py
git commit -m "feat(harness): IC-filtered nested-WF validation runner"
```

---

## Task 4: Run the filtered validation + overlay + results doc

**Files:** Create `docs/research/2026-06-28-icir-filter-results.md` (operational).

- [ ] **Step 1: Run the filtered validation (background — cvx + empirical + ICIR ranking, ~40–60 min)**

Run:
```
cd /Users/amv10802/Desktop/PRISM && uv run python scripts/run_icir_filter_validation.py --start 2020-09-01 --end 2026-06-26 --n-outer 5 2>&1 | grep -vE "RuntimeWarning|getattr|divide by zero|RegimeHMM|UserWarning|warnings.warn|ConstantInput|spearmanr|min state occupancy|retaining previous" | tee /tmp/icir_filter.txt
```
Expected: a table — books + linear/gbt (regime, IC-filtered) — net Sharpe, CI, turnover, CAGR, MaxDD, and the **per-fold (K, span)** choices.

- [ ] **Step 2: Overlay on the filtered ML**

Run the placebo-controlled overlay with the filter active by editing a one-off invocation of `scripts/run_overlay_test.py`'s logic with `nested_wf_oos(..., k_grid=(50,150,None))` (or temporarily set its `nested_wf_oos` call's `k_grid`), at $25K. Capture corr(ML,books), 50/50 + inv-vol blend Sharpe, and the noise placebo.

- [ ] **Step 3: Interpret per the backtest checklist (Rule 3/4)**

Answer explicitly: (1) Did the inner CV actually **pick a filtered K** (50/150) per fold, or default to **K=None** (filter not helping)? (2) Did filtering **lift the standalone** vs the un-filtered 0.264, and how far toward the books' 0.742? (3) Did the (stronger?) filtered signal **diversify** better (overlay)? Checklist: causality (ICIR train-only, per-fold (K,span), embargo), cost realism (cvx + empirical $25K), sample size (per-fold dist + CI), regime coverage. Don't celebrate the mean — require fold-consistency. State the honest verdict.

- [ ] **Step 4: Write the results doc**

Create `docs/research/2026-06-28-icir-filter-results.md`: the table, the per-fold (K,span) choices, the standalone lift (or not), the overlay result, the checklist interpretation, IS/OOS status, holdout-untouched (Rule 7). If the filter helped, note meta-labeling on the filtered signal as the next cycle; if not, note that signal concentration is exhausted and the ceiling is data.

- [ ] **Step 5: Commit**

```bash
git add docs/research/2026-06-28-icir-filter-results.md
git commit -m "docs(research): causal per-fold ICIR feature filter results"
```

---

## Self-Review

**1. Spec coverage:**
- §3.1 feature ICIR ranker (train-only) → Task 1. ✓
- §3.2 nested_wf_oos k_grid extension (per-fold rank + joint (K,span) inner selection; record (K,span)) → Task 2. ✓
- D3 K-grid (50,150,None) experiment; function default (None,) bit-exact → Task 2 (default) + Task 3 (runner passes (50,150,None)). ✓
- §3.3 runner ($25K, EVAL_KW for ML+books) + overlay → Tasks 3, 4. ✓
- D1 ICIR rank, D2 per-fold (K,span) by inner CV, D5 linear+gbt → Tasks 1/2/3. ✓
- §4 verdict (per-fold choices, standalone lift, overlay, fold CIs) → Task 4. ✓
- Causality guardrail (train-only ICIR, per-fold selection, no global tuning) → Task 1/2 + Task 4 interpretation. ✓

**2. Placeholder scan:** No TBD/"handle edge cases"/"similar to Task N"; every code step complete. Task 4 Step 2's overlay is described concretely (reuse run_overlay_test logic with k_grid). ✓

**3. Type consistency:** `feature_icir(X_train, y_train) -> pd.Series` (Task 1) used by `nested_wf_oos` (Task 2). `nested_wf_oos(..., k_grid=(None,)) -> (panel, list[(K,span)])` (Task 2) — return type changed from `list[int]`; the existing test and `run_nested_wf_validation` consumer are both updated in Task 2 (no stale `list[int]` consumers left). `run_filter_validation`/`format_filter_table` (Task 3) consume the new return + the existing `evaluate_*` signatures. `EVAL_KW`/`SPANS`/`K_GRID` consistent. ✓

**Known follow-ups (not blocking):**
- `feature_icir` is a monotone proxy of Spearman ICIR (mean-product of within-date z-scored ranks) — exact constant doesn't affect ranking; documented.
- Task 4 Step 2 overlay-with-filter is a one-off invocation rather than a committed script — acceptable for a measurement; promote to a flag on `run_overlay_test.py` if reused.
- If the filter helps: finer K grid + ICIR-threshold variant, and meta-labeling on the filtered signal (next cycle).
