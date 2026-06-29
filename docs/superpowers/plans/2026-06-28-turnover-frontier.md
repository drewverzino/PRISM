# Lower-Turnover ML: Combined Pool + Turnover Frontier — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give the pooled ML model the combined slow+fast feature pool (374) and map the turnover/net-Sharpe frontier (feature-family ablation, forecast smoothing, longer-horizon target) to see whether a lower-turnover signal lets the gross edge (0.76) survive to net and clear the books (0.54).

**Architecture:** A `build_combined_feature_library` union of the 292-feature weekly registry (slow) + 82-feature daily registry (fast); a `smooth_span` EWMA knob added to the existing `evaluate_via_pipeline`; and a frontier runner that sweeps configs (one lever at a time) through the already-built real-pipeline monetization, reporting net Sharpe + turnover + zero-cost ceiling vs the books.

**Tech Stack:** Python, pandas, numpy, scikit-learn, pytest. Reuses `src/signals/ml/feature_pool/library.py`, `src/signals/ml/daily_harness/{dataset,evaluate,pipeline_eval}.py`, `src/portfolio/pipeline_v4.py`.

## Global Constraints

- **Sequencing:** Phase A (combined pool + slow/fast/combined ablation) is the headline "first fix"; Phase B (smoothing + horizon sweeps) layers on the combined baseline.
- **Feature pool:** `build_combined_feature_library(fs) = {**build_feature_library(fs), **build_daily_feature_library(fs)}` — 292 slow + 82 fast = **374**, zero name overlap (verified).
- **Signal cell:** linear / vol_scaled (the gross-edge cell). GBT gets one combined-pool run in the operational step; linear is primary.
- **Causality:** slow features already causal (`ts_standardize` shift-1); smoothing is a causal past-only EWMA; CV embargo scales to **≥ h** for longer horizons; purged walk-forward unchanged.
- **Metric:** per config — net Sharpe (+ bootstrap CI), realized turnover, and (for key cells) the zero-cost ceiling — via `evaluate_via_pipeline` (default Carver sizer, default gating).
- **Reference lines:** books net = 0.54, books zero-cost = 1.06. Win condition = ML **net** clears books **net**.
- **Locked:** no leverage change (Sharpe-invariant); no cvx-aversion knob this round; no new features beyond the union; holdout untouched.

---

## File Structure

| File | Responsibility |
|------|----------------|
| `src/signals/ml/feature_pool/library.py` (modify) | Add `build_combined_feature_library`. |
| `src/signals/ml/daily_harness/pipeline_eval.py` (modify) | Add `_smooth_predictions` + `smooth_span` param on `evaluate_via_pipeline`. |
| `scripts/run_turnover_frontier.py` (new) | `format_frontier_table` + `run_frontier` + `main` (the sweep). |
| `tests/test_signals/test_combined_library.py` (new) | Combined-library union test. |
| `tests/test_signals/test_pipeline_eval.py` (modify) | `_smooth_predictions` + frontier-table format tests. |

---

## Task 1: `build_combined_feature_library` (the first fix)

**Files:**
- Modify: `src/signals/ml/feature_pool/library.py`
- Test: `tests/test_signals/test_combined_library.py`

**Interfaces:**
- Consumes: `build_feature_library`, `build_daily_feature_library` (same module).
- Produces: `build_combined_feature_library(fs) -> dict[str, pd.DataFrame]` — union of the two libraries (374 keys, zero overlap).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_signals/test_combined_library.py
from __future__ import annotations

from src.signals.ml.feature_pool.library import (
    build_combined_feature_library,
    build_daily_feature_library,
    build_feature_library,
)
from src.signals.ml.feature_pool.registry import REGISTRY
from src.signals.ml.feature_pool.registry_daily import DAILY_REGISTRY


def test_registries_disjoint():
    slow = {r.name for r in REGISTRY}
    fast = {r.name for r in DAILY_REGISTRY}
    assert slow & fast == set(), "slow/fast registries must have no name collisions"


def test_combined_library_is_union(fs):
    # `fs` is the module-scoped synthetic FeatureStore from tests/test_signals/conftest.py
    slow = build_feature_library(fs)
    fast = build_daily_feature_library(fs)
    combined = build_combined_feature_library(fs)
    assert set(combined) == set(slow) | set(fast)
    assert len(combined) == len(slow) + len(fast)
    # every panel is (dates x assets) with the store's symbols
    cols = set(fs._symbols)
    for name, panel in combined.items():
        assert set(panel.columns) == cols, name
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /Users/amv10802/Desktop/PRISM && uv run pytest tests/test_signals/test_combined_library.py -q`
Expected: FAIL — `ImportError: cannot import name 'build_combined_feature_library'`.

- [ ] **Step 3: Implement**

```python
# add to src/signals/ml/feature_pool/library.py
def build_combined_feature_library(fs) -> dict[str, pd.DataFrame]:
    """Union of the slow (weekly REGISTRY, multi-horizon) and fast (daily DAILY_REGISTRY,
    intraday + short-horizon) feature libraries: 292 + 82 = 374 causal (dates x assets)
    panels, zero name overlap. Slow features make pooled predictions persist (lower
    turnover); fast features carry the short-horizon signal. Used by the turnover-frontier
    experiment as the default pool.
    """
    return {**build_feature_library(fs), **build_daily_feature_library(fs)}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /Users/amv10802/Desktop/PRISM && uv run pytest tests/test_signals/test_combined_library.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/signals/ml/feature_pool/library.py tests/test_signals/test_combined_library.py
git commit -m "feat(ml): build_combined_feature_library (292 slow + 82 fast = 374)"
```

---

## Task 2: `smooth_span` (EWMA forecast smoothing) in `evaluate_via_pipeline`

**Files:**
- Modify: `src/signals/ml/daily_harness/pipeline_eval.py`
- Test: `tests/test_signals/test_pipeline_eval.py`

**Interfaces:**
- Produces: `_smooth_predictions(pred_panel: pd.DataFrame, span: int) -> pd.DataFrame` (causal EWMA; `span<=1` is identity) and a new `smooth_span: int = 1` parameter on `evaluate_via_pipeline(fs, symbols, pred_panel, smooth_span=1, **pipeline_kwargs)` applied **before** `predictions_to_forecast`.

- [ ] **Step 1: Write the failing test**

```python
# append to tests/test_signals/test_pipeline_eval.py
def test_smooth_predictions():
    import numpy as np
    import pandas as pd
    from src.signals.ml.daily_harness.pipeline_eval import _smooth_predictions
    dates = pd.date_range("2022-01-01", periods=20).strftime("%Y-%m-%d").tolist()
    rng = np.random.default_rng(0)
    pred = pd.DataFrame(rng.normal(0, 1, (20, 3)), index=dates, columns=["A", "B", "C"])
    # span<=1 is identity
    pd.testing.assert_frame_equal(_smooth_predictions(pred, 1), pred)
    # span>1 reduces day-to-day churn
    sm = _smooth_predictions(pred, 5)
    assert sm.shape == pred.shape
    assert sm.diff().abs().mean().mean() < pred.diff().abs().mean().mean()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /Users/amv10802/Desktop/PRISM && uv run pytest tests/test_signals/test_pipeline_eval.py::test_smooth_predictions -q`
Expected: FAIL — `ImportError: cannot import name '_smooth_predictions'`.

- [ ] **Step 3: Implement**

Add the helper near `predictions_to_forecast` in `pipeline_eval.py`:

```python
def _smooth_predictions(pred_panel: pd.DataFrame, span: int) -> pd.DataFrame:
    """Causal EWMA smoothing of the prediction panel along time (past-only).

    ``span <= 1`` returns the panel unchanged. Larger spans damp day-to-day signal
    noise so the downstream book re-trades less (lower turnover) at the cost of some
    responsiveness. pandas-3 ewm has no ``axis`` arg — it smooths each column (asset)
    along the row (date) index, which is what we want.
    """
    if span <= 1:
        return pred_panel
    return pred_panel.ewm(span=span, min_periods=1).mean()
```

Then change `evaluate_via_pipeline`'s signature and body. Current head:
```python
def evaluate_via_pipeline(fs, symbols, pred_panel: pd.DataFrame, **pipeline_kwargs) -> dict:
    forecast = predictions_to_forecast(pred_panel)
    oos_start = pred_panel.index.min()
```
Replace with:
```python
def evaluate_via_pipeline(fs, symbols, pred_panel: pd.DataFrame, smooth_span: int = 1, **pipeline_kwargs) -> dict:
    pred_panel = _smooth_predictions(pred_panel, smooth_span)
    forecast = predictions_to_forecast(pred_panel)
    oos_start = pred_panel.index.min()
```
(Compute `oos_start` from the smoothed panel — same index, so unchanged; keep the rest of the function as-is.)

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /Users/amv10802/Desktop/PRISM && uv run pytest tests/test_signals/test_pipeline_eval.py -q`
Expected: PASS (new + existing; `smooth_span=1` default keeps prior behavior).

- [ ] **Step 5: Commit**

```bash
git add src/signals/ml/daily_harness/pipeline_eval.py tests/test_signals/test_pipeline_eval.py
git commit -m "feat(harness): EWMA forecast smoothing (smooth_span) in evaluate_via_pipeline"
```

---

## Task 3: Turnover-frontier runner

**Files:**
- Create: `scripts/run_turnover_frontier.py`
- Test: `tests/test_signals/test_pipeline_eval.py`

**Interfaces:**
- Consumes: `build_feature_library`, `build_daily_feature_library`, `build_pooled_dataset`, `oos_predictions`, `evaluate_via_pipeline`, `evaluate_books_baseline`.
- Produces: `format_frontier_table(rows: list[dict]) -> str` (markdown) and `run_frontier(fs, symbols, configs, n_folds=5) -> list[dict]` and `main()`.

- [ ] **Step 1: Write the failing test**

```python
# append to tests/test_signals/test_pipeline_eval.py
def test_format_frontier_table():
    from scripts.run_turnover_frontier import format_frontier_table
    rows = [
        {"label": "books (baseline)", "net_sharpe": 0.54, "net_ci": (-0.3, 1.4),
         "mean_turnover": 0.55, "zero_cost_sharpe": 1.06, "cagr": 0.10, "max_dd": -0.26},
        {"label": "combined h1 (first fix)", "net_sharpe": -0.40, "net_ci": (-1.3, 0.5),
         "mean_turnover": 1.10, "zero_cost_sharpe": 0.78, "cagr": -0.12, "max_dd": -0.5},
    ]
    md = format_frontier_table(rows)
    assert "books (baseline)" in md and "net Sharpe" in md and "zero-cost" in md and "-0.40" in md
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /Users/amv10802/Desktop/PRISM && uv run pytest tests/test_signals/test_pipeline_eval.py::test_format_frontier_table -q`
Expected: FAIL — `ModuleNotFoundError: scripts.run_turnover_frontier`.

- [ ] **Step 3: Implement**

```python
# scripts/run_turnover_frontier.py
"""Turnover/net-Sharpe frontier for the lower-turnover ML experiment.

Phase A (first fix): combined 374-feature pool + slow/fast/combined ablation.
Phase B: EWMA smoothing sweep + longer-horizon target sweep on the combined baseline.
All on linear/vol_scaled through the real pipeline; vs books net (0.54) / zero-cost (1.06).

Usage:
    uv run python scripts/run_turnover_frontier.py --start 2020-09-01 --end 2026-06-26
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
from src.signals.ml.daily_harness.evaluate import oos_predictions  # noqa: E402
from src.signals.ml.daily_harness.pipeline_eval import (  # noqa: E402
    evaluate_books_baseline,
    evaluate_via_pipeline,
)
from src.signals.ml.feature_pool.library import (  # noqa: E402
    build_daily_feature_library,
    build_feature_library,
)


def format_frontier_table(rows: list[dict]) -> str:
    head = (
        "| config | net Sharpe | net 95% CI | turnover | zero-cost | CAGR | MaxDD |\n"
        "|---|--:|--:|--:|--:|--:|--:|\n"
    )
    body = ""
    for r in rows:
        lo, hi = r["net_ci"]
        zc = r.get("zero_cost_sharpe")
        zc_s = f"{zc:.3f}" if zc is not None else "—"
        body += (
            f"| {r['label']} | {r['net_sharpe']:.3f} | [{lo:.2f}, {hi:.2f}] | "
            f"{r['mean_turnover']:.3f} | {zc_s} | {r['cagr']:.2%} | {r['max_dd']:.2%} |\n"
        )
    return head + body


def run_frontier(fs, symbols, configs: list[dict], n_folds: int = 5) -> list[dict]:
    """Each config: {label, lib in {combined,slow,fast}, h:int, smooth:int, ceiling:bool}."""
    slow = build_feature_library(fs)
    fast = build_daily_feature_library(fs)
    libs = {"combined": {**slow, **fast}, "slow": slow, "fast": fast}
    rp = fs.log_returns_panel(1)
    vp = fs.parkinson_vol_panel(21)
    zero = {s: 0.0 for s in symbols}

    pred_cache: dict = {}
    def get_pred(lib_key: str, h: int):
        key = (lib_key, h)
        if key not in pred_cache:
            X, y = build_pooled_dataset(libs[lib_key], rp, h=h, target="vol_scaled", vol_panel=vp)
            pred_cache[key] = oos_predictions(X, y, model="linear", n_folds=n_folds, embargo_days=max(2, h))
        return pred_cache[key]

    rows: list[dict] = []
    first_oos = None
    for c in configs:
        pred = get_pred(c["lib"], c["h"])
        if pred.empty:
            continue
        first_oos = pred.index.min() if first_oos is None else min(first_oos, pred.index.min())
        m = evaluate_via_pipeline(fs, symbols, pred, smooth_span=c["smooth"])
        row = {"label": c["label"], **m}
        if c.get("ceiling"):
            mz = evaluate_via_pipeline(fs, symbols, pred, smooth_span=c["smooth"], cost_bps_overrides=zero)
            row["zero_cost_sharpe"] = mz["net_sharpe"]
        rows.append(row)

    if first_oos is not None:
        bk = evaluate_books_baseline(fs, symbols, first_oos)
        bkz = evaluate_books_baseline(fs, symbols, first_oos, cost_bps_overrides=zero)
        rows = [{"label": "books (baseline)", **bk, "zero_cost_sharpe": bkz["net_sharpe"]}] + rows
    return rows


# Phase A (ablation) + Phase B (smoothing sweep, horizon sweep). best-of is chosen
# operationally after inspecting these (see the results task).
CONFIGS = [
    {"label": "combined h1 (first fix)", "lib": "combined", "h": 1, "smooth": 1, "ceiling": True},
    {"label": "slow-only h1",            "lib": "slow",     "h": 1, "smooth": 1},
    {"label": "fast-only h1",            "lib": "fast",     "h": 1, "smooth": 1},
    {"label": "combined h1 smooth3",     "lib": "combined", "h": 1, "smooth": 3},
    {"label": "combined h1 smooth5",     "lib": "combined", "h": 1, "smooth": 5},
    {"label": "combined h1 smooth10",    "lib": "combined", "h": 1, "smooth": 10},
    {"label": "combined h1 smooth21",    "lib": "combined", "h": 1, "smooth": 21},
    {"label": "combined h3",             "lib": "combined", "h": 3, "smooth": 1},
    {"label": "combined h5",             "lib": "combined", "h": 5, "smooth": 1},
    {"label": "combined h7",             "lib": "combined", "h": 7, "smooth": 1},
]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2020-09-01")
    p.add_argument("--end", default="2026-06-26")
    p.add_argument("--n-folds", type=int, default=5)
    args = p.parse_args()
    fs = FeatureStore(DataStore(str(DB_PATH)), DEFAULT_SYMBOLS, args.start, args.end)
    rows = run_frontier(fs, DEFAULT_SYMBOLS, CONFIGS, n_folds=args.n_folds)
    print(f"\n## Turnover frontier ({args.start} -> {args.end})\n\n{format_frontier_table(rows)}")
    print("\n> linear/vol_scaled through the real pipeline. Win condition: net > books net (0.54).")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /Users/amv10802/Desktop/PRISM && uv run pytest tests/test_signals/test_pipeline_eval.py -q`
Expected: PASS (hermetic `format_frontier_table` test; `main`/`run_frontier` exercised in Task 4).

- [ ] **Step 5: Commit**

```bash
git add scripts/run_turnover_frontier.py tests/test_signals/test_pipeline_eval.py
git commit -m "feat(harness): turnover/net-Sharpe frontier runner (ablation + smoothing + horizon)"
```

---

## Task 4: Run the frontier on real data + results doc

**Files:** Create `docs/research/2026-06-28-turnover-frontier-results.md` (operational task).

- [ ] **Step 1: Run the frontier (background — ~15 pipeline runs, 10–20 min)**

Run:
```
cd /Users/amv10802/Desktop/PRISM && uv run python scripts/run_turnover_frontier.py --start 2020-09-01 --end 2026-06-26 --n-folds 5 2>&1 | grep -vE "RuntimeWarning|getattr|divide by zero|RegimeHMM|UserWarning|warnings.warn|ConstantInput|spearmanr" | tee /tmp/frontier.txt
```
Expected: a markdown frontier table — rows {books, combined h1 (+zero-cost), slow-only, fast-only, smooth3/5/10/21, h3/5/7}. Output otherwise pristine.

- [ ] **Step 2: Best-of**

From the table, pick the smoothing span and horizon with the highest net Sharpe on the combined pool, then run that single best-of config (and its zero-cost ceiling):
```
cd /Users/amv10802/Desktop/PRISM && uv run python -c "
import sys; sys.path.insert(0,'.')
from src.config import DB_PATH, DEFAULT_SYMBOLS
from src.data.features import FeatureStore; from src.data.store import DataStore
from scripts.run_turnover_frontier import run_frontier, format_frontier_table
fs=FeatureStore(DataStore(str(DB_PATH)),DEFAULT_SYMBOLS,'2020-09-01','2026-06-26')
cfg=[{'label':'best-of combined hH smoothS','lib':'combined','h':H,'smooth':S,'ceiling':True}]  # fill H,S from Step 1
print(format_frontier_table(run_frontier(fs,DEFAULT_SYMBOLS,cfg)))
" 2>&1 | grep -vE "RuntimeWarning|getattr|RegimeHMM|warnings.warn|ConstantInput|spearmanr|divide by zero"
```
(Replace `H,S` with the winners. Also run one GBT combined-pool point if linear is promising — change `model="linear"` to `"gbt"` in a local copy of `run_frontier`, or note it as a follow-up.)

- [ ] **Step 3: Interpret per the backtest checklist (Rule 3/4)**

Answer explicitly: (1) Did the **combined pool** lower turnover and/or lift net vs fast-only (−0.66)? Which ablation arm carries the edge? (2) Did any config's **net clear the books net (0.54)**? (3) How much of the **0.76 gross** survived to net at the lowest-turnover config? Apply the checklist: causality (combined features causal, embargo ≥ h), cost realism (real pipeline + idle cash), sample size (single OOS path → cite bootstrap CIs), regime coverage (2021 bull / 2022 bear / 2023-25). Do not celebrate a gross/IS number. State the honest verdict (recall books zero-cost 1.06 > ML zero-cost 0.76).

- [ ] **Step 4: Write the results doc**

Create `docs/research/2026-06-28-turnover-frontier-results.md` with: the frontier table(s), the Phase-A ablation read, the best-of result, the churn-vs-direction verdict, the checklist interpretation, IS/OOS status (OOS single path + CI), and confirmation the holdout was untouched (Rule 7).

- [ ] **Step 5: Commit**

```bash
git add docs/research/2026-06-28-turnover-frontier-results.md
git commit -m "docs(research): turnover frontier — combined slow+fast pool + smoothing/horizon sweeps"
```

---

## Self-Review

**1. Spec coverage:**
- §3.1 `build_combined_feature_library` → Task 1. ✓
- §3.2 slow/fast/combined ablation → Task 3 CONFIGS + Task 4. ✓
- §4.1 EWMA smoothing (`smooth_span`) → Task 2 + smoothing configs Task 3. ✓
- §4.2 longer-horizon target (embargo ≥ h) → Task 3 `get_pred(embargo_days=max(2,h))` + horizon configs. ✓
- §4.3 best-of → Task 4 Step 2. ✓
- §5 frontier deliverable (net Sharpe + turnover + zero-cost ceiling vs books) → Task 3 runner + Task 4 doc. ✓
- §6 guardrails: causality (embargo ≥ h, causal EWMA, combined features causal), reference lines (books net/zero-cost), honest framing → Tasks 3/4. ✓
- D3 GBT one run → Task 4 Step 2 note. ✓

**2. Placeholder scan:** No TBD/"handle edge cases"/"similar to Task N". Task 4 Step 2's `H,S` are intentionally operator-filled (best-of depends on Step 1 results) — that is an operational choice, not a code placeholder. ✓

**3. Type consistency:** `build_combined_feature_library(fs) -> dict` (Task 1) consumed by `run_frontier` (Task 3). `_smooth_predictions(panel, span)` + `evaluate_via_pipeline(..., smooth_span=1, **kwargs)` (Task 2) called by `run_frontier` (Task 3). `format_frontier_table(rows)` / `run_frontier(fs, symbols, configs, n_folds)` (Task 3) used by `main` + Task 4. `build_pooled_dataset(lib, rp, h=, target="vol_scaled", vol_panel=)` and `oos_predictions(X, y, model=, n_folds=, embargo_days=)` match the existing signatures. ✓

**Known follow-ups (not blocking):**
- Best-of and GBT-on-combined are operational picks in Task 4 (depend on the sweep results), not hardcoded.
- If Phase A is promising, a full smoothing×horizon grid (vs one-lever sweeps) and a cvx turnover-aversion knob become worthwhile — deferred per the spec.
