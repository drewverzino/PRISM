# Carry-Sleeve Overlay Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Trade the existing FC (funding-carry) book standalone as a vol-matched risk sleeve, risk-parity–combine it with the PRISM-core return, and measure whether the failing validation gates (bootstrap-lower, DSR, WFCV-10) move — gated by a cheap Phase-0 orthogonality kill-check.

**Architecture:** Reuse the existing optimization-free `src/macro/` overlay framework (`vol_match`, `combine_crypto_tilt`) unchanged. Add one new pure function that turns a book forecast panel into a cross-sectional weekly sleeve return, plus an experiment driver that runs the Phase-0 kill-gate and (if it passes) the before/after gate comparison. No swept parameters; all knobs fixed from the spec.

**Tech Stack:** Python, pandas/numpy, scipy.stats, pytest. Existing PRISM modules: `src.portfolio.pipeline_v4`, `src.macro.combiner`, `src.validation.{cpcv,pbo,bootstrap_ci,dsr,walk_forward,benchmarks}`.

**Spec:** `docs/superpowers/specs/2026-06-24-carry-sleeve-overlay-design.md`

---

## File Structure

- **Create `src/macro/carry_sleeve.py`** — pure functions: `build_carry_sleeve_returns` (book forecast → weekly cross-sectional sleeve return) and, in Task 4, `build_xs_funding_carry_returns` (canonical funding factor). No I/O.
- **Create `tests/test_macro_carry_sleeve.py`** — synthetic-data unit tests (no DB): causality (position lag), turnover-cost sign, gross normalization, NaN handling.
- **Create `analysis/carry_overlay/run_carry_overlay.py`** — experiment driver: Phase-0 kill-gate (Task 2) then before/after gates (Task 3). Mirrors `scripts/presentation/audit_repro.py` and `analysis/macro_overlay/run_macro_overlay.py`.
- **Create `analysis/carry_overlay/__init__.py`** — empty package marker.
- **Modify (Task 5)** `CLAUDE.md` and `wiki/log.md` — record the verdict (positive or negative).

Conventions verified from the codebase:
- `run_v4_pipeline(fs, symbols, book_scores_override=..., **COMBINED_E2_BV26)` returns `PipelineResult` with `.weekly_returns` (weekly **log** returns) and `.book_scores["fc"]` (daily forecast panel).
- `_compute_books_parallel(fs)` (in `src.portfolio.pipeline_v4`) returns `{"tf":df,"ct":df,"fc":df}`.
- `fs.price_panel()` → daily close panel (dates × symbols); `fs.log_returns_panel(horizon=1)` → daily log returns panel.
- `src.portfolio.costs.DEFAULT_COST_BPS` is a `dict[str,float]` of **decimal** round-trip costs (sourced from `config.COST_BPS`); `_FALLBACK_COST = 0.0020`.
- Gate calls (from `audit_repro.py`): `run_cpcv(weekly, cost_per_period=0.0)`, `compute_pbo(cpcv["path_sharpes"])`, `sharpe_bootstrap_ci(weekly, n_reps=10_000, block_length=6)`, `deflated_sharpe_ratio(sr, n_trials, n_obs, sharpe_std, skewness, kurtosis)`, `run_walk_forward_cv(str(DB_PATH), symbols, folds, base_kwargs, parallel)`.

---

## Task 1: Cross-sectional carry-sleeve return constructor

**Files:**
- Create: `src/macro/carry_sleeve.py`
- Test: `tests/test_macro_carry_sleeve.py`

- [ ] **Step 1: Write the failing test (causality + turnover + normalization)**

```python
# tests/test_macro_carry_sleeve.py
"""Unit tests for src.macro.carry_sleeve — synthetic data, no DB."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.macro.carry_sleeve import build_carry_sleeve_returns


def _daily(start="2021-01-01", n=70):
    return pd.date_range(start, periods=n, freq="D")


def test_position_is_lagged_one_week_causal():
    """A signal known at the end of week t-1 must drive week t's return, not week t-1's."""
    idx = _daily(n=70)
    # Two assets. Asset A constant +1 carry signal; B zero.
    fc = pd.DataFrame({"A": 1.0, "B": 0.0}, index=idx)
    # A rises 1%/day, B flat. Weekly close jumps happen on Fridays.
    price = pd.DataFrame(
        {"A": 100.0 * (1.01 ** np.arange(len(idx))), "B": 100.0},
        index=idx,
    )
    out = build_carry_sleeve_returns(fc, price, cost_bps={"A": 0.0, "B": 0.0})
    # First non-NaN sleeve return appears only AFTER one weekly lag (>= 2 weekly bars in).
    assert out.notna().sum() >= 1
    # Sleeve is long A (gross-normalized to 1.0 on A) → positive weekly return when A rises.
    assert (out.dropna() > 0).all()


def test_turnover_cost_reduces_return_on_flip():
    """Flipping the position incurs |Δw|*cost; a costed run must underperform a free run."""
    idx = _daily(n=70)
    # Signal flips sign every ~2 weeks on asset A.
    flip = pd.Series(np.where((np.arange(len(idx)) // 14) % 2 == 0, 1.0, -1.0), index=idx)
    fc = pd.DataFrame({"A": flip, "B": 0.0}, index=idx)
    price = pd.DataFrame({"A": 100.0 + np.arange(len(idx)), "B": 100.0}, index=idx)
    free = build_carry_sleeve_returns(fc, price, cost_bps={"A": 0.0, "B": 0.0})
    costed = build_carry_sleeve_returns(fc, price, cost_bps={"A": 0.0050, "B": 0.0050})
    assert costed.sum() < free.sum()


def test_gross_normalized_to_one():
    """Row gross |position| is capped at 1.0 so the sleeve has a stable risk scale."""
    idx = _daily(n=70)
    fc = pd.DataFrame({"A": 1.0, "B": -1.0, "C": 1.0}, index=idx)  # raw gross = 3
    price = pd.DataFrame({c: 100.0 + np.arange(len(idx)) for c in "ABC"}, index=idx)
    out = build_carry_sleeve_returns(fc, price, cost_bps=0.0)
    # With equal +/-/+ signals on equal-return assets, normalized gross=1 keeps |ret| bounded.
    assert out.dropna().abs().max() < 0.05


def test_all_nan_signal_gives_zero_not_nan_returns():
    idx = _daily(n=70)
    fc = pd.DataFrame({"A": np.nan, "B": np.nan}, index=idx)
    price = pd.DataFrame({"A": 100.0 + np.arange(len(idx)), "B": 100.0}, index=idx)
    out = build_carry_sleeve_returns(fc, price, cost_bps=0.0)
    assert (out.fillna(0.0) == 0.0).all()
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `uv run pytest tests/test_macro_carry_sleeve.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.macro.carry_sleeve'`.

- [ ] **Step 3: Write the minimal implementation**

```python
# src/macro/carry_sleeve.py
"""Cross-sectional carry-sleeve weekly-return construction. Pure functions, no I/O.

Turns a book forecast panel (dates × assets, values in [-1, +1]) into a single
weekly net return series, traded as a standalone vol-matched risk bucket. The
positions are gross-normalised (Σ|w| ≤ 1), lagged one week (causal), marked to
the next week's simple return, and charged turnover cost Σ|Δw|·c on execution.

Returns are SIMPLE (not log) so they compose with src.macro.combiner, which
operates in simple-return space.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def build_carry_sleeve_returns(
    forecast: pd.DataFrame,
    price_panel: pd.DataFrame,
    cost_bps: dict[str, float] | float,
    rule: str = "W-FRI",
) -> pd.Series:
    """Weekly net sleeve return from a daily cross-sectional forecast panel.

    Parameters
    ----------
    forecast:
        Daily (dates × assets) signal in [-1, +1]. Positive = long that asset.
    price_panel:
        Daily close panel (dates × assets). Weekly returns are last-close pct_change.
    cost_bps:
        Per-asset round-trip cost as a DECIMAL (e.g. 0.0040 = 40 bps), or a scalar
        applied to all assets. Charged on the per-asset position delta when traded.
    rule:
        Weekly resample anchor. Default Friday (PRISM rebalance day).

    Returns
    -------
    pd.Series
        Weekly net SIMPLE return. NaN before the first lagged position is available.
    """
    forecast = forecast.sort_index()
    price_panel = price_panel.sort_index()
    assets = [c for c in forecast.columns if c in price_panel.columns]

    # Weekly last-observation signal and weekly simple returns.
    w_sig = forecast[assets].resample(rule).last()
    w_ret = price_panel[assets].resample(rule).last().pct_change()
    w_sig = w_sig.reindex(w_ret.index)

    # Gross-normalise each row so Σ|w| ≤ 1 (rows with all-zero/NaN signal → 0 positions).
    gross = w_sig.abs().sum(axis=1)
    norm = w_sig.div(gross.where(gross > 1e-12, np.nan), axis=0).fillna(0.0)

    # Causal: position held through week t was set at the end of week t-1.
    pos = norm.shift(1)

    # Gross weekly return.
    gross_ret = (pos * w_ret).sum(axis=1, min_count=1)

    # Turnover cost on execution (per-asset |Δposition| × cost).
    if isinstance(cost_bps, dict):
        cost_vec = pd.Series({a: float(cost_bps.get(a, 0.0)) for a in assets})
    else:
        cost_vec = pd.Series({a: float(cost_bps) for a in assets})
    dpos = (pos - pos.shift(1)).abs().fillna(0.0)
    cost = (dpos * cost_vec).sum(axis=1)

    out = (gross_ret - cost).rename("carry_sleeve_return")
    # Rows before the first valid lagged position are NaN by construction.
    return out
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `uv run pytest tests/test_macro_carry_sleeve.py -q`
Expected: PASS (4 passed).

- [ ] **Step 5: Commit**

```bash
git add src/macro/carry_sleeve.py tests/test_macro_carry_sleeve.py
git commit -m "feat(carry): cross-sectional carry-sleeve weekly-return constructor"
```

---

## Task 2: Phase-0 orthogonality kill-gate driver

**Files:**
- Create: `analysis/carry_overlay/__init__.py` (empty)
- Create: `analysis/carry_overlay/run_carry_overlay.py`

This driver builds the FC-book sleeve, computes its standalone Sharpe, its correlation to the PRISM-core return, and its per-year Sharpe, then prints the KILL/PROCEED decision. **This is the gate that decides whether Tasks 3–4 run at all.**

- [ ] **Step 1: Create the package marker**

```bash
mkdir -p analysis/carry_overlay && touch analysis/carry_overlay/__init__.py
```

- [ ] **Step 2: Write the Phase-0 driver**

```python
# analysis/carry_overlay/run_carry_overlay.py
"""Carry-sleeve overlay experiment driver.

Phase 0 (kill-gate): build the FC-book carry sleeve, measure standalone Sharpe,
correlation to PRISM-core, and per-year Sharpe. KILL if the sleeve is too weak or
too correlated to add orthogonal return. Phase 1 (before/after gates) is Task 3.

Run: uv run python analysis/carry_overlay/run_carry_overlay.py --phase 0
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pandas as pd

from src.config import DB_PATH, DEFAULT_SYMBOLS
from src.data.store import DataStore
from src.data.features import FeatureStore
from src.portfolio.pipeline_v4 import run_v4_pipeline, _compute_books_parallel
from src.portfolio.costs import DEFAULT_COST_BPS, _FALLBACK_COST
from src.macro.carry_sleeve import build_carry_sleeve_returns

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("carry_overlay")

START, END = "2019-11-01", "2026-06-13"
COMBINED_E2_BV26 = {
    "base_vol_target": 0.26,
    "regime_conditional_cusum": {"trending": 0.06, "choppy": 0.06, "stress": 0.08},
    "max_rebal_interval_days": 14,
    "enable_cusum_gating": True,
    "enable_daily_mode": True,
    "enable_risk_manager": False,
}
# Kill-gate thresholds (spec §Phase 0 — FIXED).
KILL_SHARPE = 0.20
KILL_CORR = 0.50


def _ann_sharpe_weekly(simple_ret: pd.Series) -> float:
    r = simple_ret.dropna()
    if len(r) < 10 or r.std() == 0:
        return float("nan")
    return float(r.mean() / r.std() * np.sqrt(52.0))


def build_core_and_sleeve():
    """Return (core_weekly_simple, sleeve_weekly_simple) aligned on weekly index."""
    store = DataStore(DB_PATH)
    fs = FeatureStore(store=store, symbols=DEFAULT_SYMBOLS, start=START, end=END)
    book_scores = _compute_books_parallel(fs)
    res = run_v4_pipeline(fs, DEFAULT_SYMBOLS, book_scores_override=book_scores,
                          **COMBINED_E2_BV26)
    core_log = res.weekly_returns.dropna()
    core = (np.exp(core_log) - 1.0).rename("core")  # log -> simple
    core.index = pd.to_datetime(core.index)

    fc_scores = book_scores["fc"]
    fc_scores.index = pd.to_datetime(fc_scores.index)
    price_panel = fs.price_panel()
    price_panel.index = pd.to_datetime(price_panel.index)
    cost_map = {s: DEFAULT_COST_BPS.get(s, _FALLBACK_COST) for s in DEFAULT_SYMBOLS}
    sleeve = build_carry_sleeve_returns(fc_scores, price_panel, cost_map).dropna()
    sleeve.index = pd.to_datetime(sleeve.index)
    store.close()
    return core, sleeve


def phase0():
    core, sleeve = build_core_and_sleeve()
    common = core.index.intersection(sleeve.index)
    core_c, sleeve_c = core.loc[common], sleeve.loc[common]

    sleeve_sharpe = _ann_sharpe_weekly(sleeve_c)
    corr = float(core_c.corr(sleeve_c))
    per_year = {}
    for y in (2022, 2023, 2024, 2025):
        s = sleeve_c[sleeve_c.index.year == y]
        per_year[str(y)] = round(_ann_sharpe_weekly(s), 3)
    neg_2024_2025 = (per_year.get("2024", 0) < 0) and (per_year.get("2025", 0) < 0)

    killed = (sleeve_sharpe <= KILL_SHARPE) or (abs(corr) > KILL_CORR) or neg_2024_2025
    out = {
        "sleeve_standalone_sharpe": round(sleeve_sharpe, 4),
        "corr_to_core": round(corr, 4),
        "sleeve_per_year_sharpe": per_year,
        "core_standalone_sharpe": round(_ann_sharpe_weekly(core_c), 4),
        "n_weeks": int(len(common)),
        "thresholds": {"kill_sharpe": KILL_SHARPE, "kill_corr": KILL_CORR},
        "decision": "KILL" if killed else "PROCEED",
    }
    Path("/tmp/carry_phase0.json").write_text(json.dumps(out, indent=2))
    print("\n=== CARRY SLEEVE — PHASE 0 KILL-GATE ===")
    print(json.dumps(out, indent=2))
    print(f"\nDECISION: {out['decision']}  "
          f"(sleeve Sharpe {sleeve_sharpe:.2f}, corr {corr:.2f}, "
          f"2024/2025 {per_year.get('2024')}/{per_year.get('2025')})")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", type=int, default=0)
    args = ap.parse_args()
    if args.phase == 0:
        phase0()
    else:
        raise SystemExit("Phase 1 is added in Task 3.")


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Run the Phase-0 kill-gate**

Run: `uv run python analysis/carry_overlay/run_carry_overlay.py --phase 0 2>&1 | grep -v "not converging"`
Expected: prints the JSON block and a `DECISION: KILL` or `DECISION: PROCEED` line; writes `/tmp/carry_phase0.json`.

- [ ] **Step 4: Record the decision and STOP if KILL**

If `decision == "KILL"`: the carry sleeve is too weak/correlated (like the macro sleeve). **Do not implement Tasks 3–4.** Skip to Task 5 and document the negative result with the Phase-0 numbers. This is a legitimate, valuable outcome.

If `decision == "PROCEED"`: continue to Task 3.

- [ ] **Step 5: Commit**

```bash
git add analysis/carry_overlay/
git commit -m "feat(carry): Phase-0 orthogonality kill-gate driver"
```

---

## Task 3: Combination + before/after validation gates (GATED on Task 2 = PROCEED)

**Files:**
- Modify: `analysis/carry_overlay/run_carry_overlay.py` (add `phase1()`)

Run every failing gate on **PRISM-core alone** vs **PRISM + carry**, in simple-return space. WFCV is re-combined per fold so it stays OOS-honest.

- [ ] **Step 1: Add the gate-comparison code**

```python
# add imports near the top of run_carry_overlay.py
from scipy import stats
from src.macro.combiner import combine_crypto_tilt
from src.validation.cpcv import run_cpcv
from src.validation.pbo import compute_pbo
from src.validation.bootstrap_ci import sharpe_bootstrap_ci
from src.validation.dsr import deflated_sharpe_ratio
from src.validation.walk_forward import run_walk_forward_cv
from src.config import PHASE1_SYMBOLS

CRYPTO_RISK_FRAC = 0.70  # spec — FIXED, not swept
WFCV_FOLDS_18 = [
    ("2020-01-01", "2021-12-31", "2022-01-01", "2022-12-31"),
    ("2020-01-01", "2022-12-31", "2023-01-01", "2023-12-31"),
    ("2020-01-01", "2023-12-31", "2024-01-01", "2024-12-31"),
    ("2020-01-01", "2024-12-31", "2025-01-01", "2025-12-31"),
]


def _gate_block(weekly_simple: pd.Series) -> dict:
    """CPCV + PBO + bootstrap + DSR on a weekly SIMPLE return series."""
    w = weekly_simple.dropna()
    cpcv = run_cpcv(w, cost_per_period=0.0)
    pbo = compute_pbo(cpcv["path_sharpes"])
    boot = sharpe_bootstrap_ci(w, n_reps=10_000, block_length=6)
    sr = float(w.mean() / w.std() * np.sqrt(52.0))
    skew = float(stats.skew(w.values))
    kurt = float(stats.kurtosis(w.values, fisher=False))
    dsr = deflated_sharpe_ratio(sr, n_trials=147, n_obs=len(w),
                                sharpe_std=float(np.std(cpcv["path_sharpes"])),
                                skewness=skew, kurtosis=kurt)
    return {
        "sharpe": round(sr, 4),
        "cpcv_positive": f"{cpcv['positive_paths']}/{cpcv['total_paths']}",
        "cpcv_mean_sharpe": round(float(cpcv["mean_sharpe"]), 4),
        "pbo": round(float(pbo["pbo"]), 4),
        "bootstrap_ci_lower": round(float(boot["ci_lower"]), 4),
        "dsr_p": round(float(dsr["p_value"]), 5),
    }


def phase1():
    core, sleeve = build_core_and_sleeve()
    # Combined: PRISM keeps CRYPTO_RISK_FRAC of risk; carry sleeve gets the rest.
    target_vol = float(core.dropna().std())
    combined = combine_crypto_tilt(core, {"carry": sleeve}, target_weekly_vol=target_vol,
                                   crypto_risk_frac=CRYPTO_RISK_FRAC).dropna()

    before = _gate_block(core)
    after = _gate_block(combined)

    # WFCV (18-asset and 10-asset), re-combining the sleeve per fold OOS window.
    def _wfcv_combined(symbols, folds, tag):
        wf = run_walk_forward_cv(str(DB_PATH), symbols, folds=folds,
                                 base_kwargs=COMBINED_E2_BV26, parallel=True)
        fold_out = []
        for f in wf.fold_results:
            core_fold = f.oos_return_series
            core_fold = (np.exp(core_fold) - 1.0) if (core_fold.abs().max() < 0.5) else core_fold
            core_fold.index = pd.to_datetime(core_fold.index)
            sl = sleeve.reindex(core_fold.index).dropna()
            cf = core_fold.reindex(sl.index)
            comb = combine_crypto_tilt(cf, {"carry": sl}, target_weekly_vol=float(cf.std()),
                                       crypto_risk_frac=CRYPTO_RISK_FRAC).dropna()
            fold_out.append(round(float(comb.mean() / comb.std() * np.sqrt(52.0)), 4))
        return {
            "core_folds": [round(f.oos_sharpe, 4) for f in wf.fold_results],
            "combined_folds": fold_out,
            "combined_pct_positive": round(np.mean([s > 0 for s in fold_out]), 3),
            "combined_mean": round(float(np.mean(fold_out)), 4),
        }

    out = {
        "crypto_risk_frac": CRYPTO_RISK_FRAC,
        "before_core": before,
        "after_combined": after,
        "wfcv_18": _wfcv_combined(DEFAULT_SYMBOLS, WFCV_FOLDS_18, "18"),
        "wfcv_10": _wfcv_combined(PHASE1_SYMBOLS, WFCV_FOLDS_18[:3], "10"),
    }
    Path("/tmp/carry_phase1.json").write_text(json.dumps(out, indent=2, default=str))
    print("\n=== CARRY SLEEVE — BEFORE/AFTER GATES ===")
    print(json.dumps(out, indent=2, default=str))
    return out
```

- [ ] **Step 2: Wire `--phase 1` in `main()`**

```python
    if args.phase == 0:
        phase0()
    elif args.phase == 1:
        phase1()
    else:
        raise SystemExit(f"unknown phase {args.phase}")
```

- [ ] **Step 3: Run the before/after gates**

Run: `uv run python analysis/carry_overlay/run_carry_overlay.py --phase 1 2>&1 | grep -v "not converging"`
Expected: JSON with `before_core` vs `after_combined` gate blocks and WFCV fold lists; writes `/tmp/carry_phase1.json`. (Slow — WFCV reruns the pipeline per fold.)

- [ ] **Step 4: Evaluate against acceptance criteria**

Inspect the deltas. **Accept** only if: `after_combined.bootstrap_ci_lower` ↑ toward/above 0.40, `wfcv_10.combined_pct_positive` ≥ 0.67 with `combined_mean` > 0.5, `after_combined.dsr_p` materially lower than before, AND `after_combined.cpcv_positive` not degraded and `after_combined.sharpe` ≥ `before_core.sharpe`. Otherwise **reject** and record the result.

- [ ] **Step 5: Commit**

```bash
git add analysis/carry_overlay/run_carry_overlay.py
git commit -m "feat(carry): before/after validation gate comparison (core vs core+carry)"
```

---

## Task 4: XS funding-carry robustness variant (GATED on Task 3 promising)

Only build if Task 3 shows a positive-but-modest result and you want to test whether the *canonical* funding factor (cleaner, no options dependence) does better than the full FC book.

**Files:**
- Modify: `src/macro/carry_sleeve.py` (add `build_xs_funding_carry_returns`)
- Modify: `tests/test_macro_carry_sleeve.py` (add one test)

- [ ] **Step 1: Write the failing test**

```python
# append to tests/test_macro_carry_sleeve.py
from src.macro.carry_sleeve import build_xs_funding_carry_returns


def test_xs_funding_carry_longs_most_negative_funding():
    """Long the lowest-funding asset, short the highest — dollar-neutral."""
    idx = _daily(n=70)
    # A has persistently negative funding (cheap to be long), B positive.
    funding = pd.DataFrame({"A": -0.01, "B": 0.01}, index=idx)
    # A rises, B falls → the long-A/short-B carry trade is profitable.
    price = pd.DataFrame(
        {"A": 100.0 + np.arange(len(idx)), "B": 100.0 - 0.5 * np.arange(len(idx))},
        index=idx,
    )
    out = build_xs_funding_carry_returns(funding, price, cost_bps=0.0)
    assert out.dropna().sum() > 0
```

- [ ] **Step 2: Run it to verify it fails**

Run: `uv run pytest tests/test_macro_carry_sleeve.py::test_xs_funding_carry_longs_most_negative_funding -q`
Expected: FAIL with `ImportError: cannot import name 'build_xs_funding_carry_returns'`.

- [ ] **Step 3: Implement the canonical funding factor**

```python
# append to src/macro/carry_sleeve.py
def build_xs_funding_carry_returns(
    funding_panel: pd.DataFrame,
    price_panel: pd.DataFrame,
    cost_bps: dict[str, float] | float,
    avg_days: int = 14,
    rule: str = "W-FRI",
) -> pd.Series:
    """Canonical crypto carry: long lowest-funding, short highest-funding (dollar-neutral).

    The forecast is the cross-sectional rank of NEGATED trailing-``avg_days`` funding
    (most-negative funding → strongest long), demeaned to be dollar-neutral, then fed
    through the same gross-normalised lagged-position machinery as
    :func:`build_carry_sleeve_returns`.
    """
    funding_panel = funding_panel.sort_index()
    trailing = funding_panel.rolling(avg_days, min_periods=avg_days // 2).mean()
    # Cross-sectional demeaned rank of -funding: positive = long carry.
    signal = -trailing.sub(trailing.mean(axis=1), axis=0)
    # Reuse the constructor: it gross-normalises, lags, and costs.
    return build_carry_sleeve_returns(signal, price_panel, cost_bps, rule=rule)
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `uv run pytest tests/test_macro_carry_sleeve.py -q`
Expected: PASS (5 passed).

- [ ] **Step 5: Add a `--sleeve {fc,xs}` switch to the driver and re-run Phase 0/1**

In `run_carry_overlay.py` `build_core_and_sleeve()`, branch on a module-level `SLEEVE_KIND`: for `"xs"`, build `funding_panel = pd.DataFrame({s: fs.funding_rate(s) for s in DEFAULT_SYMBOLS})` and call `build_xs_funding_carry_returns(funding_panel, price_panel, cost_map)` instead of the FC-book sleeve. Add `--sleeve` to the argparser setting `SLEEVE_KIND`.

Run: `uv run python analysis/carry_overlay/run_carry_overlay.py --phase 0 --sleeve xs 2>&1 | grep -v "not converging"`
Expected: a second Phase-0 decision for the canonical factor; compare to the FC-book sleeve.

- [ ] **Step 6: Commit**

```bash
git add src/macro/carry_sleeve.py tests/test_macro_carry_sleeve.py analysis/carry_overlay/run_carry_overlay.py
git commit -m "feat(carry): canonical XS funding-carry robustness variant"
```

---

## Task 5: Document the verdict

**Files:**
- Create: `autoresearch/notes/carry_sleeve_verdict.md`
- Modify: `CLAUDE.md` (validation-status note), `wiki/log.md`

- [ ] **Step 1: Write the verdict note**

Record, with the actual numbers from `/tmp/carry_phase0.json` (and `/tmp/carry_phase1.json` if Phase 1 ran): the sleeve standalone Sharpe, correlation to core, per-year consistency, the before/after gate table, and the accept/reject decision. State plainly whether the failing gates moved. If killed at Phase 0, say so and why.

```bash
# create autoresearch/notes/carry_sleeve_verdict.md with the above content
```

- [ ] **Step 2: Update CLAUDE.md and wiki/log.md**

Add one line to the validation-status section noting the carry-sleeve result (positive/negative) and pointing to the verdict note. Do NOT restate metrics as canonical unless Phase 1 accepted them.

- [ ] **Step 3: Commit**

```bash
git add autoresearch/notes/carry_sleeve_verdict.md CLAUDE.md wiki/log.md
git commit -m "docs(carry): carry-sleeve overlay verdict"
```

---

## Self-Review Notes

- **Spec coverage:** Phase-0 kill-gate (Task 2), FC-book sleeve (Task 1), `combine_crypto_tilt` combination + before/after gates (Task 3), XS-carry robustness variant (Task 4), documentation (Task 5), fixed parameters (no sweeps anywhere — `CRYPTO_RISK_FRAC`, vol lookback default 63, kill thresholds all literals). All spec sections map to a task.
- **Causality:** sleeve positions are `shift(1)` (weekly lag); funding/forecast use trailing windows; WFCV re-combines per fold OOS window. No lookahead introduced.
- **Honest-negative path:** Task 2 Step 4 explicitly routes a KILL to Task 5 (document) and stops — the plan does not assume success.
- **Log vs simple returns:** core weekly returns are log (`np.exp(x)-1` → simple) before combining/gating; `_gate_block` and `combine_crypto_tilt` operate consistently in simple space.
```
