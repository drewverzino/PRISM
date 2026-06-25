#!/usr/bin/env python
"""Build notebooks/PRISM_research_walkthrough.ipynb — a runnable, source-traced
walkthrough of PRISM's analysis for the Alexei review call. No nbformat needed;
writes nbformat v4.5 JSON directly."""

from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "PRISM_research_walkthrough.ipynb"

cells: list[tuple[str, str]] = []


def md(src: str) -> None:
    cells.append(("markdown", src.strip("\n") + "\n"))


def code(src: str) -> None:
    cells.append(("code", src.strip("\n") + "\n"))


md("""
# PRISM — Honest Research Walkthrough (Alexei review)

This notebook reproduces PRISM's analysis **live from source**, so every result traces to the exact
file, function, and line that computes it. It reflects the **2026-06-24 audit + remediation**:

- ✅ **Universe selection lookahead fixed** — IC curation is now causal / point-in-time
  (`src/portfolio/pipeline_v4.py:699-701`).
- ✅ **Costs corrected** — alts costed at their real 40–60 bps (`src/portfolio/costs.py` ← `config.COST_BPS`).

**Headline honest result:** IS Sharpe ≈ **0.85** (arithmetic) / **0.70** (geometric); CPCV **15/15** positive;
PBO **0.25** (pass); bootstrap & DSR **fail** → a *real but marginal* edge — which is exactly why it is
paper-trading only. The previously documented 1.24 was ~2× inflated by the lookahead + undercosting.

Run top-to-bottom. Sections 1–3 run in ~30–60 s; sections 4 (WFCV) and 5 (cost grid) each take ~1–2 min
(they re-run the pipeline multiple times). Full written audit: `docs/presentation/audit_interview_prep.md`.
""")

code("""
import os, sys, warnings, json, logging
warnings.filterwarnings("ignore")
# Quiet the noisy HMM refit logs for a clean live demo. The regime HMM
# degenerates on this data and falls back to the previous model BY DESIGN
# (graceful degradation to the rule-based classifier) — this is a known,
# documented robustness limitation, not an error. See audit Finding 4.
for _lg in ("hmmlearn", "hmmlearn.base", "src.regime.hmm", "src.regime", "src.portfolio.pipeline_v4"):
    logging.getLogger(_lg).setLevel(logging.ERROR)
_root = os.getcwd()
if os.path.basename(_root) == "notebooks":
    _root = os.path.dirname(_root)
sys.path.insert(0, _root)

import numpy as np, pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

from src.config import DB_PATH, DEFAULT_SYMBOLS, PHASE1_SYMBOLS
from src.data.store import DataStore
from src.data.features import FeatureStore
from src.portfolio.pipeline_v4 import run_v4_pipeline, _compute_books_parallel
from src.portfolio.combiner import compute_book_ic_weights
from src.validation.cpcv import run_cpcv, _annualized_sharpe
from src.validation.pbo import compute_pbo
from src.validation.bootstrap_ci import sharpe_bootstrap_ci
from src.validation.dsr import deflated_sharpe_ratio
from src.validation.walk_forward import run_walk_forward_cv
from src.validation.benchmarks import compute_strategy_metrics

START, END = "2019-11-01", "2026-06-13"
CONFIG = dict(                                   # the v5 default 'combined_e2_bv26'
    base_vol_target=0.26,
    regime_conditional_cusum={"trending": 0.06, "choppy": 0.06, "stress": 0.08},
    max_rebal_interval_days=14,
    enable_cusum_gating=True, enable_daily_mode=True, enable_risk_manager=False,
)

store = DataStore(DB_PATH)
fs = FeatureStore(store=store, symbols=DEFAULT_SYMBOLS, start=START, end=END)
book_scores = _compute_books_parallel(fs)   # TF/CT/FC books -> src/signals/books/{tf,ct,fc}.py
print(f"Universe requested (config.DEFAULT_SYMBOLS): {len(DEFAULT_SYMBOLS)} assets")
print(f"Signal books computed: {list(book_scores.keys())}")
print("FeatureStore + books ready.")
""")

md("""
## 1. The universe selection lookahead — found & fixed

**Where:** `src/portfolio/pipeline_v4.py:699-701` + `_compute_ic_sums`. The old code chose the tradeable
universe from the **end-of-sample** IC (`col.iloc[-1]`) and applied that single fixed list across the
whole backtest — a selection lookahead that dropped the assets which only *turned out* to have low IC by
2026 (including core names LINK / DOT / LTC / ADA). The fix recomputes eligibility **causally at each
rebalance**. Below we run both and compare.
""")

code("""
# Current causal pipeline (the fix)
causal = run_v4_pipeline(fs, DEFAULT_SYMBOLS, book_scores_override=book_scores, **CONFIG)
causal_w = causal.weekly_returns.dropna()
causal_sharpe = _annualized_sharpe(causal_w.values)

# Reproduce the OLD lookahead: static full-period IC -> static end-of-sample curation
returns_panel = pd.DataFrame({s: fs.log_returns(s, 1) for s in DEFAULT_SYMBOLS})
static_ic = compute_book_ic_weights(book_scores, returns_panel, ic_horizon=7, min_obs=30)
leaked = run_v4_pipeline(fs, DEFAULT_SYMBOLS, book_scores_override=book_scores,
                         ic_weights_override=static_ic, **CONFIG)
leaked_sharpe = _annualized_sharpe(leaked.weekly_returns.dropna().values)

dropped = sorted(set(DEFAULT_SYMBOLS) - set(leaked.trading_symbols))
print("UNIVERSE SELECTION LOOKAHEAD  (pipeline_v4.py:699-701, _compute_ic_sums)")
print(f"  OLD  end-of-sample IC curation : {len(leaked.trading_symbols):>2} assets | IS Sharpe {leaked_sharpe:.3f}")
print(f"  NEW  causal point-in-time      : {len(causal.trading_symbols):>2} assets | IS Sharpe {causal_sharpe:.3f}")
print(f"  --> the lookahead inflated IS Sharpe by {100*(leaked_sharpe/causal_sharpe - 1):.0f}%")
print(f"  OLD silently dropped (with hindsight): {dropped}")
""")

md("""
## 2. Honest in-sample performance

Two Sharpe conventions live in the code — be precise about which:
- **Arithmetic, rf=0, ×√52** — `src/validation/cpcv.py:89` (`_annualized_sharpe`); used by CV / bootstrap.
- **Geometric, rf=5%** — `src/validation/benchmarks.py:157` (`compute_strategy_metrics`); the reporting Sharpe.
""")

code("""
geo = compute_strategy_metrics(np.exp(causal_w) - 1, rf_annual=0.05)
print("HONEST IS METRICS  (causal curation + proper costs)")
print(f"  Sharpe  arithmetic rf0  : {causal_sharpe:6.3f}   (cpcv.py:89)")
print(f"  Sharpe  geometric  rf5% : {geo['Sharpe Ratio']:6.3f}   (benchmarks.py:157)")
print(f"  CAGR                    : {geo['CAGR']:6.1%}")
print(f"  Max drawdown            : {geo['Max Drawdown']:6.1%}")
print(f"  Calmar                  : {geo['Calmar Ratio']:6.2f}")
print(f"  n weekly obs            : {len(causal_w)}")

# Equity curve vs BTC buy & hold
nav = causal.daily_nav / float(causal.daily_nav.iloc[0])
nav.index = pd.to_datetime(nav.index)
btc = fs.close("BTC"); btc.index = pd.to_datetime(btc.index)
btc = btc.reindex(nav.index, method="ffill"); btc = btc / float(btc.iloc[0])
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(nav.index, nav.values, label="PRISM (honest)", lw=1.8)
ax.plot(nav.index, btc.values, label="BTC buy & hold", lw=1.1, alpha=0.7)
ax.set_yscale("log"); ax.set_title("Equity curve (log scale) — causal pipeline")
ax.legend(); ax.grid(alpha=0.3); plt.tight_layout(); plt.show()
""")

md("""
## 3. Validation gates (honest verdicts)

Each gate, its value on the causal pipeline, pass/fail, and the code that computes it. Honest labels:
CPCV is **subsample stability** (no per-fold retrain — `cpcv.py:288`, `train_idx` is unused); PBO is a
**simplified approximation**, not canonical CSCV (`pbo.py` docstring). DSR uses the project's real
`sharpe_std = cpcv_std` (as in `cli.py:830`), not the function default of 1.0.
""")

code("""
cp = run_cpcv(causal_w)                                                 # cpcv.py:283
pbo = compute_pbo(cp["path_sharpes"])                                   # pbo.py:48
boot = sharpe_bootstrap_ci(causal_w, n_reps=10000, block_length=6)     # bootstrap_ci.py:43
sk = float(stats.skew(causal_w.values))
ku = float(stats.kurtosis(causal_w.values, fisher=False))
dsr = deflated_sharpe_ratio(causal_sharpe, n_trials=147, n_obs=len(causal_w),
                            sharpe_std=cp["std_sharpe"], skewness=sk, kurtosis=ku)  # dsr.py:70

gates = pd.DataFrame([
    ["CPCV % positive (subsample stability)", f"{cp['positive_paths']}/{cp['total_paths']}",
        "PASS" if cp["passed"] else "FAIL", "cpcv.py:283"],
    ["CPCV mean path Sharpe", f"{cp['mean_sharpe']:.3f} (std {cp['std_sharpe']:.3f})", "-", "cpcv.py:89"],
    ["PBO (approx, NOT canonical CSCV)", f"{pbo['pbo']:.3f}",
        "PASS" if pbo["passed"] else "FAIL", "pbo.py:48"],
    ["Bootstrap 95% CI (lower > 0.4)", f"[{boot['ci_lower']:.3f}, {boot['ci_upper']:.3f}]",
        "PASS" if boot["ci_lower"] > 0.4 else "FAIL", "bootstrap_ci.py:43"],
    [f"DSR n=147 (sharpe_std=cpcv_std={cp['std_sharpe']:.2f})", f"p={dsr['p_value']:.3f}",
        "PASS" if dsr["passed"] else "FAIL", "dsr.py:70"],
], columns=["Gate", "Value", "Verdict", "Code"])
print(gates.to_string(index=False))
print("\\nHonest read: CPCV + PBO pass; bootstrap lower bound and DSR fail -> a marginal edge at the")
print("edge of statistical significance (~330 weekly obs). This is why PRISM is paper-only.")
""")

md("""
## 4. Walk-forward — the real out-of-sample test  *(slow, ~2–3 min; runs sequentially)*

WFCV re-runs the **entire pipeline per fold** on an expanding window and scores only the unseen test
year (`src/validation/walk_forward.py`) — the strongest generalization evidence. Honest result: the
18-asset book is positive in every fold; the 10-asset Phase-1 book fails.
""")

code("""
FOLDS18 = [("2020-01-01", "2021-12-31", "2022-01-01", "2022-12-31"),
           ("2020-01-01", "2022-12-31", "2023-01-01", "2023-12-31"),
           ("2020-01-01", "2023-12-31", "2024-01-01", "2024-12-31"),
           ("2020-01-01", "2024-12-31", "2025-01-01", "2025-12-31")]
# parallel=False -> sequential, no ProcessPoolExecutor (bulletproof inside Jupyter; ~2-3 min)
wf18 = run_walk_forward_cv(str(DB_PATH), DEFAULT_SYMBOLS, folds=FOLDS18, base_kwargs=CONFIG, parallel=False)
wf10 = run_walk_forward_cv(str(DB_PATH), PHASE1_SYMBOLS, folds=FOLDS18[:3], base_kwargs=CONFIG, parallel=False)
print("WFCV  18-asset:", [round(f.oos_sharpe, 2) for f in wf18.fold_results],
      f"| mean {wf18.mean_fold_sharpe:.2f} | {wf18.pct_folds_positive:.0%} positive")
print("WFCV  10-asset:", [round(f.oos_sharpe, 2) for f in wf10.fold_results],
      f"| mean {wf10.mean_fold_sharpe:.2f} | {wf10.pct_folds_positive:.0%} positive")
print("\\nNote: each fold re-fits the pipeline on train+ -> tests the next unseen year. The 18-asset")
print("expansion is what rescues OOS; the 10-asset Phase-1 universe does not generalize.")
""")

md("""
## 5. Cost sensitivity — does the edge survive higher costs?  *(slow, ~1 min)*

Flat round-trip cost applied uniformly to every asset via `cost_bps_overrides`. Cost model is linear in
turnover, `Σ |Δw_i| · c_i` (`src/portfolio/costs.py:83`), net of short-leg funding carry (`costs.py:127`).
""")

code("""
grid = {}
for bps in [0, 10, 20, 30, 50]:
    ov = {s: bps / 10000.0 for s in DEFAULT_SYMBOLS}
    r = run_v4_pipeline(fs, DEFAULT_SYMBOLS, book_scores_override=book_scores,
                        cost_bps_overrides=ov, **CONFIG)
    grid[bps] = _annualized_sharpe(r.weekly_returns.dropna().values)
slope = float(np.polyfit(list(grid), list(grid.values()), 1)[0])
print("flat bps -> IS Sharpe:", {k: round(v, 3) for k, v in grid.items()})
print(f"slope ~ {slope*10:+.3f} Sharpe per +10 bps")
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(list(grid), list(grid.values()), "-o")
ax.axhline(0, color="k", lw=0.6)
ax.set_xlabel("flat round-trip cost (bps)"); ax.set_ylabel("IS Sharpe")
ax.set_title("Cost sensitivity (causal pipeline)"); ax.grid(alpha=0.3)
plt.tight_layout(); plt.show()
""")

md("""
## 6. Calculations map — every metric → the exact code

| Metric | Function | File:line | Formula / note |
|---|---|---|---|
| Headline Sharpe (geo, rf=5%) | `compute_strategy_metrics` | `benchmarks.py:157` | `(CAGR − 0.05)/(σ·√52)` |
| CV / bootstrap Sharpe (arith, rf=0) | `_annualized_sharpe` | `cpcv.py:89` | `mean/σ·√52` |
| CAGR | `_annualized_cagr` | `walk_forward.py:126` | `exp(Σ logret / yrs) − 1` |
| Max drawdown | `_max_drawdown` | `walk_forward.py:137` | cumsum − cummax, min |
| Parkinson vol | `parkinson_vol` | `features.py:535` | `(1/4ln2)·ln(H/L)²`, 21d |
| Position size | `compute_target_weights` | `constructor.py:191` | `f·conv·vt/(σ·div)` |
| Diversification divisor | `_correlation_adjusted_divisor` | `constructor.py:114` | `√(N/(1+(N−1)ρ))` |
| Conviction | `compute_conviction` | `conviction.py:112` | `vol_stability^0.2` (only) |
| IC routing / net forecast | `compute_net_forecast_v4` | `combiner.py:629` | `Σ_b score·(φ·IC)/Σ` |
| Causal rolling IC | `compute_rolling_book_ic_weights` | `combiner.py:95` | expanding, monthly refit |
| **Causal universe curation** | `_compute_ic_sums` + gate | `pipeline_v4.py:220, 699` | per-rebalance, point-in-time |
| Transaction cost | `compute_tiered_cost` | `costs.py:83` | `Σ|Δw_i|·c_i` |
| Funding carry (short-only) | `compute_funding_carry` | `costs.py:127` | `|w|·ann_funding/ppy` |
| CPCV path Sharpe | `run_cpcv` | `cpcv.py:283` | no per-fold retrain |
| PBO (approx) | `compute_pbo` | `pbo.py:48` | non-canonical CSCV |
| DSR | `deflated_sharpe_ratio` | `dsr.py:70` | `E[max]=σ_SR√(2lnN)` |
| Bootstrap CI | `sharpe_bootstrap_ci` | `bootstrap_ci.py:43` | stationary, 6-wk blocks |
""")

md("""
## 7. Honest summary — documented vs reproduced (current data)

| Metric | Documented | Honest (remediated) | Reproduces? |
|---|---|---|---|
| Universe traded | 18 | 18 (causal, time-varying) | ✅ (was 11 under lookahead) |
| IS Sharpe (arith / geo) | 1.24 | ~0.85 / ~0.70 | ❌ |
| CAGR | 24.3% | ~20.5% | ❌ |
| Max DD | −8.0% | ~−20.6% | ❌ |
| CPCV % positive | 15/15 | 15/15 | ✅ |
| PBO | 0.375 | 0.25 | ✅ (passes; approx method) |
| Bootstrap lower | 0.77 | ~0.28 | ❌ (now < 0.4) |
| DSR | pass | fail | ❌ |
| WFCV-18 | — | 4/4 positive | ✅ |
| WFCV-10 | 3/3 | 1/3 | ❌ |

**The story:** *"I built the pipeline, then audited it and caught a universe selection lookahead and an
undercosting bug. Fixing both cut my Sharpe roughly in half, to ~0.85 — squarely inside my own stated
realistic OOS range. CPCV and PBO still pass; bootstrap and DSR don't, so I'm honest that it's a marginal
edge at the edge of significance, which is exactly why it's paper-only."* Catching your own overfitting is
the most valuable signal you can show. Provenance caveat: the canonical Windows dataset was lost; these
run on a Mac re-backfill, so present the **structure and the fixes**, not headline levels.
""")

code("""
store.close()
print("Done. Walkthrough complete.")
""")

KERNEL = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.12"},
}
nb = {
    "cells": [
        ({"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}
         if t == "markdown" else
         {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
          "source": src.splitlines(keepends=True)})
        for (t, src) in cells
    ],
    "metadata": KERNEL,
    "nbformat": 4,
    "nbformat_minor": 5,
}
OUT.write_text(json.dumps(nb, indent=1))
print(f"wrote {OUT} ({OUT.stat().st_size} bytes, {len(cells)} cells)")
