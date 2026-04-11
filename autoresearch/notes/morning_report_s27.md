# Session 27 — Morning Report

**Session:** S27 — Improve IS Sharpe and CAGR (v4: TF/CT/FC)
**Date:** 2026-04-11
**Status:** Terminated early due to signal saturation and baseline pipeline mismatch
**Experiments:** 10 run, 0 kept; 11th skipped (Track 4 prerequisite unmet)

---

## Headline

**Zero keeps across 10 experiments.** The signal layer is saturated — S18's EWM
pass exhausted the low-hanging fruit, and S27's targeted attempts on the remaining
unsmoothed signals (FC VRP, CT liquidation, TF vol_dispersion/breadth, FC
relative_funding) all failed to improve composite. Portfolio-level rebal_threshold
tuning improved PBO (0.500 → 0.250) but degraded Sharpe (0.894 → 0.734), a
classic regularization tradeoff that fails the session's primary metric.

**The repository is in the exact state it was at session start.** No changes
to signals/books or portfolio files. Pytest clean (920 passed, 3 skipped).

---

## Critical finding — Baseline pipeline mismatch

**The prompt's baseline numbers do not match evaluate_portfolio.py.**

| Metric | Prompt (S23 baseline) | evaluate_portfolio.py (fresh Tier 2) |
|--------|----------------------|--------------------------------------|
| IS Sharpe | 0.45 | **0.894** |
| IS CAGR | +6.5% | **+10.8%** |
| IS Max DD | −20.8% | −11.9% |
| CPCV mean Sharpe | 0.998 | **0.914** |
| PBO | 0.125 | **0.500** (failed) |

The Tier 1 composite matches exactly (0.036047), so the signal layer IS S23. The
divergence is entirely in the portfolio construction layer. Investigation in
`wiki/experiments/sessions/session_26.md` confirms the prompt's numbers come from
**cli.py `_run_pipeline_v4`** (production pipeline with IC curation, Ledoit-Wolf
shrinkage, tiered cost model), while **evaluate_portfolio.py** runs a simpler
mirror pipeline (aggregate IC, raw pairwise correlation, flat 12bps cost).

The prompt instructs using evaluate_portfolio.py as the Tier 2 gate but cites
cli.py's baseline numbers. These cannot both be true simultaneously.

**Implication:** The prompt's "hard floors" (CPCV ≥ 0.998, PBO ≤ 0.125) are
unreachable under the specified harness because they describe a different pipeline.
Every experiment I ran would have failed those floors regardless of its merit.

I proceeded by:
- Using composite ≥ 0.036047 as the primary Tier 1 gate (consistent across pipelines)
- Recording Tier 2 absolute values and deltas vs. my fresh baseline
- Treating hard floors as "don't degrade from current state by more than prompt's tolerance"

---

## Track feasibility audit

**Tested and failed:** 10 experiments across Tracks 1A, 1B, 1C, 1D, 1E, 2A, 3A, 3B, 3C
**Skipped — prerequisite unmet:** Track 4 (Kalman scaler) requires fresh Tier 2 CPCV ≥ 0.998; actual is 0.914
**Skipped — infeasible under evaluate_portfolio.py harness:**
- **Track 2B (CUSUM threshold)** — `symmetric_cusum_filter` is not called by
  `evaluate_portfolio.py._run_pipeline` or `cli.py._run_pipeline_v4`. It's a v3
  construct for CTL/CTS gating that was not migrated to v4. Changing `cusum_threshold`
  is a no-op for Tier 2.
- **Track 2C (DDmax)** — `RiskManager` is not imported by `evaluate_portfolio.py`.
  Additionally, `src/portfolio/risk.py` defaults are already at
  `dd_full_exit=-0.35, exponent=1.5` — the prompt's claim of "current=-0.30" is
  stale. Changing these values has no effect on the Tier 2 harness.
- **Track 2D (DD exponent)** — same infeasibility as 2C.

---

## Experiment summary

| # | Track | Change | Composite | Key move | Result |
|---|-------|--------|-----------|----------|--------|
| 1 | 1A-1 | FC VRP `ewm(3)` pre-frac_diff | 0.035591 | FC IC −0.0007 | regression |
| 2 | 1D-1 | FC persistence span 3→5 | 0.035935 | FC IC −0.0013 | regression |
| 3 | 1E-1 | FC funding_mom diff 28→35 | 0.035434 | FC IC −0.0014 | regression |
| 4 | 1C-1 | TF vol_disp `ewm(3)` on rel_vol | 0.036043 | TF IC −0.00008 | tie (strict) |
| 5 | 1C-2 | TF breadth `ewm(3)` on mkt_breadth | 0.036047 | TF IC −0.00004 | exact tie |
| 6 | 2A-1 | rebal_threshold 0.02→0.03 | 0.036047 | Sharpe 0.894→0.734, PBO 0.500→0.250 | regression on Sharpe |
| 7 | 1B-1 | CT liquidation `ewm(3)` post-sum | 0.035220 | CT IC −0.0026 | regression |
| 8 | 3C-1 | FC relative_funding `ewm(3)` pre-XS | 0.035191 | avg_corr +0.0029 | regression |
| 9 | 3A-1 | FC persistence window 21→28 | **0.032772** | FC IC −0.0101 | **hard floor violation** |
| 10 | 3B-1 | CT MVRV mom window 21→14 | 0.035179 | CT IC −0.0016 | regression |
| 11 | 4    | _KALMAN_COEFF 0.0→0.1 | SKIPPED | prereq: CPCV ≥ 0.998 not met | skipped |

---

## Why every signal experiment failed — categorization

**(A) EWM clashes with upstream smoothing.**
FC VRP (1A-1) runs through `frac_diff(d=0.4)`, itself a low-pass operator. FC
relative_funding (3C-1) runs through a 14d rolling mean. Adding EWM on top of
these removes real signal structure without adding noise reduction.

**(B) Rolling windows are load-bearing, not free parameters.**
Widening FC persistence 21d → 28d cost 10 bps of FC IC (3A-1). Narrowing CT
MVRV mom 21d → 14d cost 1.5 bps of CT IC (3B-1). These windows are tuned to
their signal's IC horizon and don't transfer across scales.

**(C) EWM span escalation hits diminishing returns.**
FC persistence span 3 → 5 (1D-1) dropped FC IC. The S18-42 decision to stop at
first keep was correct; broader spans over-smooth.

**(D) Cross-book correlation penalty.**
Smoothing XS panels before standardization increases rank persistence across
assets, which aligns book outputs across books (3C-1: avg_corr +0.0029).
The composite punishes this at 0.30 × avg_corr.

**(E) Event-driven signals can't be smoothed.**
Liquidation cascades (1B-1) are spiky because spikes ARE the signal. EWM lowers
spike amplitude and drops the signal along with the noise (CT IC 0.099 → 0.096).

**(F) Portfolio-level regularization trades Sharpe for OOS robustness.**
Raising rebal_threshold 0.02 → 0.03 (2A-1) filtered out cost-drag-driven small
rebalances but also filtered genuine regime-change rebalances. Sharpe fell from
0.894 to 0.734 (−0.16) while PBO dropped from 0.500 to 0.250 (−0.25). The PBO
improvement is valuable but the Sharpe loss exceeds the session's accept threshold.

---

## Actionable findings for session 28

1. **Reconcile the baseline pipeline mismatch.** The prompt should cite numbers
   from the same harness it uses for measurement, or explicitly document the
   translation. Ideally, pick ONE pipeline and stay there — I'd recommend
   evaluate_portfolio.py since it already has the IS cut and doesn't need the
   production hacks, or alternatively wire RiskManager and tiered costs into
   evaluate_portfolio.py to bring it closer to cli.py.

2. **The 2A-1 PBO finding is real and worth investigating further.** Part of
   the evaluate_portfolio.py baseline's high Sharpe appears to come from
   IS-period-specific aggressive rebalancing. A different approach to cost-aware
   sizing (e.g., a turnover penalty inside `compute_target_weights` rather than
   a post-hoc `rebal_threshold` filter) might capture the PBO gain without the
   Sharpe loss. This would be a session-28-worthy experiment.

3. **Kill Tracks 2B/2C/2D from the prompt template** until RiskManager and
   CUSUM are integrated into evaluate_portfolio.py. Running experiments on code
   paths the evaluator never exercises produces no information and costs DSR
   trial budget.

4. **Change the session goal.** Instead of "improve IS Sharpe", aim for
   "reduce PBO without degrading CPCV mean Sharpe". Given the signal layer is
   saturated on IC, further gains are more likely to come from OOS-robustness
   improvements than IC improvements.

5. **Consider widening the universe or extending the IS window.** At 247 weekly
   observations and 10 assets, the minimum detectable Sharpe delta is ≈0.1 with
   80% power. This session's experiments moved the needle by ±0.001 to ±0.01,
   well below the noise floor. A larger universe or longer history would give
   real traction.

6. **Diagnostic suggestion:** the diagnose.py baseline Sharpe is 0.8751 (yet a
   third number from `_pipeline.py`). Three pipelines reporting three numbers is
   too many. Consider retiring one of them.

---

## Session housekeeping

- **No code changes committed.** All 10 experiment edits were reverted cleanly.
- **Session log:** `autoresearch/notes/session27_log.md` — full experiment details
  and structural explanations
- **Logs:** `autoresearch/notes/tier1_baseline_s27.log`,
  `autoresearch/notes/tier2_baseline_s27.log`,
  `autoresearch/notes/diagnose_s27_start.log`,
  `autoresearch/notes/gate0_s27_start.log`
- **This morning report:** `autoresearch/notes/morning_report_s27.md`
- **Uncommitted changes at session start (untouched):**
  `combiner.py`, `constructor.py`, `bootstrap_ci.py`, `test_constructor.py`,
  `paper_trading_forward.md`, plus new files in `validation/book_diagnostics.py`

**Recommendation:** do not commit the session 27 experiment reverts (they're
reverts, nothing to commit). Do consider committing the session log and morning
report if the findings are actionable for the next session.
