# Session 27 — Signal Layer Saturation + Pipeline Divergence Discovery

**Date:** 2026-04-11
**Status:** COMPLETE (autoresearch run terminated early; follow-up refactor opened as v5)
**Work type:** Autoresearch session (10 experiments, 0 keeps) + investigation
**DSR trial count:** 26 (baseline unchanged — all experiments reverted)

**Source artifacts:**
- `autoresearch/notes/session27_log.md` — full experiment log with structural explanations
- `autoresearch/notes/morning_report_s27.md` — summary and recommendations
- `autoresearch/prompts/session27_sharpe_cagr.md` — session prompt

---

## Summary

The session 27 autoresearch run targeted IS Sharpe and CAGR improvement via EWM smoothing
and portfolio-level experiments. **10 experiments were run. 0 were kept.** Every
signal-level EWM experiment regressed composite; the one portfolio-level experiment
(raising `rebal_threshold` 0.02 → 0.03) reduced Sharpe while improving PBO — a
regularization tradeoff that failed the primary metric but produced a diagnostic finding.

During the session, I discovered that the prompt's baseline numbers ("IS Sharpe 0.45,
CAGR +6.5%, PBO 0.125") did **not match any current pipeline**:

| Pipeline | Prompt claimed | Actual measurement |
|----------|----------------|-------------------|
| `evaluate_portfolio.py` (Tier 2 harness) | 0.45 | **0.894** |
| `cli.py._run_pipeline_v4` (production) | 0.45 | **1.246** |
| `diagnose.py` via `_pipeline.py` | 0.45 | **0.8751** |

**Three divergent pipelines for the same signal state** was the root cause. This
finding directly motivated the v5 pipeline refactor session that followed.

---

## Experiments

| # | Track | Change | Composite | Key finding | Status |
|---|-------|--------|-----------|-------------|--------|
| 1 | 1A-1 | FC VRP `ewm(3)` before frac_diff | 0.035591 | FC IC −0.0007. frac_diff is already a low-pass operator; EWM ahead of it removes real signal | DISCARD |
| 2 | 1D-1 | FC persistence span 3 → 5 | 0.035935 | FC IC −0.0013. Broader span over-smooths | DISCARD |
| 3 | 1E-1 | FC funding_momentum diff 28 → 35 | 0.035434 | FC IC −0.0014. Window is load-bearing | DISCARD |
| 4 | 1C-1 | TF vol_dispersion `ewm(3)` on rel_vol | 0.036043 | Exact tie with baseline (within noise) | DISCARD |
| 5 | 1C-2 | TF breadth `ewm(3)` on mkt_breadth | 0.036047 | Exact tie (TF IC −0.00004, corr improvement cancels) | DISCARD |
| 6 | 2A-1 | rebal_threshold 0.02 → 0.03 | 0.036047 | **Sharpe 0.894 → 0.734, but PBO 0.500 → 0.250.** Regularization tradeoff | DISCARD (primary metric) |
| 7 | 1B-1 | CT liquidation_cascade `ewm(3)` post-sum | 0.035220 | CT IC 0.099 → 0.096. Liquidation spikes ARE the signal | DISCARD |
| 8 | 3C-1 | FC relative_funding `ewm(3)` pre-XS | 0.035191 | avg_corr +0.0029 (smoother XS rankings align across books) | DISCARD |
| 9 | 3A-1 | FC persistence rolling 21 → 28 | 0.032772 | **Hard floor violation.** FC IC −0.010. 21d window is load-bearing | DISCARD |
| 10 | 3B-1 | CT MVRV mom window 21 → 14 | 0.035179 | CT IC −0.0016. Shorter window dilutes gate discrimination | DISCARD |
| 11 | 4 | Kalman scaler `_KALMAN_COEFF = 0.1` | SKIPPED | Track 4 prereq (CPCV ≥ 0.998) not met on fresh Tier 2 baseline | SKIPPED |

---

## Structural findings

### (A) Signal layer is saturated for EWM-family experiments

Session 18's systematic EWM pass already landed near the local optimum for the active
signals. The remaining "EWM candidate" signals (VRP, relative_funding, breadth,
vol_dispersion, liquidation_cascade) were either unsuitable (VRP has frac_diff upstream)
or had already been tuned (persistence).

### (B) Rolling windows are load-bearing, not free parameters

Widening FC persistence 21d → 28d cost 10 bps of FC IC. Narrowing CT MVRV mom 21d → 14d
cost 1.5 bps of CT IC. These windows are tuned to their signal's IC horizon.

### (C) Portfolio-level `rebal_threshold` is a real PBO lever

Raising 0.02 → 0.03 regularized out some IS-pattern-matching rebalances:

| Metric | Baseline | rebal 0.03 | Delta |
|--------|----------|-----------|-------|
| IS Sharpe | 0.894 | 0.734 | **−0.160** |
| PBO | 0.500 | 0.250 | **−0.250** |
| CPCV mean Sharpe | 0.914 | 0.739 | −0.175 |

PBO dropped by 0.25 — a very large OOS robustness improvement — but Sharpe fell along
with it. This suggests **part of the baseline's Sharpe comes from aggressive IS-specific
rebalancing**. A future session focused on cost-aware sizing inside `compute_target_weights`
(rather than a post-hoc filter) could capture the PBO gain without the Sharpe loss.

### (D) Track 2B/2C/2D were infeasible under the existing harness

Session 27 prompt's Tracks 2B (CUSUM), 2C (DDmax), 2D (DD exponent) assumed these
features were testable via the Tier 2 harness. They weren't: `RiskManager` and
`symmetric_cusum_filter` are not wired into `evaluate_portfolio.py` OR `cli.py._run_pipeline_v4`.
Experiments on those parameters were guaranteed no-ops. **v5 refactor addresses this.**

---

## Outcome

- 0 keeps from 10 experiments
- All changes reverted; S23 baseline restored (composite 0.036047)
- **Pipeline divergence documented as the session's most valuable finding**
- v5 pipeline refactor opened as the follow-up work (see
  [session_28](session_28_v5_pipeline_refactor) and
  [`docs/superpowers/specs/2026-04-11-v5-pipeline-refactor-design.md`](../../../docs/superpowers/specs/2026-04-11-v5-pipeline-refactor-design.md))

---

## Cross-references
- [[experiments/sessions/session_26]] — immediately prior session (S24 revert + CAGR diagnostic)
- [[experiments/sessions/session_28_v5_pipeline_refactor]] — follow-up refactor
- [[architecture/portfolio_layer]] — v5 unified pipeline
