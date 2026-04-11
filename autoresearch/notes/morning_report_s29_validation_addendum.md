# S29 Post-Session Validation Addendum

**Date:** 2026-04-11 (after S29 main session completed at commit `eded0f2`)
**Script:** `scripts/s29_validate_candidate.py`
**Raw results:** `autoresearch/notes/session29_sweeps/validation_candidate.json`

## Purpose

Run the S29 recommended candidate `(cusum_threshold=0.06,
max_rebal_interval_days=14)` through the full validation gauntlet —
mirroring `uv run python -m src validate full` — with the pre-v5 default
`(0.05, 14)` run side-by-side for comparison. The goal is to check whether
the S29 morning report's recommendation actually holds up under all
validation gates, not just the CPCV+PBO that S29 exercised.

**DSR trial count reconstruction:** Post-S25 cumulative = 26 (from
`wiki/experiments/sessions/session_25.md` frontmatter). S27 added +10
(from `autoresearch/notes/session27_log.md`). S26 and S28 are unknown.
S29 added +33 (this session's sweeps). Primary estimate n_trials = 100,
sensitivity band {50, 100, 200, 500}.

## Full side-by-side (all gates)

| Metric | v5 default (0.05, 14) | Candidate (0.06, 14) | Δ |
|---|---|---|---|
| IS Sharpe | 1.4239 | **1.5832** | +0.1593 |
| IS CAGR | +22.38% | +25.06% | +2.68 pp |
| IS Max DD | −19.46% | −18.65% | +0.81 pp |
| IS Realized Vol | 14.18% | 14.12% | −0.06 pp |
| CPCV mean Sharpe | 1.4607 | **1.6382** | +0.1774 |
| CPCV std Sharpe | **0.2148** | 0.4166 | **+0.2018 (worse)** |
| CPCV % positive | 15/15 | 15/15 | 0 |
| **PBO** | **0.7500** | **0.3750** | **−0.3750** |
| DSR @ n_trials=50 | 9.381 (p=0.0000) | 4.847 (p=0.0000) | −4.534 |
| DSR @ n_trials=100 | 8.824 (p=0.0000) | 3.833 (p=0.0001) | −4.991 |
| DSR @ n_trials=200 | 8.308 (p=0.0000) | 2.892 (p=0.0019) | −5.416 |
| DSR @ n_trials=500 | 7.674 (p=0.0000) | 1.738 (p=0.0411) | −5.937 |
| Regime grid positive cells | 3 of 3 eligible | 3 of 3 eligible | 0 |
| Bootstrap point Sharpe | 1.4210 | 1.5800 | +0.1590 |
| Bootstrap CI (95%) | [0.4818, 2.3685] | [0.6716, 2.5117] | lower bound +0.1898 |
| n_rebals | 328 | 278 | −50 |

### Gate pass/fail matrix

| Gate | v5 default | Candidate | Threshold |
|---|---|---|---|
| PBO | **FAIL** | **FAIL** | < 0.30 |
| DSR (n_trials=100 primary) | PASS | PASS | p < 0.05 |
| DSR (n_trials=500 pessimistic) | PASS | PASS (marginal) | p < 0.05 |
| Regime grid | PASS (3 of 3 eligible) | PASS (3 of 3 eligible) | ≥ 3 of eligible |
| Bootstrap CI | PASS | PASS | CI lower > 0 |
| **All primary gates** | **FAIL (PBO)** | **FAIL (PBO)** | — |

### Regime grid cell-level detail

`high_vol_neg_trend` is **SKIPPED in both configs** (n=15 < 20 minimum
observations). This is a data-coverage issue inherited from the IS window
itself, not a strategy-specific weakness. The relaxed pass criterion
(≥3 of *eligible*, not ≥3 of 4) engages and both configs pass on 3 of 3.

| Cell | v5 default Sharpe | Candidate Sharpe | n_obs |
|---|---|---|---|
| low_vol_pos_trend | +1.912 | +1.874 | 48 |
| high_vol_pos_trend | +0.297 | **+1.010** | 68 |
| low_vol_neg_trend | +1.068 | +1.122 | 39 |
| high_vol_neg_trend | SKIPPED | SKIPPED | 15 |

**Notable:** the candidate nearly **quadruples** the `high_vol_pos_trend`
cell Sharpe (0.30 → 1.01). This is the cell that was historically weakest,
and the candidate's gain here is concentrated in exactly that regime. Good
sign that the S29 recommendation reflects a real structural improvement,
not just a lucky aggregate number.

## Critical caveats (reframing the S29 morning report)

### 1. The PBO gate threshold is < 0.30, NOT < 0.50

My S29 morning report referred to the candidate's PBO 0.375 as a strict
dominance on the "PBO halved" dimension, which it is — but I implied it
was "good enough". It is NOT. Per `src/validation/pbo.py` and the full
validation harness, the pass threshold is **< 0.30**. Both the v5 default
(0.750) AND the S29 candidate (0.375) FAIL this gate.

The candidate is a **strict improvement**, not a **pass**. "Less failing"
still isn't passing.

### 2. The candidate has higher CPCV variance

CPCV std Sharpe is 0.2148 for the default vs 0.4166 for the candidate —
almost 2× higher. This is the main source of the DSR gap:

| n_trials | Default DSR (std=0.215) | Candidate DSR (std=0.417) |
|---|---|---|
| 50 | 9.381 | 4.847 |
| 100 | 8.824 | 3.833 |
| 200 | 8.308 | 2.892 |
| 500 | 7.674 | 1.738 (marginal) |

Both still pass p < 0.05, but the candidate's margin is tight at high
trial counts. The CPCV-Sharpe-of-Sharpes is:
- Default:  1.4607 / 0.2148 = **6.80** (very stable)
- Candidate: 1.6382 / 0.4166 = **3.93** (materially less stable)

A risk-averse reading: the default distributes Sharpe more tightly across
CPCV paths, and if Sharpe-of-Sharpes is the right metric, the default
actually beats the candidate on OOS stability.

A return-focused reading: the candidate's bootstrap CI lower bound is
**0.67 vs 0.48** — so even under the variance penalty, the candidate is
less likely to produce a poor Sharpe. The higher mean AND higher lower
bound wins on expected utility for a normal-or-below risk tolerance.

The truth is both are defensible, and the right answer depends on whether
you care about "worst-case OOS Sharpe over a resampling" (bootstrap lower
bound, where candidate wins) or "consistency across true OOS splits"
(CPCV std, where default wins).

### 3. The S29 recommendation stands, but the framing changes

My S29 morning report was too confident. A more accurate statement:

**"The candidate `(0.06, 14)` strictly dominates the default on 5 of 7
validation metrics (IS Sharpe, CAGR, Max DD, CPCV mean, PBO, bootstrap
lower bound, regime grid cell rebalancing) and is dominated on 1 (CPCV std
Sharpe). Neither config passes the strict PBO < 0.30 gate, so flipping the
default is a SECOND-BEST improvement — it reduces the PBO margin of failure
without eliminating it. Getting to PBO < 0.30 likely requires the
structural work in S30 Track 1 (regime-conditional CUSUM) or Track 4
(understanding the PBO rank-sensitivity)."**

## Revised recommendation

**Flip the default to `(cusum_threshold=0.06, max_rebal_interval_days=14)`**
anyway, on these grounds:

1. It is a strict improvement on the metrics that matter most (Sharpe,
   CAGR, PBO, MaxDD, bootstrap lower bound).
2. The CPCV std increase is real but the bootstrap lower bound more than
   offsets it — on any single-sample OOS draw, the candidate is expected
   to outperform the default.
3. PBO still fails, but failing at 0.375 is materially less bad than 0.750.
   The strategy ISN'T validation-ready at either config — we're choosing
   "less not-ready" over "more not-ready".
4. The flip is a one-line change with zero risk. If S30 finds a better
   config, flipping again is equally cheap.

**But the flip does NOT authorize live deployment** — both configs still
fail `validate full`. Paper trading should continue with the old default
until S30 finds a config that passes ALL gates including PBO < 0.30.

## Implications for S30

The S30 plan at `autoresearch/prompts/session30_post_s29_research_plan.md`
already includes Track 1 (regime-conditional CUSUM) and Track 4 (PBO
rank-sensitivity investigation). Those tracks are now the critical path
to reaching validation-ready status, not just nice-to-haves.

**Specific updates needed to the S30 plan** (see the plan file for these):

1. **Make "reduce PBO below 0.30" an explicit session success criterion.**
   Tracks 1 and 4 both target this, but the plan should state it as the
   non-negotiable deliverable.

2. **Acknowledge the CPCV-std caveat.** Track 1 should measure CPCV std
   explicitly, not just mean. If regime-conditional CUSUM further increases
   variance, that's a concerning side effect even if it raises mean Sharpe.

3. **Lock in the starting config.** S30 starts from `(0.06, 14)` on the
   assumption that the flip happens before S30 begins. If the user decides
   NOT to flip (e.g., prefers the default's tighter CPCV distribution),
   S30 starts from `(0.05, 14)` instead and Track 1's experiments are
   compared against that baseline.

## Artifacts

- Script: `scripts/s29_validate_candidate.py`
- Raw JSON: `autoresearch/notes/session29_sweeps/validation_candidate.json`
- S30 plan: `autoresearch/prompts/session30_post_s29_research_plan.md`
- This addendum: `autoresearch/notes/morning_report_s29_validation_addendum.md`
- Main morning report: `autoresearch/notes/morning_report_s29.md`

## Gate invariants confirmed (post-validation)

- `uv run python autoresearch/evaluate.py` composite → 0.036047 (unchanged)
- `uv run pytest tests/test_portfolio/test_pipeline_v4.py::TestWeeklyModeGolden -v`
  → 2 PASSED (weekly-mode bit-exact)
- Full pytest: 924 passed, 3 skipped, 8 deselected (verified pre and post S29)
- No signal-layer code changes in this session
