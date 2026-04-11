# Autoresearch Session 29 — v5 Daily-Mode Characterization

**Type:** experiments / characterization   **Updated:** 2026-04-11
**Branch:** `feat/v4-architecture` @ `5c55311`
**Tags:** #session #autoresearch #session29 #v5-pipeline #pbo-analysis

## Summary

**Discovery session, not target-chasing.** 33 experiments run across 7
tracks sweeping the v5 pipeline's new tunable parameters (`cusum_threshold`,
`max_rebal_interval_days`, `rebal_threshold`, `base_vol_target`). No signal
book or validation-framework code touched. Golden regression test verified
pre and post-session; Tier 1 composite 0.036047 unchanged.

**Headline finding.** The v5 default's PBO of **0.750** is a
**single-point pessimum**, not a generalized overfit signal. In a 4×3 grid
of `(cusum_threshold, max_rebal_interval_days)` = `{0.04, 0.05, 0.06, 0.08} ×
{10, 14, 21}`, the v5 default `(0.05, 14)` is the ONLY cell with PBO=0.750.
Every other cell in the grid has PBO ≤ 0.500 and four cells reach PBO=0.375.

## Experiments (by track)

| Track | Parameter | Points | Best Sharpe | Best PBO | Dominates default? |
|---|---|---|---|---|---|
| Baseline | v5 default + weekly fallback | 2 | 1.4239 | 0.750 | — |
| T1 | `cusum_threshold` | 7 | **1.6086** (@0.08) | **0.250** (@0.03, 0.10) | 6/7 |
| T2 | `max_rebal_interval_days` | 6 | 1.4739 (@10) | 0.250 (@7) | 5/5 |
| T3 | 2D cusum × max_interval grid | 12 | **1.6086** (@0.08/14) | 0.375 (@0.06/14, 0.08/14, 0.06/21, 0.08/21) | 11/11 |
| T4 | CUSUM event regime decomp | 1 | — | — | — |
| T5 | Max DD attribution (CUSUM off vs on) | 2 | — | — | — |
| T6 | `rebal_threshold` | 5 | 1.4717 (@0.03) | 0.750 (stuck) | 0/5 (PBO unchanged) |
| T7 | `base_vol_target` | 4 | **1.4977** (@0.25) | 0.500 (@0.25) | 1/3 |

**PBO Pareto frontier across all 33 sweep points** — v5 default is
strictly dominated by 8 different points on (Sharpe↑, PBO↓):

| Config | Sharpe | PBO | CPCV mean |
|---|---|---|---|
| (cusum=0.08, mi=14, bvt=0.30) | 1.6086 | 0.375 | 1.645 |
| (cusum=0.06, mi=14, bvt=0.30) | 1.5832 | 0.375 | 1.638 |
| (cusum=0.04, mi=14, bvt=0.30) | 1.5620 | 0.500 | 1.595 |
| (cusum=0.06, mi=10, bvt=0.30) | 1.5612 | 0.500 | 1.634 |
| (cusum=0.10, mi=14, bvt=0.30) | 1.5190 | 0.250 | 1.541 |
| (cusum=0.05, mi=14, bvt=0.25) | 1.4977 | 0.500 | 1.546 |
| (cusum=0.08, mi=21, bvt=0.30) | 1.4748 | 0.375 | 1.538 |
| (cusum=0.06, mi=21, bvt=0.30) | 1.4649 | 0.375 | 1.535 |
| **v5 default (0.05, 14, 0.30)** | **1.4239** | **0.750** | 1.461 |

### Secondary findings

- **T4.** CUSUM event distribution by regime — stress 1.57× over-represented
  (6.28% time → 9.84% events), trending 0.77× under-represented, choppy
  neutral (1.00×). Partial confirmation of the brief's stress-clustering
  hypothesis, but magnitude is modest.

- **T5.** Both CUSUM-off and CUSUM-on runs hit their worst drawdown on
  **2022-11-01** (FTX day). CUSUM-on goes 6.2 pp deeper (daily MaxDD
  −28.17% vs −21.99%) because it forces an extra rebalance INTO the
  downtrend before the bounce. But the 2024 rally capture dominates: top 5
  divergence dates are all Feb 2024 with CUSUM-on +30% ahead. Net result:
  CUSUM-on wins by +31.4 pp cumulative at end of IS.

- **T6.** `rebal_threshold` is DEAD as a PBO lever under v5. PBO stays
  stuck at 0.750 across all tested values {0.00, 0.01, 0.02, 0.03, 0.04},
  even though n_rebals ranges 281–370. Qualitative change from weekly mode
  (S27 2A-1 used this parameter to drop PBO 0.500→0.250).

- **T7.** `base_vol_target=0.25` strictly dominates the default: Sharpe
  1.498, PBO 0.500. Parameter does NOT touch rebal cadence — only position
  magnitudes. The PBO drop confirms T3's finding: PBO 0.750 is a rank-
  structure artifact sensitive to small perturbations, not a cadence-
  driven overfit.

## Recommended post-S29 v5 defaults

Two candidates, both strictly dominate the current default:

**Option A — conservative (recommended):**
```python
run_v4_pipeline(
    fs, symbols,
    cusum_threshold=0.06,       # was 0.05 — dodges the PBO pessimum
    max_rebal_interval_days=14, # unchanged
    # everything else unchanged
)
# Sharpe 1.583 (+11%), PBO 0.375 (−0.375), CPCV 1.638, MaxDD −18.65%
# Robust neighbors: (0.06,10) = 1.56/0.500, (0.06,21) = 1.46/0.375
```

**Option B — aggressive:**
```python
run_v4_pipeline(
    fs, symbols,
    cusum_threshold=0.08,       # peak Sharpe in the grid
    max_rebal_interval_days=14, # unchanged
    # everything else unchanged
)
# Sharpe 1.609 (+13%), PBO 0.375, CPCV 1.645, MaxDD −17.34%
# BUT: (0.08,10) = 1.22/0.500 is a brittle drop — sensitive to mi choice
```

## Open questions for S30

1. **Regime-conditional CUSUM threshold** — Track 4+5 showed CUSUM events
   cluster in stress (1.57×) and the v5 default's extra Max DD comes from
   over-rebalancing on FTX day. A stress-higher, trending-lower threshold
   might capture the 2024 rally benefit without the FTX over-reaction.

2. **`base_vol_target` vs realized vol** — at bvt=0.30 the realized vol is
   14.18% (below 15% target); at bvt=0.35 it's 15.20% (closest) but PBO
   is still 0.750. What's the bvt value that hits 15% AND PBO ≤ 0.500
   (probably somewhere in 0.26–0.29)?

3. **PBO's rank sensitivity** — Track 7 proved PBO responds to position
   magnitude even at fixed cadence. This means the PBO metric is catching
   a narrow rank-structure property that doesn't generalize. Either (a)
   investigate whether PBO is even the right metric for this strategy, or
   (b) find the specific rank structure at (0.05, 14, 0.30) that's getting
   penalized and understand why it's narrow.

4. **Track 5 causal story** — can we verify 2022-11-01 is the dominant DD
   contributor by disabling CUSUM on that specific date (counterfactual
   sim), or is the −6.2 pp extra DD the cumulative effect of many days
   around the crash?

5. **Brittleness of cusum=0.08** — (0.08,10) = Sharpe 1.22 with MaxDD
   −27% is a steep drop from (0.08,14) = Sharpe 1.61. Understand why
   cusum=0.08 needs mi=14 specifically — a single-experiment robustness
   investigation.

## Verification (gates)

| Gate | Pre-session | Post-session |
|---|---|---|
| pytest (`-q --tb=line`) | 924 passed, 3 skipped, 8 deselected | 924 passed, 3 skipped, 8 deselected |
| Tier 1 composite | 0.036047 | 0.036047 |
| Golden regression test | PASS (weekly mode bit-exact) | PASS (weekly mode bit-exact) |
| Hard-stop PBO > 0.85 | — | None tripped (max was 0.750, the baseline) |
| Hard-stop CPCV < 11/15 | — | None tripped (all 33 experiments 15/15) |

## Artifacts

- Driver: `scripts/s29_sweep_driver.py`
- Log: `autoresearch/notes/session29_log.md`
- Raw JSONL per track: `autoresearch/notes/session29_sweeps/sweep_{baseline,t1,t2,t3,t4,t5,t6,t7}.jsonl`
- Morning report: `autoresearch/notes/morning_report_s29.md`
- Prompt: `autoresearch/prompts/session29_daily_mode_characterization.md`

## Cross-references
- `autoresearch/notes/v5_baselines.md` — upstream baseline this session characterizes
- `docs/superpowers/specs/2026-04-11-v5-pipeline-refactor-design.md` — v5 refactor design
- `src/portfolio/pipeline_v4.py::run_v4_pipeline` — the sweep target
