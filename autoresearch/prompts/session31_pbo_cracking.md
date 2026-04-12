# Autoresearch Session 31 — PBO Cracking

**Drafted:** 2026-04-12 (end of S30)
**Starting state:** `combined_e2_bv26` committed as v5 default
**Branch strategy:** S31 starts from the committed S30 state. All tracks are
additive on top of the `combined_e2_bv26` configuration.

**IMPORTANT:** this session targets the single hardest remaining blocker for
live deployment: PBO < 0.30. S30 exhausted parameter-level approaches and
concluded that "Breaking the PBO barrier requires either an RM variant that
preserves Sharpe or a fundamental change to the signal layer." S31 pursues
the RM path first (Tracks 1-2), then diagnostics (Track 3), then a structural
alternative if Track 1 fails (Track 4).

---

## Primary Goal

**Crack PBO below 0.30 while preserving CPCV mean Sharpe above 1.40.**

S30 Track 4 proved that PBO is a rank-structure problem: parameter changes
shift the CPCV path Sharpe mean but do not change which paths are best IS.
S30 Track 2 proved that RM-on changes the rank structure enough to achieve
PBO = 0.25 — but at a cost of ~0.4-0.5 CPCV mean Sharpe (from 1.75 to 1.13).

The hypothesis for S31 is that the S30 RM used aggressive default parameters
(dd_full_exit=-0.35, dd_floor=0.10, stop_loss_sigma=3.0) that over-cut
positions. A softer RM configuration should preserve the rank-disruption
benefit (PBO improvement) while recovering most of the Sharpe loss.

### S31 primary success criterion (non-negotiable)

**Find a config where ALL validation gates pass simultaneously:**
- PBO < 0.30 (currently 0.375 with RM off; 0.25 with aggressive RM on)
- DSR p < 0.05 at n_trials=140 (S30 count 120 + S31 estimated 20)
- CPCV % positive >= 11/15 (currently 15/15)
- Bootstrap CI lower bound > 0 (currently 0.7676)
- CPCV mean Sharpe > 1.40 (floor — RM-on dropped to 1.13, unacceptable)

### S31 secondary goals

- Maximize CPCV mean Sharpe subject to PBO < 0.30
- Understand whether FC book is destabilizing rank ordering (Track 2)
- Identify which book has the most unstable CPCV rank ordering (Track 3)

---

## Baselines (frozen at session start)

From S30 Track 5 final validation (`combined_e2_bv26`):

| Metric | combined_e2_bv26 (RM off) | S29 candidate (RM on) |
|---|---|---|
| IS Sharpe | **1.6816** | 1.1017 |
| CPCV mean Sharpe | **1.7551** | 1.1275 |
| CPCV std Sharpe | 0.4719 | 0.4027 |
| PBO | 0.3750 FAIL | **0.2500 PASS** |
| DSR p (n=120) | **0.0019** PASS | 0.9272 FAIL |
| Bootstrap CI lower | **0.7676** PASS | 0.1929 PASS |
| MaxDD (daily) | -0.1744 | -0.2205 |
| Realized vol (ann) | 13.24% | ~10% (est) |
| CPCV % positive | 15/15 | 15/15 |
| enable_risk_manager | False | True |
| base_vol_target | 0.26 | 0.30 |
| regime_conditional_cusum | {T:0.06, C:0.06, S:0.08} | static 0.06 |

**Critical observation:** The gap between RM-off and RM-on is enormous.
The whole Track 1 strategy is to find intermediate RM softness that sits
in the sweet spot: PBO < 0.30 AND CPCV mean > 1.40.

**Starting pipeline kwargs (combined_e2_bv26):**
```python
run_v4_pipeline(
    fs, symbols,
    cusum_threshold=0.05,           # ignored when regime_conditional_cusum set
    max_rebal_interval_days=14,
    base_vol_target=0.26,
    enable_risk_manager=False,      # S31 Track 1 will flip this
    enable_cusum_gating=True,
    enable_daily_mode=True,
    regime_conditional_cusum={"trending": 0.06, "choppy": 0.06, "stress": 0.08},
)
```

---

## Research Tracks (priority order)

### Track 1 — Soft RM Parameter Sweep (HIGHEST PRIORITY)

**Hypothesis.** The S30 RM used aggressive defaults inherited from the
pre-crypto literature (Chassang 2019): dd_full_exit=-0.35, dd_exponent=1.5,
dd_floor=0.10, stop_loss_sigma=3.0. These were designed for equity
drawdowns of ~20%. In crypto, routine bull-market corrections of 25-35%
are common. The RM is over-cutting positions during normal corrections,
destroying Sharpe.

Softening the RM should preserve its PBO benefit (rank-disruption) while
allowing the strategy to capture more upside during corrections that
subsequently recover.

**Expected direction of effect.** CPCV mean Sharpe recovers from 1.13 toward
1.40-1.55. PBO rises from 0.25 toward but stays below 0.30. The relationship
between RM aggressiveness and PBO may be non-linear — there could be a
cliff where PBO jumps from <0.30 to >0.35. Mapping that cliff is the goal.

**Implementation requirement.** `stop_loss_sigma` is NOT currently wired as
a `run_v4_pipeline` kwarg. The `RiskManager` constructor in `pipeline_v4.py`
(~line 717) is called without it:
```python
rm = RiskManager(
    initial_nav=nav_start,
    dd_full_exit=dd_full_exit,
    dd_exponent=dd_exponent,
    dd_floor=dd_floor,
)
```
But `RiskManager.__init__` in `src/portfolio/risk.py` (line 130) already
accepts `stop_loss_sigma: float = 3.0`.

**You must add `stop_loss_sigma` as a kwarg to `_run_daily_mode` and
`run_v4_pipeline`, and pass it to the `RiskManager()` constructor.**
This is a mechanical plumbing change — add the kwarg with default=3.0
to preserve backward compatibility. Add a bit-exact regression test
confirming the default produces identical results to the pre-change pipeline.

**Experiment grid (factorial corners, NOT full grid):**

Phase 1 — Marginal sweeps (4 experiments each, 16 total):
```
Sweep A: dd_full_exit ∈ {-0.35, -0.40, -0.45, -0.50}
         (all others at default: dd_exponent=1.5, dd_floor=0.10, stop_loss_sigma=3.0)
         Rationale: relaxing exit makes RM less aggressive → recovers Sharpe
         Expected: monotonic Sharpe increase, monotonic PBO increase (worse)

Sweep B: dd_floor ∈ {0.10, 0.15, 0.20, 0.25}
         (dd_full_exit=-0.35, dd_exponent=1.5, stop_loss_sigma=3.0)
         Rationale: higher floor preserves more exposure at max DD → recovers Sharpe
         Expected: Sharpe increase, PBO increase, but floor effect is bounded

Sweep C: stop_loss_sigma ∈ {3.0, 4.0, 5.0, 999.0}
         (dd_full_exit=-0.35, dd_exponent=1.5, dd_floor=0.10)
         Rationale: 999.0 effectively disables stop-loss. If PBO stays < 0.30
         with stop-loss disabled, then DD scaling alone is the PBO lever.
         Expected: stop-loss may be the dominant Sharpe destroyer (Bug 6
         was the most aggressive component)

Sweep D: dd_exponent ∈ {1.0, 1.25, 1.5, 2.0}
         (dd_full_exit=-0.35, dd_floor=0.10, stop_loss_sigma=3.0)
         Rationale: lower exponent = more linear (gentler early, harsher near DDmax);
         higher = more convex (preserves exposure longer then cuts hard)
         Expected: exponent 1.0 (linear) should have smallest Sharpe impact
```

**All Phase 1 experiments use `enable_risk_manager=True` plus the
`combined_e2_bv26` baseline.** For each experiment, record:
IS Sharpe, CPCV mean, CPCV std, PBO, DSR p, MaxDD, n_rebals.

Phase 2 — Best-of-breed combinations (4-6 experiments):
Take the best value from each Sweep A-D (the value closest to PBO=0.30
with highest CPCV mean) and combine. Example: if Sweep A winner is
dd_full_exit=-0.45 and Sweep C winner is stop_loss_sigma=999.0, test
the combined config. Then test 2-3 nearby perturbations.

Phase 3 — bv sweep overlay (conditional on Phase 2 finding PBO < 0.30):
If any Phase 2 config achieves PBO < 0.30, test it at:
```
base_vol_target ∈ {0.22, 0.24, 0.26, 0.28}
```
The lower vol targets were unexplored in S30 and may further improve Sharpe.

**Success criteria (Track 1):**
- PBO < 0.30 (MUST)
- CPCV mean Sharpe > 1.40 (MUST)
- DSR p < 0.05 at n_trials=140 (MUST)
- Maximize CPCV mean Sharpe subject to above (WANT)

**New tests:**
1. `test_stop_loss_sigma_plumbing_default_bit_exact` — verify that adding
   `stop_loss_sigma=3.0` (default) produces results bit-exact with the
   pre-change pipeline when RM is enabled.
2. `test_stop_loss_sigma_999_disables_stop_loss` — verify that sigma=999.0
   means no position ever triggers stop-loss in the backtest period.

---

### Track 2 — FC Book Ablation Diagnostic

**Hypothesis.** FC book has the weakest IC (0.043) and relies on synthetic
pre-2024 data (OKX proxy for Coinbase CFM funding rates). Its inconsistent
OOS performance across CPCV folds may be destabilizing the rank ordering
that determines PBO.

**Method.** No code changes needed. Use the existing `book_scores_override`
kwarg to inject zeroed FC scores:
```python
import pandas as pd
from src.signals.books.tf import TFBook
from src.signals.books.ct import CTBook
from src.signals.books.fc import FCBook

tf_scores = TFBook().compute(fs)
ct_scores = CTBook().compute(fs)
fc_scores = FCBook().compute(fs)

# Zero out FC while preserving shape
fc_zeroed = pd.DataFrame(0.0, index=fc_scores.index, columns=fc_scores.columns)

result = run_v4_pipeline(
    fs, symbols,
    book_scores_override={"tf": tf_scores, "ct": ct_scores, "fc": fc_zeroed},
    base_vol_target=0.26,
    enable_risk_manager=False,
    enable_cusum_gating=True,
    enable_daily_mode=True,
    regime_conditional_cusum={"trending": 0.06, "choppy": 0.06, "stress": 0.08},
)
```

**Experiments (4):**

| # | Config | RM | Purpose |
|---|--------|-----|---------|
| 1 | 2-book (TF+CT, FC zeroed) | off | Isolate FC's PBO impact |
| 2 | 2-book (TF+CT, FC zeroed) | on (aggressive defaults) | FC-free + RM PBO |
| 3 | 3-book (full, control) | off | Baseline comparison |
| 4 | 3-book (full, control) | on (aggressive defaults) | Baseline comparison |

**Decision matrix:**

| Exp 1 PBO | Exp 3 PBO | Interpretation |
|-----------|-----------|----------------|
| < 0.30 | >= 0.375 | **FC is the rank destabilizer** → remove FC, redesign in isolation |
| >= 0.375 | >= 0.375 | FC is NOT the problem → rank instability is in TF/CT interaction |
| < 0.30 | < 0.30 | Both pass → FC removal is coincidental, other factor changed |

**Success criteria:** Binary diagnostic — either FC is the PBO culprit or not.
If FC is the culprit, the S31 recommendation is to drop FC from the production
portfolio (freeing 4 parameters: fc_funding_carry_w, fc_persistence_w,
fc_estimation_w, fc_ic_h) and redesign it as a standalone research project
in S32+. This is NOT a failure — a 2-book system that passes all validation
gates is strictly better than a 3-book system that doesn't.

---

### Track 3 — Per-Book CPCV Rank Decomposition (DIAGNOSTIC)

**Hypothesis.** One of the three books (TF, CT, FC) has unstable CPCV rank
ordering that propagates through to the combined portfolio PBO.

**Method.** Run CPCV independently on each book's standalone portfolio using
`book_scores_override`:
1. TF-only: `{"tf": tf, "ct": zeros, "fc": zeros}`
2. CT-only: `{"tf": zeros, "ct": ct, "fc": zeros}`
3. FC-only: `{"tf": zeros, "ct": zeros, "fc": fc}`

For each, compute:
- 15 CPCV path Sharpes
- PBO from those path Sharpes
- Rank correlation: Spearman rho between IS rank and OOS rank across the
  S=8 CSCV submatrices (manual computation, not part of standard pipeline)

**Output.** A diagnostic table at `autoresearch/notes/per_book_rank_stability.md`:

```
| Book | PBO | CPCV mean | CPCV std | Spearman rho (IS vs OOS rank) | Interpretation |
```

The book with the highest PBO and lowest Spearman rho is the rank destabilizer.
This should corroborate Track 2's findings — if Track 2 says "FC is the problem"
and Track 3 shows FC has PBO 0.75 standalone, that's strong convergent evidence.

**No code changes needed.** Uses existing `book_scores_override`, `run_cpcv`,
and `compute_pbo`.

**Optional diagnostic (time permitting):** Run the N=8 CPCV (C(8,2)=28 paths)
as a one-off script — NOT changing production code — to see if PBO stabilizes
with more paths. This does not count toward the trial budget since it's a
diagnostic on the validation methodology, not a strategy variant.

---

### Track 4 — Forecast Concentration Penalty (CONDITIONAL — only if Track 1 fails)

**ONLY pursue this track if Track 1 fails to find a config passing all gates.**

**Hypothesis.** The best-IS CPCV paths have concentrated position bets
(one or two assets dominate the return) that don't generalize OOS. A
Herfindahl-Hirschman Index (HHI) penalty on position concentration would
regularize these paths, damping IS performance and improving IS/OOS rank
monotonicity.

**Implementation.** Add a concentration penalty to `compute_target_weights`
in `src/portfolio/constructor.py`:
```python
def compute_target_weights(
    ...,
    hhi_penalty_weight: float = 0.0,  # NEW — default 0.0 = current behavior
) -> pd.Series:
    ...
    # After per-asset cap (30% gross max), before gross leverage cap (2.0x):
    if hhi_penalty_weight > 0:
        abs_w = raw.abs()
        gross = abs_w.sum()
        if gross > 1e-12:
            hhi = (abs_w ** 2).sum() / (gross ** 2)
            # hhi_min = 1/N (perfectly equal weights), hhi_max = 1.0 (single asset)
            n = len(raw)
            excess_hhi = max(0.0, hhi - 1.0 / n)
            penalty = 1.0 - hhi_penalty_weight * excess_hhi / (1.0 - 1.0 / n + 1e-12)
            penalty = np.clip(penalty, 0.5, 1.0)
            raw = raw * penalty
    ...
```

Wire `hhi_penalty_weight` through `run_v4_pipeline` → `_run_daily_mode` →
`compute_target_weights`.

**Parameter budget.** Adding `hhi_penalty_weight` costs 1 from the budget
(currently 25/25). Must retire 1 existing parameter. Verify which ablated
params (prior_weight=0.0) still occupy the registry — candidates:
- `tsmom_63d_window` (ablated in S16-1, weight=0.0)
- `oi_momentum_window` (ablated in S16-1, weight=0.0)
- `xsmom_21d_window` (ablated in S16-1, weight=0.0)

Document the specific retirement before implementing.

**Experiment grid (4 values):**
```
hhi_penalty_weight ∈ {0.0, 0.1, 0.2, 0.3}
```
Test with RM off first (to isolate the HHI effect), then with the best RM
config from Track 1 if available.

**Success criteria:** PBO < 0.30 AND CPCV mean > 1.40 AND DSR p < 0.05.

**New tests:**
1. `test_hhi_penalty_zero_bit_exact` — verify hhi_penalty_weight=0.0 is
   bit-exact with the pre-change pipeline.
2. `test_hhi_penalty_reduces_concentration` — verify HHI of output weights
   is lower than HHI of input weights when penalty > 0.

---

## Evaluation Protocol

### Gate 0 — pytest

```bash
uv run pytest tests/ -q --tb=line
```

Expected: **924+ passed** (current baseline). Any regression = hard stop.

### Tier 1 — signal composite

```bash
uv run python autoresearch/evaluate.py
```

Expected: **0.036047** (unchanged — S31 does not touch the signal layer).

### Tier 2 — portfolio backtest

```bash
uv run python autoresearch/evaluate_portfolio.py
```

Using the `combined_e2_bv26` default with RM OFF. Expected Sharpe ~1.68,
CPCV mean ~1.76, PBO ~0.375. This is the control. Experiments flip
`enable_risk_manager=True` with varying RM parameters.

### Full validation gauntlet (per-experiment)

For each promising config (PBO < 0.35 in initial screen), run:
1. CPCV path Sharpes → PBO
2. DSR at n_trials=140 (S30 count 120 + S31 ~20)
3. Bootstrap CI (1000 resamples, 95%)
4. Regime grid check

Use `scripts/s30_track5_final_validation.py` as the template. Copy to
`scripts/s31_validation_sweep.py` and adapt.

### Metric definitions

Same as S30 (see `autoresearch/prompts/session30_post_s29_research_plan.md`).

---

## Hard Constraints

- **Do not touch the signal layer.** `src/signals/**` is off-limits.
- **Do not touch the regime classifier.** `src/regime/**` is off-limits for
  modifications. Reading is fine.
- **Do not touch the validation framework.** `src/validation/**` is off-limits
  for modifications (including CPCV N, k, PBO S defaults). Reading is fine.
  One-off diagnostic scripts with different N values are allowed but do NOT
  change the defaults in `cpcv.py` or `pbo.py`.
- **Do not touch the holdout.** Holdout is only run after all gates pass, once.
- **Do not change template weights in `src/regime/templates.py`.**
- **Do not change `autoresearch/evaluate_portfolio.py`.** Off-limits.
- **Do not change `autoresearch/evaluate.py`.** Off-limits.
- **Do not push or create PRs without explicit user authorization.**
- **Parameter budget: 25/25.** Adding a new parameter requires retiring an
  existing ablated one. Document the specific trade before implementing.

## Allowed Modifications

- `src/portfolio/pipeline_v4.py`: ADD `stop_loss_sigma` as a kwarg to
  `run_v4_pipeline` and `_run_daily_mode`. Pass it to the `RiskManager()`
  constructor. Default value = 3.0 (preserves backward compat).
  Track 4 only: ADD `hhi_penalty_weight` kwarg, pass through to constructor.
- `src/portfolio/constructor.py`: Track 4 only — ADD optional
  `hhi_penalty_weight` kwarg to `compute_target_weights`. Default = 0.0.
- `tests/`: ADD new unit tests for any new kwargs. Verify backward compat.
- `scripts/`: CREATE new experiment scripts (s31_track1_rm_sweep.py,
  s31_track2_fc_ablation.py, s31_track3_per_book_cpcv.py, etc.).
- `autoresearch/notes/`: CREATE session log, morning report, diagnostics.

---

## Hard Stop Conditions

Stop the session and write a morning report if:

1. **Tier 1 composite drifts from 0.036047.** Signal layer was accidentally
   touched. Revert and investigate.
2. **Golden regression test
   `TestWeeklyModeGolden::test_legacy_weekly_mode_matches_cli_baseline`
   fails.** Weekly-mode bit-exact invariant was broken.
3. **Full pytest drops below 924 passed.** Something broke in the test suite.
4. **Any Track 1 RM experiment produces CPCV %positive < 8/15.** The RM config
   is too aggressive even after softening — abandon Track 1.
5. **Track 1 Phase 1 produces NO config with PBO < 0.35.** If even the softest
   RM configs (dd_full_exit=-0.50, dd_floor=0.25, stop_loss_sigma=999.0) don't
   move PBO below 0.35, the RM approach is exhausted. Proceed to Track 4.
6. **Track 4 HHI penalty causes IS Sharpe to drop below 1.20.** The penalty is
   too aggressive — reduce or abandon.

---

## Checkpoint Protocol

- Every 4 experiments on Track 1 → commit + append to session log at
  `autoresearch/notes/session31_log.md`.
- After each Track 1 Phase completes → summarize findings, decide go/no-go
  for next Phase.
- Track 2 and Track 3 complete → commit with diagnostic results.
- End of session → write morning report at
  `autoresearch/notes/morning_report_s31.md`.

## Trial Count Tracking (for DSR)

- Post-S30 cumulative: **120**
- S31 Track 1 Phase 1: +16 (4 sweeps × 4 values)
- S31 Track 1 Phase 2: +4-6
- S31 Track 2: +4 (FC ablation diagnostic)
- S31 Track 3: +3 (per-book standalone — diagnostic, arguably not "trials")
- S31 Track 4: +4-8 (conditional)
- **S31 primary estimate: 140** (120 + ~20 new)
- **Sensitivity band: {100, 140, 200, 500}**

## Out-of-scope (do NOT pursue in S31)

- Signal-layer tuning of any kind (changing any `src/signals/**` file)
- Regime classifier retuning (changing HMM n_components, ADX window, etc.)
- Validation-framework changes (changing CPCV N, PBO S defaults in production code)
- Template weights in `src/regime/templates.py`
- New data sources — `src/data/**` unchanged
- Holdout evaluation (only after all gates pass, and only ONCE)
- Universe expansion (still 10 assets)
- Paper trading modifications
- Dashboard changes

---

## Execution Order

1. **Preflight:** Run pytest, Tier 1, Tier 2 to verify starting baselines match.
2. **Track 1 Phase 1** (16 experiments) — marginal RM sweeps. ~45 min compute.
3. **Track 2** (4 experiments) — FC ablation. Can run WHILE waiting for Track 1
   Phase 1 results if running sequentially is slow.
4. **Track 3** (3 experiments) — per-book decomposition. Run after Track 2.
5. **Track 1 Phase 2** (4-6 experiments) — combine best marginals. Uses Phase 1 results.
6. **Track 1 Phase 3** (4 experiments, conditional) — bv overlay if Phase 2 cracks PBO.
7. **Track 4** (4-8 experiments, conditional) — HHI penalty, only if Track 1 fails.
8. **Final validation gauntlet** — run on the best 2-3 configs from all tracks.
9. **Morning report** — summarize all findings, update v5_baselines.md.

---

## Session Goal in plain language

S30 proved two things: (1) RM-on crushes PBO from 0.375 to 0.25 but kills
Sharpe, and (2) PBO is a rank-structure problem that parameter sweeps cannot
solve. S31 asks the natural follow-up: **can we soften the RM to keep its
PBO benefit while recovering the Sharpe it destroys?**

The core insight is that the RM's default parameters were calibrated for
equity-style drawdowns, not crypto's routine 25-35% corrections. By relaxing
dd_full_exit from -0.35 to -0.45 or -0.50, raising dd_floor from 0.10 to
0.15-0.20, and potentially disabling or loosening the per-position stop-loss,
the RM should delever less aggressively during normal crypto corrections while
still disrupting the CPCV rank structure enough to keep PBO below 0.30.

As a parallel investigation, Track 2 tests whether the FC book (weakest IC,
synthetic pre-2024 data) is the root cause of rank instability. If removing
FC solves PBO, that's a simpler and more robust fix than RM tuning.

Success means: a single config that passes PBO < 0.30, DSR p < 0.05, CPCV mean
Sharpe > 1.40, all other gates, baked in via kwarg changes to `run_v4_pipeline`.
Failure means: the soft-RM approach doesn't work, the FC ablation is inconclusive,
and the session either pivots to Track 4 (HHI penalty) or escalates to S32 with
a recommendation to rethink the signal layer or validation methodology.

Either way, S31's deliverable is a decision document at
`autoresearch/notes/morning_report_s31.md` with the full experimental results
and a clear recommendation for what S32 should pursue.
