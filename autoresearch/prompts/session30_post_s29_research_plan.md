# Autoresearch Session 30 — Post-S29 Research Plan

**Drafted:** 2026-04-11 (end of S29)
**Intended start:** after S29 validation results + default flip (if approved)
**Branch strategy:** S30 starts from the committed S29 state plus
`validate/s29-cusum-0.06` if the candidate passes validation. S30 tracks are
additive on top of that.

**IMPORTANT:** this is a structural-change session, not another parameter
sweep. Track 1 requires a new feature in `src/portfolio/pipeline_v4.py`,
and Track 2 is a localized bug fix to `src/portfolio/risk.py`. S29's
"do not touch internals" constraint is LIFTED for S30.

---

## Primary Goal

**Reach validation-ready status by cracking the PBO gate below 0.30.**
Per the S29 validation addendum
(`autoresearch/notes/morning_report_s29_validation_addendum.md`), even the
S29 candidate `(0.06, 14)` has PBO = 0.375 — a massive improvement from
the 0.750 default, but still failing the strict gate at `< 0.30`. Neither
config is authorized for live deployment.

### S30 primary success criterion (non-negotiable)

**Find a config where ALL validation gates pass simultaneously:**
- PBO < 0.30 (currently 0.375 at best)
- DSR p < 0.05 (passes at all tested trial counts on both configs)
- Regime grid ≥ 3 of eligible cells positive (passes on both)
- CPCV % positive ≥ 11/15 (100% on both)
- Bootstrap CI lower bound > 0 (passes on both)
- CPCV std Sharpe ≤ 0.30 (currently 0.2148 at default, 0.4166 at candidate
  — candidate FAILS this secondary criterion; the default passes it)

The CPCV std Sharpe criterion is new for S30 — it's a response to the
S29 validation finding that the candidate's OOS-path variance nearly
doubled. See addendum section 2.

### S30 secondary questions

Act on the three concrete open questions S29 surfaced:

1. **Can a regime-conditional CUSUM threshold capture the 2024 rally upside
   while damping the 2022-11-01 (FTX) over-reaction that accounts for
   ~1/3 of the v5 default's extra drawdown?** (Track 1 — primary PBO lever)

2. **Can `enable_risk_manager=True` be made the v5 default after fixing
   the RM per-position stop-loss scale-mismatch bug (Bug 6 in
   `autoresearch/notes/v5_baselines.md`)?** (Track 2)

3. **What `base_vol_target` value hits the 15% annualized vol target AND
   preserves PBO ≤ 0.5 (after the S29 default flip to `cusum=0.06`)?**
   (Track 3)

Diagnostic:

4. **Why is PBO so sensitive to small rank-structure perturbations at the
   specific (0.05, 14) intersection?** Not a behavior change, just
   understanding. May inform Track 1 threshold selection. (Track 4)

---

## Baselines (frozen at session start)

From `scripts/s29_validate_candidate.py` results (raw JSON at
`autoresearch/notes/session29_sweeps/validation_candidate.json`):

| Metric | v5 default (0.05, 14) | S29 candidate (0.06, 14) |
|---|---|---|
| IS Sharpe | 1.4239 | **1.5832** |
| IS CAGR | +22.38% | **+25.06%** |
| IS Max DD (weekly) | −19.46% | **−18.65%** |
| Realized vol (ann) | 14.18% | 14.12% |
| CPCV mean Sharpe | 1.4607 | **1.6382** |
| **CPCV std Sharpe** | **0.2148** | **0.4166** (worse — candidate is more variable) |
| CPCV % positive | 15/15 | 15/15 |
| **PBO** | **0.7500 ⚠** | **0.3750** (still FAILS < 0.30 gate) |
| DSR p-value (n=100) | 0.0000 | 0.0001 |
| DSR p-value (n=500) | 0.0000 | 0.0411 (marginal at high trial count) |
| Regime grid | **3 / 3 eligible** (high_vol_neg_trend skipped, n=15) | **3 / 3 eligible** |
| Bootstrap CI (95%) | [0.4818, 2.3685] | [0.6716, 2.5117] (tighter lower bound) |
| n_rebals | 328 | 278 |
| **Full validation gates passed** | **FAIL (PBO)** | **FAIL (PBO)** |

**Critical framing.** Neither config passes `validate full`. Both fail
only on the PBO gate — all other gates (DSR, regime grid, bootstrap CI)
pass on both. The S29 validation addendum confirmed the candidate is a
strict improvement on 5 of 7 metrics (dominated only on CPCV std Sharpe),
but it is NOT a production-ready config.

**Starting state for S30.** Assume the default has been flipped to
`(cusum_threshold=0.06, max_rebal_interval_days=14)` (a one-line kwarg
change; no structural implications). All S30 experiments compare against
this new baseline.

If the user decides NOT to flip (e.g., prefers the v5 default's tighter
CPCV distribution), S30's Track 1 experiments are run with both baselines
as controls and the regime-conditional CUSUM work is evaluated against
both separately.

---

## Research Tracks (priority order)

### Track 1 — Regime-conditional CUSUM threshold (HIGHEST priority)

**Hypothesis.** S29 Track 4 showed CUSUM events cluster 1.57× in stress
regimes and 0.77× in trending regimes. S29 Track 5 showed the extra Max DD
at the v5 default is attributable to CUSUM firing on the FTX crash
(2022-11-01) and forcing a rebalance into the downtrend. A regime-conditional
threshold — **higher in stress, lower in trending** — should:

- Reduce CUSUM event count in stress from 9.84% → ~6% (match baseline)
- Increase event count in trending from 12.18% → ~18% (react faster to
  rally starts)
- Keep choppy unchanged (it's already neutral at 1.00×)

**Expected direction of effect.** Sharpe up ~0.05, Max DD shrinks by ~2-4 pp
at the daily level, PBO roughly unchanged (PBO is sensitive to cadence
symmetry, not per-regime timing).

**Implementation.** New function in `src/portfolio/pipeline_v4.py`:

```python
def _precompute_regime_conditional_cusum(
    fs: FeatureStore,
    blended_posterior: pd.DataFrame,
    thresholds: dict[str, float],
    # e.g. {"trending": 0.05, "choppy": 0.06, "stress": 0.08}
) -> pd.DatetimeIndex:
    """Compute CUSUM events with regime-conditional threshold.

    For each day, look up the dominant regime state from blended_posterior,
    apply the corresponding threshold to the running BTC CUSUM state, and
    fire an event if the regime-specific threshold is breached. Stateful
    (the CUSUM accumulator carries across days), but the threshold
    it's compared against is looked up fresh each day.
    """
```

Wire into `_run_daily_mode` behind a new kwarg
`regime_conditional_cusum: dict[str, float] | None = None`.
If the kwarg is None, use the existing `_precompute_cusum_events` path
(bit-exact with current v5 default).

**Experiments:**

| Config | trending | choppy | stress | Rationale |
|---|---|---|---|---|
| E1 static (control) | 0.06 | 0.06 | 0.06 | Matches S29 default (control) |
| E2 stress-high | 0.06 | 0.06 | 0.08 | Damp only stress over-reactivity |
| E3 trending-low + stress-high | 0.05 | 0.06 | 0.08 | Match hypothesis exactly |
| E4 strong asymmetric | 0.04 | 0.06 | 0.10 | Aggressive variant |
| E5 monotone reverse | 0.08 | 0.06 | 0.04 | Falsifier: if this wins, the hypothesis is wrong |

**Success criteria.** E3 or E4 beats E1 (the static control) on at LEAST
Sharpe + daily Max DD simultaneously, with CPCV mean up and PBO not worse.
E5 must NOT win — if it does, the hypothesis is wrong and the causal
story from S29 Track 5 needs revision.

**New tests.**
1. `test_regime_conditional_cusum_event_count_per_regime` — verifies
   that event density per regime matches the configured threshold
   (stress-high config should have fewer events per stress day than
   stress-low config).
2. `test_regime_conditional_cusum_none_bit_exact_with_static` — verifies
   that `regime_conditional_cusum=None` produces results bit-exact with
   the current v5 default.
3. `test_regime_conditional_cusum_threshold_equal_bit_exact_with_static` —
   a uniform `{trending: 0.06, choppy: 0.06, stress: 0.06}` should also
   be bit-exact with `cusum_threshold=0.06`.

### Track 2 — Fix Bug 6 (RM stop-loss scale mismatch)

**Context.** Documented in `autoresearch/notes/v5_baselines.md`. The
`RiskManager.apply()` per-position stop-loss compares **unweighted** asset
cumret to a **weight-scaled** threshold:

```python
step_vol = w * vol * sqrt(periods_per_step / 252)
threshold = -sigma * step_vol
if _position_cumret[asset] < threshold:   # bug: lhs unweighted, rhs weighted
    adjusted[asset] = 0.0
```

For `w=0.10` and `asset_vol=0.50`, the threshold is `-0.945%` of portfolio,
but `_position_cumret[asset]` accumulates the ASSET's unweighted returns.
A 0.945% BTC drop would kill a 10% BTC position — too tight for a market
where 1-2% daily moves are routine.

**The fix (two options, pick one):**

**Option A — weight the cumret:**
```python
# accumulate WEIGHTED contribution instead of unweighted asset return
self._position_cumret[asset] = self._position_cumret.get(asset, 0.0) + \
    float(asset_returns.get(asset, 0.0)) * float(w)
# threshold stays weight-scaled
```

**Option B — unweight the threshold:**
```python
# divide threshold by weight so it's comparable to unweighted cumret
step_vol = vol * sqrt(periods_per_step / 252)   # drop the `w *`
threshold = -sigma * step_vol
```

Option A is preferred because it preserves the semantics that
`_position_cumret` represents contribution to portfolio P&L (comparable
across positions of different sizes). Option B makes the threshold the
ASSET's typical move, which doesn't scale with position size.

**Blocker.** The existing test
`test_daily_cadence_stop_loss_triggers_faster_than_weekly` was written for
the buggy semantics — it will need to be updated. Do NOT change the test's
assertion before understanding whether the test is exercising the *scale
of the stop-loss* or the *cadence of the stop-loss check*. If it's the
cadence, the test is valid and just needs its expected values bumped to
match the new scale; if it's the scale, the test was implicitly asserting
the bug and should be rewritten.

**Validation after fix.** Rerun the validation gauntlet on
`(cusum=0.06, mi=14, enable_risk_manager=True)` and confirm:
- CPCV mean Sharpe doesn't drop by more than 0.10 vs RM-off baseline
- PBO doesn't rise above 0.50
- Max DD improves (RM's job is to cap DD; if it's not reducing DD, the
  fix is wrong)

**Exit criterion.** If the fix passes validation, flip
`enable_risk_manager=True` as the default in `run_v4_pipeline`.
If not, file as "RM design needs rework" and leave
`enable_risk_manager=False`.

### Track 3 — Vol-target calibration

**Context.** S29 Track 7 showed:
- `base_vol_target=0.30` (current default) → 14.18% realized (under-shoot)
- `base_vol_target=0.35` → 15.20% realized (closest to target, but PBO=0.750)
- `base_vol_target=0.25` → 12.92% realized (under-levered, PBO=0.500)

The gap around `base_vol_target ∈ (0.28, 0.31)` is unexplored.

**Experiments.** Pure parameter sweep at the NEW default `(cusum=0.06, mi=14)`:

```
base_vol_target ∈ {0.26, 0.27, 0.28, 0.29, 0.30, 0.31, 0.32, 0.33}
```

**Success criteria.** Find a `base_vol_target` that satisfies both:
- Realized vol in [14.8%, 15.2%] (within 20 bps of target)
- PBO ≤ 0.50 at the new default cadence

If no value satisfies both, the vol target is structurally under-shooting
and Track 3b kicks in.

**Track 3b (conditional on 3 failing).** Investigate WHY the constructor's
vol scaling is non-linear. Hypothesis: the Ledoit-Wolf correlation
adjustment is over-damping at certain regime states; look at
`compute_vol_scalar(port_ic)` and see if the IC-dependent scalar is
trimming vol below target.

### Track 4 — PBO rank-sensitivity investigation (DIAGNOSTIC)

**Purpose.** Understand WHY PBO = 0.750 at the specific `(0.05, 14, 0.30)`
corner is so brittle to small perturbations. Not a behavior change — just
understanding.

**Method.** Inspect the CSCV decomposition of the PBO computation for the
v5 default vs the candidate:
1. Get the full 15-path CPCV Sharpe series for both configs
2. For each of the S=8 CSCV submatrices, compute the rank of the "train"
   subset's best config against the "test" subset's ordering
3. Identify which submatrix split is causing the PBO difference

If there's a specific sub-period in the submatrix split where the v5
default's rank flips strongly (e.g., a 2023 chunk where 0.05 was best
in-sample but worst out-of-sample), that's the smoking gun.

**Output.** A short diagnostic doc at
`autoresearch/notes/pbo_rank_sensitivity.md` documenting the cause. No
code changes unless the cause is a bug in the PBO implementation (which
is unlikely — the PBO math is standard).

### Track 5 (optional) — Re-run full validation at the new default

**Purpose.** Rigorously re-validate the new default with all gates passing,
explicitly documenting the trial count. This is the "sign off" step before
treating `(0.06, 14)` as the operational default.

**Deliverable:**
1. Full `validate full` run with `cusum_threshold=0.06` (not the CLI default)
2. DSR with corrected trial count (S29+1 new track-family = ~105-120 total)
3. Bootstrap CI
4. All results logged to `autoresearch/notes/validation_post_s29_default.json`

**Success criteria.** All gates pass at `n_trials=100` (primary), with
sensitivity band `{50, 200, 500}` also all passing.

---

## Evaluation Protocol

### Gate 0 — pytest

```bash
uv run pytest tests/ -q --tb=line
```

Expected: **925-927 passed** (current baseline 924 plus the 3 new tests
for Track 1 regime-conditional CUSUM). Integration tests excluded.

### Tier 1 — signal composite

```bash
uv run python autoresearch/evaluate.py
```

Expected: **0.036047** (unchanged — S30 doesn't touch the signal layer).

### Tier 2 — portfolio backtest

```bash
uv run python autoresearch/evaluate_portfolio.py
```

Using the S30 starting default. If `(0.06, 14)` was flipped, expected
Sharpe ~1.58, CPCV mean ~1.64, PBO ~0.375.

### Metric definitions

Same as S29 (see `autoresearch/prompts/session29_daily_mode_characterization.md`).

---

## Hard Constraints

- **Do not touch the signal layer.** `src/signals/**` is still off-limits.
- **Do not touch the regime classifier.** `src/regime/rule_based.py`,
  `src/regime/hmm.py`, `src/regime/blender.py` are off-limits except for
  READING — Track 1 needs to consume `blended_posterior` but must not
  modify how it's computed.
- **Do not touch the validation framework.** `src/validation/**` is
  off-limits for modifications. Reading is fine.
- **Do not touch the holdout.** The holdout is only run after all Track 1
  and Track 2 validation gates pass, and only ONCE, with explicit log entry.
- **Do not change template weights in `src/regime/templates.py`.**
- **Do not push or create PRs without explicit user authorization.**

## Allowed modifications (expanded vs S29)

- `src/portfolio/pipeline_v4.py`: ADD a new function for regime-conditional
  CUSUM events. Wire it behind a new kwarg. Do NOT modify the existing
  `_precompute_cusum_events` function or the fallback path.
- `src/portfolio/risk.py`: fix Bug 6 (scale mismatch in
  `RiskManager.apply()`). Update the associated test in
  `tests/test_portfolio/test_pipeline_v4.py` (if that's where the stop-loss
  test lives) to match the fixed semantics.
- `tests/`: add new unit tests for Track 1's regime-conditional CUSUM.

---

## Hard Stop Conditions

Stop the session and write a morning report if:

1. **Tier 1 composite drifts from 0.036047.** Signal layer was accidentally
   touched. Revert and investigate.
2. **Golden regression test
   `TestWeeklyModeGolden::test_legacy_weekly_mode_matches_cli_baseline`
   fails.** Weekly-mode bit-exact invariant was broken.
3. **Full pytest drops below the starting baseline (expected 925-927).**
   Something broke in the test suite.
4. **Any Track 1 experiment produces PBO > 0.85.** Regime-conditional CUSUM
   is over-adapting — revert the kwarg change and investigate.
5. **RM-on (Track 2) produces CPCV %positive < 11/15.** The RM fix is
   wrong or the RM design is fundamentally incompatible with the v5 cadence.
6. **Track 3 sweep produces no point in the `[14.8%, 15.2%]` vol range.**
   Structural vol-target miscalibration — escalate to Track 3b.

---

## Checkpoint Protocol

- Every 3 experiments on any one track → commit + append to session log
  at `autoresearch/notes/session30_log.md`.
- End of each track → write a short summary to
  `wiki/experiments/sessions/session_30_*.md`.
- End of session → write morning report at
  `autoresearch/notes/morning_report_s30.md`.

## Out-of-scope (do NOT pursue in S30)

- Signal-layer tuning of any kind (changing any `src/signals/**` file)
- Regime classifier retuning (changing HMM n_components, ADX window, etc.)
- Validation-framework changes (changing CPCV N, PBO S, DSR trial counting)
- Template weights in `src/regime/templates.py`
- New data sources — `src/data/**` unchanged
- Holdout evaluation (only after all gates pass, and only ONCE)
- Universe expansion (still 10 assets)
- Full-backtest integration with Coinbase CFM (Phase 2 work)

## Session Goal in plain language

S29 found a better parameter setting `(cusum=0.06, mi=14)` and characterized
WHY the old default was bad. S30 acts on the remaining open questions:

1. Can we get ANOTHER 5-10% Sharpe by making the CUSUM threshold adapt to
   the regime state?
2. Can we finally turn on the RiskManager after fixing Bug 6?
3. Can we actually hit the 15% vol target while keeping PBO in check?

Success means: any one of these three tracks produces a strict dominance
over the S29 candidate, validated end-to-end, with a single-line kwarg
change to bake it in as the new default. Failure just means the S29 candidate
stands as the current best config and the open questions remain open.

Either way, S30's deliverable is a decision document that updates
`autoresearch/notes/v5_baselines.md` with the final S30 state.
