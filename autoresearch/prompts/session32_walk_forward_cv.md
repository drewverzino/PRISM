# Autoresearch Session 32 — Walk-Forward Cross-Validation

## Context

S31 (2026-04-12) exhausted all portfolio-layer approaches to cracking PBO < 0.30.
27 experiments across 4 tracks confirmed that PBO=0.375 is a structural floor caused
by regime-calendar misalignment in CPCV — not overfitting. The 2020-2021 bull
sub-periods dominate IS CPCV ranks and collapse OOS in 2022; combinatorial sampling
creates artificial cross-regime train/test pairs that a sequential strategy would
never encounter in deployment.

Starting state (committed, `feat/v4-architecture` @ `124aa3f`):
  - IS Sharpe: 1.6816
  - CPCV mean Sharpe: 1.7551 (15/15 positive)
  - PBO: 0.3750 (FAIL vs 0.30 threshold)
  - DSR p (n=147): 0.003764 (PASS)
  - Bootstrap CI lower: 0.7676 (PASS)
  - Paper trading: running since Jan 2026, no kill switch

The master spec and full S31 findings are in:
  - autoresearch/notes/morning_report_s31.md
  - wiki/experiments/sessions/session_31_pbo_cracking.md
  - docs/PRISM_spec.md

---

## Primary Goal

**Implement walk-forward cross-validation (WFCV) as a supplementary validation
gate alongside CPCV+PBO.** The hypothesis is that WFCV — which always tests
sequentially after training — avoids the artificial cross-regime rank inversions
that cause PBO=0.375, and will show consistent OOS generalization for
combined_e2_bv26.

A positive WFCV result does NOT replace the PBO gate. It supplements it with
a different generalization question: "does the strategy work in the next period
after training on history?" vs. PBO's "is the IS rank ordering stable across
combinatorial sub-period pairs?"

Success criterion: walk-forward OOS Sharpe > 0.0 in all 3 folds AND annualized
OOS Sharpe > 0.50 averaged across folds. If achieved, document as a supplementary
pass and update the validation framework summary.

---

## Design Spec

### Fold structure (expanding window, preferred)

| Fold | Train period | Test period | Approx OOS obs |
|------|-------------|-------------|----------------|
| 1 | 2020-01-01 – 2021-12-31 | 2022-01-01 – 2022-12-31 | ~52 weeks |
| 2 | 2020-01-01 – 2022-12-31 | 2023-01-01 – 2023-12-31 | ~52 weeks |
| 3 | 2020-01-01 – 2023-12-31 | 2024-01-01 – 2024-12-31 | ~52 weeks |

Total OOS: ~156 weekly observations across 3 independent annual folds.

Use expanding window (not rolling): the regime classifier and IC weights benefit
from more history, and there is no evidence that older data is harmful.

### Purge and embargo

Apply the same purge/embargo as CPCV:
  - Purge: 1 week before each test period start
  - Embargo: 2 weeks after each test period end (only relevant if folds overlap,
    which they don't in expanding window — still apply for consistency)

### What must be refit per fold (CRITICAL — no leakage)

For each fold, using ONLY data up to the end of the train period:

1. **HMM regime classifier** — refit the 3-state diagonal Gaussian HMM on
   the train period only. Use the same 20-random-restart procedure and state
   sorting as the full-sample HMM. DO NOT use the full-period HMM labels
   to condition any training-period features.

2. **IC weights** — compute rolling book IC weights using only train-period
   returns. The IC weights used in the test period should be the last
   expanding-window IC estimate from the end of the train period.

3. **FeatureStore normalization** — any z-score or rolling standardization must
   use parameters (mean, std) estimated from the train period only, applied
   to test period data. Check: does the current FeatureStore compute z-scores
   on the full dataset? If so, this needs per-fold re-computation.

4. **Vol estimates** — Parkinson vol is rolling (21-day), so it's naturally
   causal. No issue here as long as the pipeline doesn't forward-fill across
   the train/test boundary.

5. **CUSUM events** — recompute CUSUM filter on train period only; apply
   pre-computed threshold to test period returns for gating.

The run_v4_pipeline() call for the TEST period should use the model objects
fitted on the TRAIN period. This may require adding a `pretrained_regime_model`
or `pretrained_ic_weights` injection point to the pipeline, OR running the
full pipeline on the combined [train+test] period and slicing only the test
portion of the output returns — but ONLY if the pipeline is already causal
(no lookahead in feature computation).

Check whether slicing is safe before implementing injection. Read
src/portfolio/pipeline_v4.py and src/data/features.py carefully first.

### Metrics to compute per fold and in aggregate

Per fold:
  - OOS annualized Sharpe
  - OOS CAGR
  - OOS max drawdown
  - OOS realized vol
  - OOS hit rate (% positive weekly returns)
  - n_rebalances in test period

Aggregate (across 3 folds):
  - Mean OOS annualized Sharpe
  - Min OOS Sharpe (worst fold)
  - % folds with positive Sharpe
  - Aggregate OOS return series: concatenate test-period returns, compute
    aggregate annualized Sharpe and max drawdown as if trading sequentially
  - Compare aggregate OOS Sharpe to BTC buy-and-hold over same period

### Benchmark comparison

For each test period, compute BTC buy-and-hold Sharpe and CAGR. The strategy
must exceed BTC B&H Sharpe in at least 2 of 3 folds to constitute a meaningful
result. If it doesn't, document why (e.g., 2022 bear market fold is expected
to be the hard case).

---

## Implementation plan

### Step 1 — Audit pipeline for per-fold refitting safety

Read src/portfolio/pipeline_v4.py and src/data/features.py. Answer:
  (a) Does FeatureStore.get_returns(), get_vol(), etc. compute features on the
      full date range passed to it, or does it use a rolling causal window?
  (b) Are there any .fit() style calls (StandardScaler, etc.) on the full dataset?
  (c) Is it safe to run run_v4_pipeline(fs, symbols, start=train_start,
      end=test_end) and slice the output, or does the HMM/IC fitting inside
      the pipeline use future data?

Document your findings before writing any code.

### Step 2 — Implement src/validation/walk_forward.py

New module. Public API:

  def run_walk_forward_cv(
      fs: FeatureStore,
      symbols: list[str],
      folds: list[tuple[str, str, str, str]],  # [(train_start, train_end, test_start, test_end)]
      base_kwargs: dict,                         # run_v4_pipeline kwargs (combined_e2_bv26)
      purge_weeks: int = 1,
      embargo_weeks: int = 2,
      benchmark_symbol: str = "BTC",
  ) -> WalkForwardResult:
      ...

  @dataclass
  class WalkForwardResult:
      fold_results: list[WalkForwardFold]
      aggregate_sharpe: float
      aggregate_cagr: float
      aggregate_max_dd: float
      aggregate_return_series: pd.Series
      pct_folds_positive: float
      mean_fold_sharpe: float
      min_fold_sharpe: float
      benchmark_comparison: list[dict]  # per-fold BTC vs strategy

  @dataclass
  class WalkForwardFold:
      fold_id: int
      train_start: str
      train_end: str
      test_start: str
      test_end: str
      oos_sharpe: float
      oos_cagr: float
      oos_max_dd: float
      oos_realized_vol: float
      oos_hit_rate: float
      n_rebalances: int
      oos_return_series: pd.Series
      btc_bh_sharpe: float
      btc_bh_cagr: float

If the audit (Step 1) shows the pipeline is safe to slice, implement WFCV by
running run_v4_pipeline over each fold's [train_start, test_end] window and
slicing test_start:test_end from the returned daily_returns. If not safe,
implement a lightweight fold runner that re-initializes the HMM and IC weights
from scratch for each fold.

### Step 3 — Add tests (tests/test_validation/test_walk_forward.py)

Minimum 4 tests:
  - test_walk_forward_returns_correct_number_of_folds
  - test_walk_forward_oos_periods_are_non_overlapping
  - test_walk_forward_train_period_does_not_bleed_into_test (spot check that
    features computed in fold 1 train do not use data from fold 1 test)
  - test_walk_forward_aggregate_sharpe_consistent_with_concatenated_returns

### Step 4 — Run WFCV on combined_e2_bv26

Script: scripts/s32_walk_forward.py

Run the 3-fold WFCV on combined_e2_bv26 (same kwargs as the S31 baseline):
  base_vol_target=0.26
  regime_conditional_cusum={"trending": 0.06, "choppy": 0.06, "stress": 0.08}
  max_rebal_interval_days=14
  enable_cusum_gating=True
  enable_daily_mode=True
  enable_risk_manager=False

Also run on the BTC buy-and-hold benchmark for each fold.

Save results to: autoresearch/notes/session32_results/walk_forward_results.json

### Step 5 — Interpret and document

Apply the backtest interpretation checklist from CLAUDE.md before reporting
any numbers. Specifically:
  - Lookahead check: verify no future data in any fold's feature computation
  - Sample size: 52 OOS obs per fold is small — report confidence intervals
  - Regime coverage: fold 1 (2022) is the bear market fold — flag if it fails
  - Cost realism: costs must be included (same 12-18bps as CPCV)

If all 3 folds show positive OOS Sharpe:
  → Document as "WFCV PASS" in autoresearch/notes/session32_results/
  → Update src/validation/ to expose run_walk_forward_cv via CLI
  → Update wiki validation_framework page with WFCV as a supplementary gate
  → This does NOT replace PBO — document both results going forward

If any fold shows negative OOS Sharpe:
  → Diagnose which fold and why (regime composition, specific events)
  → Do NOT immediately conclude failure — 2022 is a known hard period for
    trend-following. Report with context.

---

## Secondary goal (time permitting): CT book signal triage

S31 Track 3 found CT standalone has CPCV std=0.986 and only 8/15 positive OOS
paths. If WFCV implementation completes with time remaining:

Run 3 CT triage experiments:
  1. CT with activation gate tightened to 3/4 (from 2/4)
  2. CT with the weakest standalone signal zeroed (identify via IC decomposition)
  3. CT signals reweighted by rolling IC stability (lower weight to high-variance signals)

For each: run full CPCV + PBO. Accept only if CT standalone CPCV std < 0.70.
Do NOT count these against the DSR trial budget for WFCV experiments.

---

## Hard constraints

- DO NOT touch template weights in src/regime/templates.py
- DO NOT use holdout data (final 20% of history) for any WFCV fold or diagnostics
- DO NOT optimize any parameter against WFCV OOS results (WFCV is evaluation only)
- DSR trial count: S31 ended at ~147 trials. Add WFCV runs to the count.
  At n=200, combined_e2_bv26 DSR p=0.0156 (still passes). At n=267 (S31 end),
  still passes. Do not exceed n=300 primary experiments without re-checking DSR.
- The WFCV implementation must be in src/validation/ (not scripts/) so it is
  part of the permanent validation framework

---

## Preflight (run first, before any implementation)

  uv run pytest tests/ -q                    # must pass
  uv run python autoresearch/evaluate.py     # must show composite=0.036047

If either fails, stop and diagnose before proceeding.

---

## End of session deliverables

  1. src/validation/walk_forward.py — implemented and tested
  2. scripts/s32_walk_forward.py — experiment script
  3. autoresearch/notes/session32_results/walk_forward_results.json — raw results
  4. autoresearch/notes/morning_report_s32.md — full findings + interpretation
  5. wiki/experiments/sessions/session_32_walk_forward_cv.md — session wiki page
  6. wiki/index.md + wiki/log.md — updated
  7. All changes committed
