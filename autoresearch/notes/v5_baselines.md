# v5 Pipeline Baselines

**Frozen:** 2026-04-11 (Phase 4 default flip)
**Commit hash:** `d04999d5e865490e189fdfcd066b8ef6ada63ee4`
**Branch:** `feat/v5-pipeline`
**Signal state:** S23 (composite 0.036047)

## ⚠️ REGRESSION WARNING — DO NOT USE AS CANONICAL ⚠️

**The v5 default-mode baseline captured below shows a severe portfolio-level
regression** compared to the Phase 2 pre-flip baseline (weekly mode). Individual
daily-mode subsystem tests all pass, but the full-feature interaction
(daily iteration + RiskManager + CUSUM-cadence rebalancing) produces broken
output on the IS window. This is a **known issue** flagged at the end of Phase 3
and documented here as part of Task 24.

**Recommendation:** either (a) revert Task 23's default flip and keep v5
daily-mode opt-in only, or (b) investigate the interaction between CUSUM
rebalance firing, RiskManager state updates, and cost attribution. Do not
ship this baseline as the canonical v5 until the regression is diagnosed.

---

## Tier 1 (evaluate.py — signal-level, UNCHANGED from pre-v5)

| Metric | Value |
|--------|-------|
| Composite | 0.036047 |
| TF IC (14d) | 0.052031 |
| CT IC (21d) | 0.099035 |
| FC IC (7d) | 0.043200 |
| Mean IC | 0.064755 |
| avg_pairwise_corr | 0.095695 |
| Param count | 25/25 |
| pytest | PASS (924 passed, 3 skipped, 8 deselected) |

**Signal layer is untouched by the v5 refactor.** Tier 1 composite is bit-exact
with pre-v5 and pre-Phase-2 baselines. This is the invariant the refactor preserves.

---

## Tier 2 (evaluate_portfolio.py — v5 default mode = daily + RM + CUSUM)

| Metric | Pre-v5 (evaluate_portfolio simple) | Phase 2 (unified weekly) | **Phase 4 (v5 default)** | Δ vs weekly |
|--------|------------------------------------|--------------------------|--------------------------|-------------|
| IS Sharpe | 0.894409 | 1.246381 | **0.000742** | **−1.246** |
| IS CAGR | +10.81% | +21.67% | **+0.01%** | **−21.66pp** |
| IS Max DD | −11.88% | −17.56% | **−25.30%** | −7.74pp |
| Realized vol (ann) | 11.48% | 15.73% | **6.98%** | −8.75pp |
| CPCV mean Sharpe | 0.914431 | 1.294152 | **−0.306705** | **−1.601** |
| CPCV % positive | 100% (15/15) | 100% (15/15) | **53.33%** (8/15) | −46.67pp |
| PBO | 0.500 | 0.500 | **0.375** | −0.125 |
| n_weeks | 247 | 247 | 249 | +2 |

### Degradation flags from evaluate_portfolio.py

```
SHARPE_DEGRADED:-0.8385 (threshold -0.15)
PBO_DEGRADED:+0.1250 (threshold +0.10)
DD_DEGRADED:-0.0733 (threshold -0.05)
CPCV_DEGRADED:-0.3334 (threshold -0.10)
PBO_FAILED:0.3750 (>= 0.30)
```

**Five of the evaluator's own degradation gates fire.** This is categorically
broken output.

---

## What we know is working

The Phase 3 unit tests (`tests/test_portfolio/test_pipeline_v4.py::TestDailyMode`,
now marked as `@pytest.mark.integration`) all pass when run individually:

- `test_daily_mode_nav_tracking_matches_exp_sum_returns`: NAV = nav_start × exp(Σdaily_returns) to 1e-6
- `test_daily_mode_rebal_fires_on_cusum_events`: CUSUM dates trigger rebalances
- `test_daily_mode_max_interval_fallback_fires_rebalance`: Time-based trigger works
- `test_daily_mode_rebal_threshold_skip_reduces_rebal_count`: Skip logic works
- `test_daily_mode_dd_scale_reduces_exposure_during_drawdowns`: RM never amplifies
- `test_daily_mode_funding_accrues_daily`: 7 × daily ≈ 1 × weekly
- `test_daily_mode_reproducibility_same_fs_same_numbers`: Bit-exact across runs
- `test_daily_mode_output_shapes`: PipelineResult fields populated

So each individual subsystem works **in isolation**. The regression is an
**interaction effect** — some combination of the daily loop, the CUSUM cadence,
and the per-day RiskManager application produces the broken output.

## What we don't know yet

- **Why** the interaction fails. Hypotheses:
  - Realized vol 6.98% (vs 15.73% target) → positions are massively under-sized
  - 344 rebalances with tiered cost drag compounding daily
  - RiskManager stop-loss firing too aggressively at daily cadence
  - Post-skip cost accounting double-charging or under-charging
  - CUSUM event ordering mismatch (string vs datetime lookup)
- Whether the issue is in the daily loop structure itself or in one of the
  feature integrations
- Whether the broken behavior is consistent across short test windows (it
  didn't manifest in any of the 8 unit tests)

## Even weekly-fallback daily mode shows a smaller regression

From the Phase 3 smoke tests, the **daily-mode-with-weekly-fallback** variant
(`enable_cusum_gating=False, enable_risk_manager=False, enable_daily_mode=True`)
produces:

| Metric | Weekly mode | Daily (weekly fallback) | Full daily v5 |
|--------|-------------|-------------------------|---------------|
| Sharpe | 1.246 | 0.671 | 0.001 |
| CAGR | +21.7% | +11.8% | +0.01% |
| Max DD | −17.6% | −36.4% | −25.3% |

The daily iteration alone (without RM/CUSUM) is already a **factor of ~2 Sharpe
regression** from weekly mode — a signal that the daily loop has latent issues
even before RM/CUSUM compound them. The most likely root cause is one of:

1. **Cost attribution**: daily loop applies `compute_tiered_cost` at each rebal
   with current_nav (growing), weekly mode uses nav=nav_start (constant 20000).
   If costs scale wrong with NAV growth, compound drag accumulates.
2. **Weekly-bin misalignment**: Friday-anchored W-FRI resample buckets the
   daily returns into different weekly periods than the weekly-mode rebal
   dates, leading to different aggregate Sharpe.
3. **Granularity filter feedback**: `apply_granularity_filter(target_weights,
   current_nav)` kills positions where `|weight| × nav < $50`. At higher NAV,
   fewer positions get killed — which should HELP. But if this is the only
   difference, the effect should be modest, not ~50%.

---

## Reproduction

```bash
uv run python autoresearch/evaluate.py             # Tier 1: composite 0.036047 (clean)
uv run python autoresearch/evaluate_portfolio.py   # Tier 2: Sharpe 0.000742 (broken)
```

The Phase 2 unified weekly mode can be reproduced on this commit by passing
explicit opt-out kwargs:

```python
from src.portfolio.pipeline_v4 import run_v4_pipeline
result = run_v4_pipeline(
    fs, symbols,
    enable_daily_mode=False,
    enable_risk_manager=False,
    enable_cusum_gating=False,
)
# Sharpe 1.246381, CAGR 21.7%, Max DD -17.6%
```

The golden regression test (`tests/test_portfolio/test_pipeline_v4.py::
TestWeeklyModeGolden::test_legacy_weekly_mode_matches_cli_baseline`) confirms
this path still produces the Phase 2 baseline bit-exact.

---

## Next steps (blocker for Task 25 tag + archival)

Until the regression is diagnosed, this document deliberately does **not**:
- Tag the commit as `v5-pipeline` (would imply this is a release-worthy baseline)
- Archive `autoresearch/results_detail.jsonl` → `results_detail_pre_v5.jsonl`
  (would imply a clean cut to a new baseline)

Task 25 is on hold pending a decision:

**Option A — Revert Task 23's default flip.** Leave `enable_daily_mode=False,
enable_risk_manager=False, enable_cusum_gating=False` as defaults. The v5
refactor's primary value (pipeline unification) is preserved. Daily mode
remains available as opt-in for future investigation. Tier 2 baseline reverts
to Phase 2 numbers (Sharpe 1.246).

**Option B — Investigate first.** Diagnose the cost-attribution or aggregation
bug in `_run_daily_mode`, fix it, re-measure, then flip defaults only after
the numbers are sane.

**Option C — Flip daily mode ONLY, keep RM + CUSUM off.** Middle ground. The
~2x Sharpe regression on daily mode alone is still concerning but less
catastrophic than the full-feature case.

My recommendation: **Option A** (revert). The refactor's value is already
captured by Phase 2's unification. Ship that as v5.1 and treat daily mode as
an experimental opt-in pending debugging.
