# Session 26 — S24 revert + CAGR diagnostic

**Date:** 2026-04-11
**Status:** COMPLETE
**Work type:** Revert + diagnostic (no new experiments)
**DSR trial count:** 26 (unchanged — no new experiments this session)

---

## Summary

This session completed three things:

1. **Ran and evaluated S24-1/S24-2 (GARCH + MSM)** — both were accepted through their
   pre-registered gates in session 24, but cumulative CPCV degradation was -0.198
   (0.998 → 0.800). S25 (asset-conditional MSM) was pre-registered and rejected (0.800
   → 0.732). See session_24.md and session_25.md for full records.

2. **Reverted S24-1 (GARCH) and S24-2 (MSM)** — returned to S23 baseline.
   CPCV confirmed: 15/15, mean Sharpe 0.998 ± 0.552.

3. **Full CAGR diagnostic** — investigated the gap between the "20% CAGR" figure seen
   in old simulations and the actual v4 IS performance.

---

## S24 revert

### Changes

- `src/signals/books/tf.py`: `garch_std_residual` weight 1.0 → **0.0**
- `src/signals/books/fc.py`: `msm_carry_regime` weight 1.0 → **0.0**

Both functions (`_compute_garch_std_residual`, `_compute_msm_carry_regime`) remain in
the codebase as documented stubs. Guard clauses prevent any compute overhead at runtime.

### Why reverted

The IS overfit pattern was confirmed by comparing metrics before/after S24:

| State | CPCV Sharpe | IS Sharpe | IS CAGR |
|-------|-------------|-----------|---------|
| S23 baseline | **0.998** | 0.45 | +6.5% |
| S24-2 (GARCH + MSM active) | 0.800 | 0.68 | +11.1% |

Adding GARCH and MSM improved IS appearance (+0.23 IS Sharpe, +4.6% CAGR) while
degrading OOS CPCV robustness (-0.198). This is the canonical overfitting signature:
the model-based signals learned IS-specific patterns. The correct choice for a system
approaching live deployment is higher OOS robustness, not IS appearance.

S25 (asset-conditional MSM — exclude ETH/SOL) was rejected because excluding those
assets degraded CPCV Sharpe further (0.800 → 0.732), revealing that the MSM signal's
contribution in the FC book was partially structural (size suppression on volatile assets)
rather than purely predictive. This is documented in session_25.md.

---

## CAGR diagnostic

### Source of the "20% CAGR" claim

The `analysis/full_simulation/run_simulation.py` script and CLAUDE.md referenced a
"$1K → $2,288" equity curve (~22% CAGR). Investigation revealed this figure is stale:

- **Old $1K→$2,288 figure**: generated at a previous development state before autoresearch
  reverted several signals for PBO regression (S18: funding_extreme 7d avg, FC stability
  EWM chain). The current `_run_pipeline` is that SYSTEM AFTER those reverts.

- **Current `_run_pipeline` (v3/4-book) over full dataset (2019–2026, 364 weeks)**:
  CAGR +2.0%, Sharpe 0.240. Not 20%.

- **Current v3 over 2022–2026 IS window**: CAGR −0.1%, Sharpe 0.05.
  The 4-book architecture significantly underperforms v4 on the honest IS period.

### Actual v4 performance (S23 baseline, 2022–2026)

| Metric | Value | Notes |
|--------|-------|-------|
| IS CAGR | +6.5% | Costs included, 194 weeks |
| IS Sharpe | 0.45 | Full-path IS, conservative estimate |
| IS Max DD | −20.8% | Convex drawdown scaler active |
| CPCV Sharpe | **0.998** | OOS sub-period estimate, 15/15 paths |

### CAGR expectations going forward

The IS CAGR of 6.5% is lower than the CPCV-implied estimate, which is expected —
the full IS path happens to be toward the lower end of the path distribution (±0.552 SD).
The CPCV mean is the correct forward estimator.

Applying a 30–40% OOS haircut to CPCV Sharpe (0.998):
- Conservative OOS Sharpe: 0.60–0.70
- At 15% vol target: expected OOS CAGR ≈ **9–10.5%**
- At 20% vol target: expected OOS CAGR ≈ **12–14%**

**Primary lever to increase CAGR without additional signal risk:**
Raise vol target from 15% → 20%. This requires updating `_BASE_VOL_TARGET` in
`_run_pipeline_v4` from `0.30 × (N_full/N_trade)` to `0.40 × (N_full/N_trade)`.
No signal changes. No new parameters. Same Sharpe, proportionally higher CAGR.

---

## Confirmed findings

1. v4 (TF/CT/FC) outperforms v3 (TFL/TFS/CTL/CTS) on the 2022–2026 IS window by
   a large margin (+6.5% vs −0.1% CAGR). The 4-book architecture is definitively worse.

2. Model-based stubs (GARCH, MSM) at this stage of development overfit the IS data.
   They should only be reconsidered after paper trading provides ≥8 weeks of genuine OOS
   data, at which point there is a real OOS return series to validate against.

3. The S23 architecture (3-book v4 + universe curation + LW correlation + vol calibration)
   is the cleanest and most OOS-robust state achieved. CPCV 15/15 is the ceiling of what
   the path count metric can show.

4. IS CAGR is a poor guide at this universe size (7 assets) and IS window (194 weeks).
   CPCV Sharpe is the right primary metric. IS CAGR should be used for sanity checking
   (confirming positive returns and rough magnitude), not for signal selection.

---

## Next steps

1. **Vol target decision** — run `backtest-v4` at vol_target 20% (change `0.30` to `0.40`
   in `_run_pipeline_v4`) to measure CAGR uplift. Pre-registration not needed (no signal
   change, single structural parameter, theory-derived).

2. **Paper trading** — 0 weeks of genuine forward data logged. This is the highest-value
   gap. Start `scripts/paper_trade.py` and let it accumulate.

3. **Autoresearch block** — if signal improvements are desired, run a new autoresearch
   session on the S23 baseline. The evaluator is compatible. 18 prior sessions left the
   composite at +0.0360; further marginal improvements are possible via modification/
   substitution of existing signals (not addition of new ones at 25/25 param budget).
