# Session 32 — Morning Report

**Date:** 2026-04-12/13
**Branch:** `feat/v4-architecture`
**Starting commit:** `124aa3f docs(s31): morning report, session wiki, and experiment results`
**Ending commit:** `7b44fe9 feat(s32): switch daily mode to expanding-window causal IC weights`

**Session objective:** Implement walk-forward cross-validation (WFCV) as a
supplementary validation gate. Test whether combined_e2_bv26 generalizes
sequentially across annual test periods.

**Outcome: WFCV implementation led to discovery and fix of a critical IC weight
lookahead leak that inflated all prior IS and CPCV numbers by ~38%. After
switching to causal expanding-window IC weights, honest IS Sharpe is 1.04
(was 1.68). WFCV PASS with clean pipeline: 3/3 folds positive, mean Sharpe 1.17.**

---

## Starting state (verified, preflight)

```
pytest                 : 956 passed, 3 skipped, 13 deselected
Tier 1 composite       : 0.036047
v5 default             : combined_e2_bv26 committed
IS Sharpe              : 1.6816  <-- LEAKED (discovered this session)
CPCV mean Sharpe       : 1.7551  <-- LEAKED
PBO                    : 0.3750
DSR p (n=~147)         : 0.003764
Bootstrap CI lower     : 0.7676
CPCV % positive        : 15/15
```

---

## Phase 1: WFCV Implementation

### Pipeline causality audit

Audited `pipeline_v4.py` and `features.py`. Findings:

| Component | Causal? | Notes |
|-----------|---------|-------|
| FeatureStore (z-scores, vol, returns) | YES | Rolling windows |
| Book scores (TF/CT/FC) | YES | Rolling signals |
| HMM regime classifier | YES | Rolling-window monthly refit internally |
| IC weights (`compute_book_ic_weights`) | **NO** | Full-period correlation leak |
| BOCPD | YES | Online algorithm |
| CUSUM events | YES | Sequential filter |
| Rolling LW correlation | YES | Rolling 63d window |

**Critical finding:** `compute_book_ic_weights` computes the Spearman correlation
between each book's signals and forward 7-day returns over the ENTIRE FeatureStore
date range. This means the pipeline knows at time t=0 which books will have strong
IC at time t=T. This is the single largest source of lookahead in the pipeline.

The HMM was initially suspected of leaking, but `RegimeHMM.fit_predict()` uses
internal rolling windows (504d training, 21d refit frequency). It is already causal.

### WFCV module

New module `src/validation/walk_forward.py` with:
- 3-fold expanding-window folds (2022/2023/2024 annual test periods)
- Full active management metric suite per fold (Sortino, Calmar, Omega,
  VaR/CVaR, tail ratio, skewness, kurtosis, gain-to-pain, ulcer index)
- Active metrics vs BTC B&H and SPY B&H (IR, Jensen alpha, beta,
  tracking error, up/down capture)
- `ic_weights_override` and `blended_posterior_override` params added to
  `run_v4_pipeline` for per-fold injection

27 tests in `tests/test_validation/test_walk_forward.py`.

---

## Phase 2: IC Leakage Discovery

### Three versions of WFCV results

| Fold | Leaked IC | IC-only fix | Causal pipeline |
|------|----------|-------------|-----------------|
| 1 (2022 bear) | +1.57 | -0.31 | **+0.90** |
| 2 (2023 recovery) | +3.00 | +0.71 | **+1.60** |
| 3 (2024 bull) | +1.32 | +0.65 | **+1.01** |
| **Mean** | +1.96 | +0.35 | **+1.17** |

**Leaked IC:** Original run — pipeline uses full-period IC weights (leaks test data).
All folds looked great because the pipeline knew which books would work.

**IC-only fix (too aggressive):** Per-fold static train-only IC weights injected
via `ic_weights_override`. This was too pessimistic because the static IC weights
became stale during the test year. Fold 1 went negative.

**Causal pipeline (correct):** Switched to `compute_rolling_book_ic_weights` as
the default for daily mode. Expanding window, monthly refit, causal at every point.
IC estimates evolve naturally but never use future data. This is the honest answer.

### Why the IC-only fix was too pessimistic

Static train-only IC weights (the "IC-only fix") computed IC at the END of the
train period and froze those weights for the entire test year. If a book's IC
changed during the test year, the frozen weights couldn't adapt. The expanding-window
approach refits monthly using only past data, so it adapts while staying causal.

---

## Phase 3: Causal Pipeline — Honest Numbers

### Switched daily mode to expanding-window IC

Replaced `compute_book_ic_weights` (static, full-period) with
`compute_rolling_book_ic_weights` (expanding window, monthly refit, causal)
as the default for `_run_daily_mode`. Weekly mode unchanged (golden test pinned).

IC curation adapted to handle DataFrame IC weights (rolling returns
`dict[str, DataFrame]` vs static `dict[str, Series]`).

### Impact on IS metrics

| Metric | Before (leaked) | After (causal) | Change |
|--------|----------------|----------------|--------|
| IS Sharpe | 1.6816 | **1.0441** | -38% |
| IS CAGR | ~28% | **15.1%** | -13pp |
| IS Max DD | -8.0% | **-8.0%** | unchanged |
| CPCV mean Sharpe | 1.7551 | **1.0959** | -37% |
| CPCV % positive | 100% | **100%** | unchanged |
| PBO | 0.3750 | **0.5000** | worse |
| Tier 1 composite | 0.036047 | **0.036047** | unchanged |

### Impact analysis

1. **38% Sharpe inflation from IC leak.** The static IC weights were an oracle
   that told the pipeline which books would perform best, inflating the apparent
   Sharpe from 1.04 to 1.68.

2. **PBO worsened from 0.375 to 0.500.** The leaked IC was masking additional
   rank instability. With causal IC, the CPCV path rankings are even less stable.
   At PBO=0.500, there is a 50/50 chance the IS-optimal config underperforms OOS.

3. **CPCV still 100% positive.** Every path makes money — the strategy works.
   But the ranking of which configuration is best is a coin flip.

4. **Max drawdown unchanged.** The risk characteristics are real — they were
   not an artifact of the IC leak.

5. **Tier 1 unchanged.** Signal IC (Tier 1) is independent of portfolio IC
   routing — it measures raw signal quality, not how the pipeline routes authority.

### WFCV with causal pipeline — final results

| Fold | Period | OOS Sharpe | Sortino | Calmar | CAGR | MaxDD | BTC B&H | SPY B&H |
|------|--------|-----------|---------|--------|------|-------|---------|---------|
| 1 | 2022 (bear) | **+0.90** | +1.21 | +1.90 | +18.6% | -18.9% | -1.24 | -1.02 |
| 2 | 2023 (recovery) | **+1.60** | +2.47 | +3.51 | +25.7% | -9.2% | +2.48 | +1.53 |
| 3 | 2024 (bull) | **+1.01** | +1.12 | +2.24 | +13.8% | -7.0% | +2.04 | +1.61 |

**Aggregate (159 OOS weekly obs):** Sharpe +1.14, Sortino +1.54, Calmar +1.96,
CAGR +19.3%, Max DD -10.3%.

**Pass/fail gates:**
- All folds positive Sharpe: **PASS** (100%)
- Mean OOS Sharpe > 0.50: **PASS** (1.17)
- Beats SPY B&H >= 2/3 folds: **PASS** (2/3)
- Beats BTC B&H >= 2/3 folds: FAIL (1/3)

**Active management (per fold):**
- Positive Jensen alpha vs BOTH benchmarks in all 3 folds (+4.6% to +21.8%)
- Near-zero beta to BTC (-0.03 to +0.05) and SPY (-0.18 to +0.07)
- Positive skewness in all folds
- Up capture vs BTC < 16% (strategy doesn't ride crypto bull runs)
- Down capture vs BTC < 2% (strategy barely participates in crypto crashes)

---

## Updated validation framework status

| Gate | Pre-S32 (leaked) | Post-S32 (causal) |
|------|------------------|-------------------|
| IS Sharpe | 1.6816 | **1.0441** |
| CPCV mean Sharpe | 1.7551 | **1.0959** |
| CPCV % positive | 15/15 PASS | **15/15 PASS** |
| PBO < 0.30 | FAIL (0.375) | **FAIL (0.500)** |
| DSR | PASS | PASS (needs recheck at honest Sharpe) |
| Bootstrap CI | PASS | needs recheck |
| Regime stability | PASS | needs recheck |
| WFCV | N/A | **PASS (3/3, mean 1.17)** |
| Holdout | NOT YET | NOT YET |

---

## Strategy characterization (honest assessment)

The strategy is a **risk-managed crypto allocation with genuine diversification**:
- Near-zero beta to both BTC and SPY
- Positive alpha vs both benchmarks in all OOS folds
- Strong bear market protection (2022: +18.6% vs BTC -64.7%)
- Positive skewness (right-tailed returns)
- Modest return generation in trending markets (trails BTC B&H 2/3 folds)

It is NOT an "alpha machine" that consistently beats buy-and-hold. Its value is
drawdown protection and uncorrelated returns — a diversifier, not a standalone
return engine.

**Fundamental Law analysis:** IC ~0.065, breadth ~520 (10 assets x 52 weeks),
theoretical Sharpe ceiling ~1.48. Current 1.04 IS Sharpe is ~70% of ceiling.
To meaningfully exceed this requires more assets (Phase 2: 25 assets) and/or
better signals (alternative data).

---

## Deliverables

### Infrastructure (permanent)
1. `src/validation/walk_forward.py` — WFCV module with full metric suite
2. `tests/test_validation/test_walk_forward.py` — 27 tests
3. `scripts/s32_walk_forward.py` — experiment runner
4. `ic_weights_override` + `blended_posterior_override` params on `run_v4_pipeline`
5. `compute_rolling_book_ic_weights` wired as default for daily mode

### Results
6. `autoresearch/notes/session32_results/walk_forward_results.json`
7. `autoresearch/notes/session32_results/walk_forward_report.txt`

### Documentation
8. `autoresearch/notes/morning_report_s32.md` — this report
9. `wiki/experiments/sessions/session_32_walk_forward_cv.md`

---

## Recommendations for S33

1. **Phase 2 universe expansion (25 assets).** Biggest single lever for Sharpe
   improvement via the Fundamental Law. Infrastructure is already built.
2. **Activate copper/gold + credit spread signals.** Already built, not wired.
   Adds orthogonal macro information.
3. **James-Stein IC shrinkage.** Directly targets PBO=0.500 by stabilizing
   IC estimates. Code exists in codebase.
4. **DSR/bootstrap CI recheck.** These gates need re-running at the honest
   IS Sharpe of 1.04 to verify they still pass.
