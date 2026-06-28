# Factor-Neutral Pooled ML + Label-Overlap Handling — Design / Pre-Registration

**Date:** 2026-06-28
**Status:** Pre-registered (metrics, ablation, and falsifiers fixed before any result is seen)
**Author:** research session (worktree `affectionate-ptolemy-9b4991`)

---

## Motivation

The user's framing was "go to daily/intraday predictions to get more independent
observations and raise statistical power." Half of that is a misconception and is
**explicitly rejected** here:

- **Statistical power of the strategy Sharpe is governed by calendar span, not sampling
  frequency** (Lo 2002). For a true annual Sharpe of 1.0 over our ~6-year window, the
  Sharpe t-stat goes from ≈2.44 (weekly) to ≈2.45 (daily) — finer sampling buys nothing.
  And crypto returns are autocorrelated at higher frequency, so daily bars are *less*
  independent than the 5× count implies.
- **What *is* real:** a shorter / non-overlapping prediction horizon gives more independent
  *training labels* (better model estimation), and intraday data is genuinely new *features*.
  Neither changes the cost reality; trading more often only makes cost worse.

So we hold **trading fixed at weekly** (cost unchanged) and pursue two levers that can
improve the *model we actually trade*, measured net-of-cost:

1. **Factor-neutral target (PRIMARY).** Every prior ML net-of-cost null was diagnosed as a
   *direction* failure: `corr(signal, Parkinson-vol) ≈ −0.63..−0.70` every year (a fitted
   low-vol tilt), which inverse-vol sizing amplifies into shorting the high-vol winners
   (e.g. 2023: shorted INJ +2704%, SOL +920%). The current target
   (`demeaned_forward_return`) removes only the equal-weight market mean and does nothing
   about β or vol. We make the target orthogonal to `[β_BTC, log-vol]` by construction.
2. **Label-overlap handling (SECONDARY).** The fwd-7d target sampled daily has 7× overlap
   (effective n ≈ n/7). We use a disjoint phase-offset subsample ensemble (+ sequential
   bootstrap cross-check). NOTE: scalar López de Prado uniqueness weights are ≈ uniform
   (= 1/7) on a complete daily grid and therefore a near-no-op for the point estimate —
   the redundancy must be attacked via the *fitting procedure*, not a scalar weight.

## Honest expectation (pre-registered, not retrofitted)

- **Pillar 1 (factor-neutral)** attacks the *diagnosed* failure and has a real chance of
  moving net-of-cost. BUT it will almost certainly **lower gross IC** (we discard the
  β/vol-explained return on purpose). If the gross IC was *only* β/vol, the neutral signal
  is ≈ 0 — which is itself the finding (the "signal" was never idiosyncratic alpha).
- **Pillar 2 (overlap)** attacks *variance*, not direction. The L2-logistic on ~40 features
  over thousands of (date,asset) rows is already low-variance, so the most likely effect is
  small. Most probable overall outcome: **confirmed near-null**, with this experiment
  *closing* two open questions rather than rescuing the strategy.
- **Caveat that survives even a win:** vol/β-neutralizing stops us *shorting* the winners;
  it does not make us *ride* them, because inverse-vol Carver sizing still under-weights
  high-vol names. Riding winners is a **sizing** lever (vol-neutral / signal-proportional
  sizing), flagged as a separate follow-on, NOT in this experiment.

## Scope / non-goals

- ONE pooled cross-sectional model (not 3 per-book). Clone of the canonical gate
  `scripts/wf_fullpool_netcost.py`; that file is **not mutated**.
- Sizing untouched (clean attribution to the target, not the sizer).
- Template weights untouched (Rule 6). Holdout untouched (Rule 7) — 2025/2026 already
  spent per prior sessions, so the gate window is **2022–2024 only**.
- NAV = **$1,000,000**, **weekly** rebalance, empirical cost model.

## Design

### Reusable helpers (`src/signals/ml/neutralize.py`, `src/signals/ml/sampling.py`)

- `rolling_beta_to_market(returns_panel, market="BTC", window=90, min_periods=60)`
  → causal trailing β_{i,t} = Cov_W(r_i, r_BTC)/Var_W(r_BTC), past data only.
- `factor_neutral_forward_return(returns_panel, factors, h)` → at each date, cross-sectional
  OLS of fwd-h return on `[1] + factors` (factors = {β, log-vol}); return the **residual**.
  Reduces to `demeaned_forward_return` when `factors == {}` (intercept-only). Causal: β/vol
  at *t* are trailing; fwd return is only ever a training label.
- `cross_sectional_residualize(panel, factors)` → per-date residual of any panel against
  `[1] + factors`; used to neutralize the model score post-prediction (fully contemporaneous).
- `phase_subsample_masks(n_rows_by_date, h)` → h disjoint date-phase classes (date position
  mod h); each class's 7-day labels are non-overlapping.
- `sequential_bootstrap_indices(...)` → López de Prado AFML 4.5 sequential bootstrap over the
  label-overlap (indicator) matrix; for the bagged cross-check arm.

### Gate script (`scripts/wf_fullpool_uniqueness.py`)

Identical machinery to the canonical gate for all arms: 292-feature `build_feature_library`
→ monthly expanding refit, purge `H + EMBARGO = 7 + 14` → top-40 features by train |corr| →
StandardScaler + L2 LogisticRegression → P over next month → `_xs_tanh` → inject as all-books
via `book_scores_override` → `run_v4_pipeline(enable_daily_mode=True, cost_model="empirical",
cost_nav=1e6, participation_cap=0.10)`. Books run through the same pipeline as the benchmark.

Two orthogonal knobs:
- `target_mode ∈ {demeaned, factor_neutral}` (factor_neutral ⇒ also residualize the signal).
- `fit_mode ∈ {overlap, subsample, seqboot}`.

### Ablation (pre-registered arms)

| Arm | target_mode | fit_mode | Isolates |
|----|----|----|----|
| 0 baseline | demeaned | overlap | reproduces +0.054 gross IC / ~0.077 gate Sharpe |
| 1 factor-neutral | factor_neutral | overlap | does β/vol-neutralization move net-of-cost? |
| 1b vol-only (optional) | vol_neutral | overlap | marginal contribution of β beyond vol |
| 2 overlap | demeaned | subsample | does overlap-handling alone? |
| 3 both | factor_neutral | subsample | do they compound? |
| seqboot (cross-check) | factor_neutral | seqboot | is the subsample result robust? |

### Metrics (fixed before running)

- **PRIMARY:** net-of-cost weekly Sharpe over **2022–2024**, with **bootstrap 95% CI**
  (stationary/block bootstrap on weekly returns) and **per-year** breakdown, each arm vs
  **(a) baseline arm 0** and **(b) the books** (~0.42 at $10M; recompute at $1M).
- **SECONDARY:** OOS gross rank-IC of the (neutralized) score vs fwd-7d demeaned return.
- **FALSIFIER (pass/fail on construction):** `corr(signal, β)` and `corr(signal, log-vol)`
  by year — baseline ≈ −0.63..−0.70; factor-neutral arms must be ≈ 0 (|·| < ~0.1). If the
  neutral arms do NOT show ≈0 correlation, the neutralization is broken — fix before reading
  any Sharpe.

### Interpretation rules (Rule 3 / Rule 4 discipline)

- Report every Sharpe with: window, n weekly obs, in/out-of-sample, costs (yes, $1M
  empirical), and vs-books comparison. No headline numbers.
- A net-of-cost gate improvement is only credible if (i) the falsifier passes (signal truly
  neutral) AND (ii) the per-year breakdown isn't a single-year artifact AND (iii) the
  bootstrap CI lower bound is meaningfully above the baseline arm's.
- If arm 1 gross IC collapses to ≈0, state plainly that the prior "signal" was β/vol beta,
  not alpha — ship the books.

## Lookahead / leakage checklist (Rule 5)

- β_{i,t}: trailing rolling window ending at *t*. ✓ causal.
- factor-neutral target: per-date cross-sectional regression; regressors known at *t*; fwd
  return used only as a training label. ✓
- signal residualization: contemporaneous (score, β, vol all at *t*). ✓
- subsample masks: partition by date position; no future leak. ✓
- per-fold StandardScaler/feature-selection fit on train rows only (inherited from the
  canonical gate). ✓
- Unit tests assert causality via truncate-compare (value at *t* unchanged when future rows
  are appended) and orthogonality (residual XS-corr with factors ≈ 0).

## Deliverables

- `src/signals/ml/neutralize.py` + `tests/test_signals/test_neutralize.py`
- `src/signals/ml/sampling.py` + `tests/test_signals/test_sampling.py`
- `scripts/wf_fullpool_uniqueness.py`
- A short results note `docs/presentation/2026-06-28-factor-neutral-pooled-ml.md` with the
  ablation table, the falsifier diagnostics, and the honest verdict.
