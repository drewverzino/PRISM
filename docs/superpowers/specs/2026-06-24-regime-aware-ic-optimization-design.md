# Design — Regime-aware IC optimization on a robust HMM

**Date:** 2026-06-24 · **Status:** Draft for review · **Owner:** Drew Verzino

## 1. Context & motivation

The 2026-06-24 audit established that PRISM's honest, de-biased edge is **marginal**:
IS Sharpe ≈ 0.85 (down from a lookahead-inflated 1.37), CPCV 15/15 and PBO 0.25 pass,
but the bootstrap lower bound (0.28) and DSR fail, and walk-forward decays
(mean-fold 0.55, the 2026 fold negative). The binding constraints are **sample size**
(~330 weekly obs; per-regime ~110) and **signal-to-noise** (book ICs ~0.05).

This project tries to raise realized performance through better use of signal IC —
at the signal level (within-book weights) and the regime level (regime-conditional
weights) — on top of a regime classifier robust enough to condition on. It explicitly
does **not** chase in-sample IC: on data this thin, that is the overfitting we just
removed twice. Every learned component is judged out-of-sample or it does not ship.

## 2. Non-negotiable design constraints (apply to every workstream)

1. **OOS-only objective.** Optimizers target *cross-validated* (purged/embargoed) rank-IC,
   never in-sample IC. An IS-only improvement is treated as a failure.
2. **Shrink to a prior.** Every learned weight set is regularized toward a theory anchor
   (A → the current hand-set sub-signal priors; C3 → the locked authority matrix). At full
   shrinkage we recover today's pipeline; the shrinkage strength is itself chosen OOS.
3. **Benchmark = the thing being replaced.** C3 must beat the locked matrix OOS across
   folds; A must beat the hand-set priors OOS. If it doesn't, we keep the incumbent and
   report that as the finding.
4. **WFCV is the primary overfitting gate.** DSR is de-emphasized (its trial-dispersion
   assumption is too fragile to defend), so walk-forward carries the load. Trial count is
   still documented; CPCV / bootstrap / PBO remain secondary diagnostics.
5. **Leakage audit on every new component.** Each learned piece gets the same causality
   check that caught the curation lookahead: fit only on data ≤ t, applied strictly after t,
   re-run from scratch and reconciled.
6. **Low degrees of freedom.** Convex/regularized estimation only — constrained ridge / QP.
   No genetic/evolutionary/black-box search.

## 3. Workstream 0 — Extend the backtest window (as early as possible)

**Goal:** add observations — the highest-leverage lever for the marginal-edge problem.

**Reality (set expectations):** ~2010 is unreachable — pre-2017 there is effectively no
multi-asset crypto market, no perpetual funding (CT/FC depend on it), and no on-chain/
derivatives infrastructure. The realistic prize is moving `START` from 2019-11-01 back
toward **~2017–2018**, bounded per source. The canonical dataset was lost; this is a Mac
re-backfill, so document gaps.

**Approach:**
- **Audit per-source earliest dates** (`src/data/fetchers/*`): yfinance/CCXT spot
  (BTC ~2014, ETH ~2016), Coin Metrics on-chain (BTC ~2011, ETH ~2015), Gate.io funding/OI
  (the likely binding constraint — free perp history is short), FRED/Deribit macro/vol.
- **Re-backfill to the common floor** via `src/data/backfill.py`; extend `START`.
- **Point-in-time universe does the rest** (`src/data/universe.py`): assets enter as their
  data begins, so early years are BTC/ETH-heavy and the book thins naturally. Signals
  lacking history are dropped for early periods — consistent with the existing
  "drop, don't degrade" rule; never backfill a signal with a degraded proxy except the
  already-disclosed pre-launch perp-funding proxy.
- **Provenance:** record each series' true start and any gaps in `wiki/` + a data-coverage
  table; the deck/audit numbers must cite the realized window.

**Acceptance:** `START` moved as early as the data legitimately supports with no
interpolated/fabricated values; weekly-obs count materially higher; coverage documented.

## 4. Workstream 1 — HMM robustness (foundation for C3)

**Failure today:** the 3-state diagonal Gaussian HMM (`src/regime/hmm.py`, 504-day rolling
window, monthly refit, 5 restarts, EM/MLE) collapses ~33×/run — a state takes <5% occupancy,
its covariance degenerates, and the pipeline falls back to the stale model. Root cause: MLE
on short windows where the rare (stress) regime has too few observations → singular emissions.

**Approach — MAP estimation with priors (keep 3 states):**
- **Normal-Inverse-Wishart prior on emissions** → covariances well-conditioned *by
  construction*, eliminating the degeneracy at its source (replaces the post-hoc
  "retain previous model" fallback as the primary fix).
- **Sticky Dirichlet transition prior** → favors self-transitions; regimes persist, fewer
  spurious flips, the rare state is not starved by rapid switching.
- **Init & search:** k-means++ initialization, restarts 5 → 20.
- **Occupancy floor** retained as a backstop, but it should rarely fire now.
- Keep the feature vector, 504-day rolling window, monthly refit, variance-ascending state
  sort, and the `blender.py` / `templates.py` interface unchanged (so downstream is stable).

**Robustness scorecard (acceptance bar — "converged" is not enough):**
1. **Zero degenerate refits** across the full backtest (min occupancy > floor every refit).
2. **Low spurious-flip rate** between consecutive refits (label stability metric).
3. **Crisis alignment:** the stress state lights up in Mar-2020, LUNA (May-2022), FTX (Nov-2022).
4. **Stable OOS regime persistence** and reasonable agreement with the rule-based gate.

## 5. Workstream 2 — A: within-book signal-weight optimization

**Today:** each book blends orthogonal sub-signals with hand-set prior weights
(e.g. `TF_PRIOR_WEIGHTS`: `btc_leadlag=1.0`, `xsmom_21d=0.0`).

**Approach:**
- For each book, learn weights `w_b` on its sub-signal panel to maximize **causal rank-IC**
  (Spearman of the weighted composite vs forward returns at the book's IC horizon), via a
  **constrained ridge / QP** (weights bounded, optional sum/│·│ constraints), **shrunk
  toward the hand-set priors**: `w* = (1−λ)·w_learned + λ·w_prior`, λ chosen OOS.
- **Causal:** expanding-window, monthly refit — mirrors `compute_rolling_book_ic_weights`.
  Reuse `src/validation/book_diagnostics.py::per_book_ic_coverage` for the IC target.
- **New module** `src/signals/signal_weight_opt.py`; books expose their sub-signal panels
  (they already compute them before applying `*_PRIOR_WEIGHTS`).
- Integrates ahead of the existing per-book IC routing in `combiner.py` (this optimizes the
  *within-book* composite; the cross-book routing is unchanged).

**Acceptance:** learned within-book weights beat the hand-set priors on **mean WFCV fold IC**
across folds (not IS); at λ→1 it reproduces today's pipeline (sanity).

## 6. Workstream 3 — C3: regime-conditional re-optimization (validated experiment)

**Scope:** make A regime-conditional **and** re-optimize the book-level authority matrix
(`templates.py` SCALAR_MATRIX, 3 books × 3 regimes) — full re-optimization. This consciously
trades the Rule-6 lock for a measured OOS experiment.

**Discipline (this is what makes it defensible):**
- **Fit on WFCV train folds only**, apply the learned matrix + regime-conditional within-book
  weights **blind on the test fold**.
- **Benchmark = the locked matrix** (the null hypothesis to beat).
- **Regularize toward locked** (shrinkage / Dirichlet prior), strength chosen OOS; per-regime
  data starvation (~110 obs) makes heavy shrinkage the expected outcome.
- **Verdict is binding:** ship the learned regime weights only if they beat the locked matrix
  on mean WFCV fold Sharpe/IC across folds; otherwise keep locked and report "the theory
  matrix is not improvable on this sample" as the result.

**Acceptance:** a clean WFCV comparison of {locked} vs {learned, shrunk} with the ship/keep
decision driven solely by OOS, and the full parameter/trial count documented.

## 7. Workstream 4 — Validation harness (the scoreboard)

- **Primary gate: WFCV** (`src/validation/walk_forward.py`). Every learned component
  (HMM priors, A weights, C3 matrix, shrinkage λ's) is fit per-fold on train and scored on
  the unseen test year. **Close the documented per-fold leak** (HMM/IC fit window) so the
  folds are genuinely OOS — required now that WFCV is primary.
- **Acceptance for the whole project:** improves **mean WFCV fold Sharpe/IC over the current
  pipeline AND beats the locked-matrix benchmark**, across folds, with **no IS-only wins**.
- **Secondary diagnostics:** CPCV, stationary bootstrap, PBO — reported, not gating.
- **Trial accounting:** maintain a count of every configuration tried (for honesty even
  without DSR as a gate).
- **Leakage audit:** a reusable causality check run on each new component.

## 8. Module map

| Change | File | Type |
|---|---|---|
| MAP/priors HMM | `src/regime/hmm.py` | modify |
| Within-book weight optimizer | `src/signals/signal_weight_opt.py` | new |
| Regime-conditional weights + matrix re-opt | `src/portfolio/combiner.py`, `src/regime/templates.py` | modify |
| Shared OOS optimizer + shrinkage utils | `src/signals/ic_weighting.py` (extend) | modify |
| Per-fold-clean WFCV + acceptance report | `src/validation/walk_forward.py` | modify |
| Leakage-audit helper | `src/validation/` | new |
| Backfill window extension + coverage audit | `src/data/backfill.py`, `src/data/fetchers/*`, `src/data/universe.py` | modify/audit |

## 9. Sequencing

`0 (data, parallel)` → `1 (HMM)` → `2 (A)` → `3 (C3)` → `4 (validate at each gate)`.
Each workstream is independently testable and shippable; C3 depends on 1 and 2.

## 10. Risks & mitigations

- **Overfitting (top risk):** OOS-only scoring, shrink-to-prior, locked benchmark, WFCV-primary.
- **Per-regime data starvation:** heavy shrinkage; expect C3 to mostly recover the locked matrix.
- **Data extension yields little / is BTC-ETH-only early:** acceptable — even BTC/ETH obs add
  breadth; report the realized window honestly.
- **A "win" that's really leakage:** the per-component leakage audit + the requirement that
  gains appear in WFCV, not just IS.

## 11. Out of scope (YAGNI)

Execution ML, deep/return-forecasting models, replacing hand-built signals with learned ones,
de Prado meta-labeling (separate idea), and any DSR re-engineering. This project is strictly:
robust HMM + OOS-validated within-book and regime-conditional IC weighting + a longer window.
