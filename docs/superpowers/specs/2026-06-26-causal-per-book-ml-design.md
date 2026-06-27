# Causal Per-Book ML Forecasting — Design Spec (Spec #1: the harness)

**Date:** 2026-06-26
**Branch context:** `feature/ic-dispersion-diagnostics`
**Status:** Approved design **+ 2026-06-27 cost-realism amendment** (see Amendment
section immediately below — it supersedes parts of §3, §4, §6, §8, §10), pending
implementation plan
**Author:** Drew Verzino + Claude (brainstorming session)

---

## Amendment 2026-06-27 — cost realism + feature-pool scope

> **Why this exists.** The body of this spec was written 2026-06-26, **one day before**
> the cost-realism re-validation. That gate (`docs/STRATEGY_STATE.md` §3,
> `docs/presentation/2026-06-27-cost-revalidation.md`) established that on the rebuilt,
> clean data and at realistic $10MM cost, the *current* strategy is a **near-null result**:
> IS Sharpe **0.85 → 0.53** (data swap alone) **→ 0.38** (empirical cost); BTC buy-and-hold
> **0.77** over the same window; in-sample bootstrap 95% CI lower bound **−0.46**; nested
> walk-forward OOS positive but weak (mean fold Sharpe **0.27**); n=332 weekly. The
> diagnosis is explicit: the breakage was a **data artifact + real costs**, *not* signal
> simplicity — so ML cannot "rescue" the lost edge (it was never real) and cannot lower
> costs (a more reactive signal raises turnover). This amendment re-scopes the harness as a
> **disciplined measurement program**, not a rescue. Four decisions, from the 2026-06-27
> brainstorming session, supersede the noted body sections.

### Decision 1 — Phased scope (supersedes §4 "existing columns only" framing and the §10 "all-at-once" delivery)

Three gated phases on the same nested-WF harness. A phase runs on a book **only if the
prior phase cleared that book's floor** (§8, as amended) — a dead book stops consuming effort.

- **Phase 1 — Honest de-contaminated baseline (the decision deliverable).** Design matrix =
  the book's **existing per-signal `[−1,+1]` columns** (active *and* previously-ablated), per
  §4. Models = **elastic-net + PLS only** (Decision 3). This replaces the contaminated
  static-IC selection (S15–S21) with a causal per-fold-refit learned aggregation and produces
  the honest **net-of-cost** baseline that decides whether the strategy has any life.
- **Phase 2 — Feature expansion (conditional).** Admit the
  `docs/research/2026-06-27-feature-pool-per-book.md` pool (378 features: TF 90 / CT 105 /
  FC 89 / cross-book 94) **one named family at a time** — the document's family taxonomy
  *is* the batch unit. Each family is measured as a **causal net-of-cost OOS increment vs
  Phase 1**; a family that does not add net-of-cost OOS value is dropped, logged, not retried.
  Cross-book/macro families are **broadcast TS inputs to all three books** (no cross-sectional
  info), not a fourth model.
- **Phase 3 — Nonlinearity (conditional).** GBT (§3 menu) enters **only for books that cleared
  the floor linearly**, as an explicit separately-measured increment with its own kill
  criterion (Decision 3). Linear Phase 1/2 tests marginal *linear* value (deliberately
  near-collinear families shrink to zero under L1/L2); Phase 3 tests *interaction* value.

**Coverage-driven fold asymmetry (Phase 2 sub-decision, flagged not forced).** Many candidate
families have short/partial history — `book_depth` 2023-06+ (NaN across the whole 2022 fold),
`long_short_ratio` dense ~2023-10+, `liquidations` 2021-09+, `credit_spread` effectively
2023-06+, `perp_basis` *ends* 2026-05, on-chain `valuation` 12/18 assets. The §6 per-fold
coverage logic (drop <60%-coverage columns per fold, causal impute) handles this, but it means
some Phase-2 families are honestly evaluable on only 2–3 of the 4 outer folds. **Phase 1 is
mostly immune** (price/funding/OI, deep history). Resolve the late-history-feature gate
interpretation when Phase 2 begins; default = §6 per-fold coverage handling.

### Decision 2 — Cost is in the gate (supersedes §6 headline gate and §8 full-strategy gate, which were gross)

Outer-fold evaluation runs the full v4 pipeline with `cost_model="empirical"` (the $10MM
size/regime-aware model wired 2026-06-27, flag-gated, flat path bit-exact). The headline is
**net-of-cost OOS Sharpe** across outer folds.

### Decision 3 — Model family: linear-first (supersedes §3 "every book gets both families" and §10)

**Phase 1/2 are linear-only: elastic-net + PLS**, OOS-selected per book. GBT is **Phase 3
only**, admitted per book only after that book clears the floor linearly. Rationale: ~156
effective weekly IS samples; cross-sectional pooling raises raw asset-weeks but is heavily
discounted by cross-sectional correlation (~156 effective DOF, not thousands); on a near-null
signal, nonlinear capacity must *earn* its way in rather than be assumed. Elastic-net (L1+L2)
is the correct linear tool given the pool's deliberate near-collinearity (pure Lasso would drop
one of each correlated cluster arbitrarily).

### Decision 4 — Selection metric (refines §6 "Two metrics, two jobs")

Inner-loop model/hyperparameter selection = **OOS rank IC**, with a **turnover tiebreaker**:
among near-tied models, prefer the lower-turnover one so selection never lands a high-churn
variant that dies net-of-cost. Cost thus enters selection as a tiebreaker and enters the
final decision as the net-of-cost gate (Decision 2). Selection is **not** coupled directly to
net-of-cost portfolio Sharpe — too noisy on 52-week inner folds.

### Kill criteria, net-of-cost (supersedes §8 floors — "made net-of-cost")

- **Per book (floor):** OOS **rank IC** positive in **≥3/4 outer folds**, distinguishable from
  zero, **AND** the learned aggregation beats the **equal-weight de-contaminated baseline** of
  the same feature family. (The IC floor is rank-based — cost enters at the strategy level, not
  the IC.)
- **Full strategy (gate):** **net-of-cost** OOS Sharpe positive in **≥3/4 outer folds**.
- **Reported, NOT gated:** net-of-cost OOS vs **BTC B&H (0.77)** and vs the current cell-C
  near-null (mean fold **0.27**). We do not move the goalpost to "beat BTC."
- **Fallback (unchanged from §8):** a book failing the floor ships the **equal-weight
  de-contaminated** version of its feature family (never the contaminated original), flagged
  for redesign.

### Explicitly out of scope (kept tight)

Universe trimming / dropping the alt cost-drivers (RUNE/ICP/INJ) — even though the cost model
shows dropping RUNE alone moves capacity $12MM→$78MM — is a **separate lever**, not part of
this ML spec. `SCALAR_MATRIX` stays locked (CLAUDE.md Rule 6). **No new data sources in
Phase 1**; Deribit options backfill / CoinGlass / `long_short_ratio` activation remain Spec #2,
now measured as causal OOS increments via *this* harness inside Phase 2.

### Honest expected outcome

This is a measurement program. The prior is that net-of-cost edge is **marginal**. Success is
honestly establishing **whether** the expanded feature set contains net-of-cost alpha
distinguishable from noise (Rule 9) — with the validation framework empowered, and expected,
to be able to return **"no edge."** A causally-clean book with no edge is still no edge, and
that is a publishable, capital-preserving result.

---

## 1. Motivation

Two problems motivate this work:

1. **Signal selection is contaminated.** The individual signals inside each book
   (the S15–S21 ablations — e.g. "drop `tsmom_63d` @ IC −0.011", "drop
   `oi_exhaustion`, IC +0.057→+0.070 on removal") were selected using **static
   full-sample IC**. This is the same class of lookahead the 2026-06-24 audit
   caught and fixed for the *universe* selection. The book-level selection has
   **never been re-validated under the causal point-in-time IC routing** (S32).
   The audit's own summary flags it: *"signal-level optimization on static IC →
   contaminated by S32 routing change, magnitude: Unknown."*

2. **We want more model capacity, causally.** The current book score is a fixed
   weighted sum of ~5–6 hand-specified signals with prior weights mostly in
   {0, 1, 2}. We want each book to learn its aggregation (and nonlinear
   interactions) from data — but only in a way that is provably causal and
   out-of-sample validated.

**Decision on DSR:** We explicitly stop treating the Deflated Sharpe Ratio as a
gate. The current DSR is likely mis-specified anyway (it uses `cpcv_std ≈ 0.57`,
the CPCV *path dispersion*, as the Sharpe standard error, whereas proper DSR uses
the *sampling* std of the Sharpe estimator). In its place, a **nested
walk-forward** with genuine per-fold retraining becomes the single thing we
trust. This is acceptable **only because** the replacement closes audit Finding 5
(current CPCV does not retrain per fold).

---

## 2. Goals / Non-Goals

### Goals
- Replace each book's hand-specified score with a **pooled cross-sectional ML
  model** that predicts forward return per asset, selected and validated
  causally.
- Eliminate the contaminated static-IC signal selection by letting a regularized
  model do point-in-time feature selection, refit every fold.
- Establish a reusable **nested walk-forward harness** that becomes the
  measurement instrument for future data-expansion work (Spec #2).

### Non-Goals (explicitly out of scope for this spec)
- **No new data sources.** Deribit options backfill, CoinGlass implementation,
  and `long_short_ratio` activation are Spec #2.
- **No change to regime template weights.** `SCALAR_MATRIX` stays locked
  (CLAUDE.md Rule 6).
- **No change to the combiner, conviction, vol-targeting, or risk layers.** We
  swap only the book internals.
- **No intraday data.** Daily bars sampled weekly remain the clock.

---

## 3. Architecture

### What changes
- `src/signals/books/tf.py`, `ct.py`, `fc.py` internals → each book becomes an ML
  model behind a common interface that still emits a `(dates × assets)` DataFrame
  in `[−1, +1]`.

### What stays untouched (the ML output plugs into the existing socket)
- `src/portfolio/combiner.py::compute_net_forecast_v4` — blended regime weights ×
  causal book-IC × conviction.
- `compute_rolling_book_ic_weights` — causal expanding-window book IC routing.
- `src/regime/templates.py::SCALAR_MATRIX` — locked.
- `src/portfolio/constructor.py`, `risk.py`, `conviction.py`.
- `src/portfolio/pipeline_v4.py` — the daily-mode loop and curation logic.

The book interface contract is preserved: input = feature panel; output =
`(dates × assets)` DataFrame, values in `[−1, +1]`, NaN rate < 50%, non-constant.

---

## 4. The Unit: Per-Book Model Pipeline

One model **per book** (not per asset), trained on stacked `(asset, date)` rows.
This **cross-sectional pooling** is what raises the effective sample from ~340
weekly decisions to ~thousands of asset-weeks (18 assets × ~340 weeks, discounted
for cross-sectional correlation), making added capacity defensible.

### Design matrix
The model consumes the book's **existing per-signal `[−1, +1]` columns** (active
*and* previously-ablated signals) as features — it learns the *aggregation +
interactions*, not raw feature engineering. This reuses the already-causal signal
construction in `src/signals/books/` and keeps scope tight.

- **TF feature family:** `tsmom_7d`, `tsmom_21d`, `tsmom_63d`, `oi_momentum`,
  `xsmom_21d`, `btc_leadlag`, `breadth`, `vol_dispersion`, `gex`,
  `options_call_put_volume`, `copper_gold`, `credit_spread`.
- **CT feature family:** `mvrv_zscore`, `funding_extreme`, `dvol_fear`,
  `liquidation_cascade`, `oi_exhaustion`, `funding_divergence`, `fear_greed`,
  `recession_momentum`, `iv_skew_25d`, `pc_oi_ratio` (+ S20-removed
  `xs_reversal_7d`, `return_skewness_extreme`, `drawdown_convexity_extreme`).
- **FC feature family:** `funding_carry`, `funding_persistence`,
  `oi_carry_pressure`, `relative_funding`, `funding_momentum`, `cme_basis`,
  `funding_stability`, `vrp`, `options_term_structure`, `msm_carry_regime`.

> NOTE: Several columns are currently NaN in backtests (options-derived: `gex`,
> `iv_skew_25d`, `pc_oi_ratio`, `options_term_structure`, `options_call_put_volume`
> — no Deribit history backfilled yet). These stay in the family but are handled
> by per-fold coverage logic (see §6). They become live in Spec #2.

### Pipeline stages (per book)
```
book's per-signal [−1,+1] feature columns
  → causal transforms (train-fit only):
        cross-sectional standardize per date   (uses only that date's cross-section — naturally causal)
        + rolling/expanding time-series z where applicable
  → reducer:  { none | PLS | PCA-as-denoise (many components retained) }   ← chosen per book by OOS
  → model:    LINEAR { elastic-net | PLS-regression }  ∪  NONLINEAR { gradient-boosted trees }   ← chosen per book by OOS
  → predicted forward DEMEANED return (horizon h = 7d)
  → causal cross-sectional z → tanh  → book score in [−1, +1]   (existing interface)
```

**Reducer note:** Literal unsupervised PCA→regression is *disfavored* — PC1 ≈ 66%
of variance is pure market beta (this branch's Pass-2 report) and the alpha is the
idiosyncratic residual, so PCA can project the signal away. **PLS** (supervised,
components chosen to covary with the target) or **elastic-net** (L1/L2
shrinkage + selection) are preferred. PCA is admissible only as a many-component
denoiser, and only if it wins OOS.

**Model menu (every book gets both families).** For **all three books** the
harness evaluates **linear** models (elastic-net, PLS-regression) *and* a
**nonlinear** model (gradient-boosted trees — LightGBM or sklearn
`HistGradientBoosting`, heavily regularized, deterministic seed). Nested-WF OOS IC
picks the winner per book independently — a book may land linear while another
lands nonlinear. Both families are always in the bake-off; neither is assumed.

### 4.1 Two modes of the same pipeline (critical — avoids a new lookahead)

The per-book pipeline is used in **two distinct modes**. They share code but must
not be conflated:

1. **Validation mode (nested walk-forward, §6).** Measures whether the approach
   generalizes OOS and *selects* the reducer/model/hyperparameters per book.
   Annual outer folds, per-fold retrain. This produces the kill-criteria
   evidence; it does not produce production scores.

2. **Production/backtest scoring mode.** The book must emit a **causal**
   `(dates × assets)` score series for the live pipeline. To stay causal, the ML
   model is **refit on an expanding window** (monthly cadence, mirroring
   `compute_rolling_book_ic_weights`) so that `score[t]` uses only data with
   timestamp ≤ `t` (minus the purge horizon). The reducer/scaler refit on the
   same expanding window. The model class + hyperparameters are **frozen from the
   validation-mode selection** (chosen once, causally, on early folds) — they are
   *not* re-searched at every production refit, which would reintroduce a
   selection lookahead.

Consequence for the architecture claim: the book's `compute()` method gains
**internal expanding-window retraining**, but its *interface* (input panel →
`(dates × assets)` score in `[−1, +1]`) is unchanged, so
`pipeline_v4` and the combiner remain untouched. "Swap only book internals" holds
precisely because the retraining lives inside `compute()`.

---

## 5. Target

- **Target = cross-sectionally *demeaned* forward return** over the book's
  horizon: for each date, subtract the equal-weight cross-sectional mean forward
  return, so the model predicts the idiosyncratic component, not the market beta
  it cannot forecast. Motivated directly by the Pass-2 finding (market factor =
  66% of variance; alpha is idiosyncratic).
- **Horizon is book-specific, matching the existing IC routing** (corrects an
  earlier "uniform h=7d" decision): **TF h=5, CT h=21, FC h=7**
  (`src/signals/ic_estimator.py`). The combiner routes each book by its IC *at
  that horizon*, so the ML target must use the same horizon — otherwise the model
  is optimized for one timescale and routed by another. Rebalance cadence
  (weekly) is independent of prediction horizon. One horizon per book ships;
  alternatives are not swept (trial-count discipline).
- Target is winsorized (causally, train-fold quantiles) before fitting to limit
  the influence of crash/squeeze outliers.

---

## 6. The Spine: Nested Walk-Forward (replaces DSR)

### Outer loop (the gate)
- Expanding-window, ~annual test folds aligned to the existing WFCV (test 2022,
  2023, 2024, 2025) for comparability.
- **Full per-fold retrain of the entire pipeline** — scaler, reducer, model
  coefficients/trees — on the training window only, then **frozen** for the test
  fold. This is what closes audit Finding 5.
- **Purge** = forecast horizon (7d). **Embargo** ≈ 2 weeks (matches CPCV
  embargo).

### Inner loop (model + hyperparameter selection)
- Forward-chaining time-series CV *inside each outer training fold* (e.g. 3 inner
  folds).
- Selects model class + hyperparameters by **mean OOS IC** (rank correlation of
  prediction vs realized demeaned return). The outer test fold is never touched
  during selection.

### Two metrics, two jobs
- **Selection** (which reducer/model/hyperparams per book): OOS **IC** (rank),
  inner loop.
- **Headline gate** (does the whole thing ship): portfolio OOS **Sharpe** across
  outer folds + per-fold positivity. No DSR.

### Coverage handling (NaN-heavy columns)
- Per training fold, drop feature columns whose coverage in that fold is below a
  threshold (e.g. < 60% non-NaN), then causally impute the remainder
  (train-fold median / 0 for already-centered signals). This makes the harness
  robust to the currently-empty options columns and ready for Spec #2 without
  rework.

---

## 7. What This Resolves / What It Costs

- **Resolves** the overselection worry by construction: regularized models do
  point-in-time feature selection refit every fold — the S15–S21 static-IC
  ablations are gone. Previously-ablated signals get a fair, causal re-test.
- **Costs:** DSR is dropped as a gate (accepted). We lean entirely on nested-WF
  OOS. The ML swap must *earn* its place per book.

---

## 8. Kill Criteria (honesty rails)

The original hand-specified books were built via lookahead-contaminated static-IC
selection on data overlapping the validation folds, so they are *hindsight-
advantaged* and therefore an **unfair gate** for a causally-clean model. We do
**not** gate the ML on beating them. But "causal" is not "predictive" — a clean
model with no edge is still no edge (Rule 9) — so a *fair* floor remains:

- **Floor (gating, per book):** the ML model must show **OOS IC positive in
  ≥ 3/4 outer folds** and statistically distinguishable from zero. A
  causally-clean model with no real edge does not ship.
- **Fair benchmark (gating, per book):** the ML model must beat a
  **de-contaminated baseline** — an **equal-weight** aggregation of the *same*
  feature family, run causally (no hindsight selection, no fitted weights). This
  isolates "does learned aggregation add value over naive pooling of the same
  information."
- **Reference (reported, NOT gating):** the current hand-specified book's OOS IC,
  explicitly labeled hindsight-advantaged. Reported for honesty; it never vetoes
  a clean model.
- **Fallback if a book fails the floor:** that book ships the **equal-weight
  de-contaminated** version of its feature family — *not* the contaminated
  original — and is flagged for redesign. We never revert to the flawed artifact.
- **Full strategy (gating):** OOS Sharpe across outer folds positive in ≥ 3/4
  folds, or the swap does not ship. (Beating the ~0.85 honest reference is a
  target, not a hard gate — that number is itself partly selection-tainted.)
- **Leakage tests are gating**, not optional (see §9). Any leak found voids the
  fold's results until fixed.

---

## 9. Testing

- **Unit:**
  - Leakage tests: scaler/reducer/model never see test-fold rows; assert fit is
    train-only.
  - Fold mechanics: purge and embargo windows correctly exclude overlapping
    observations.
  - Interface contract: book output shape `(dates × assets)`, range `[−1, +1]`,
    NaN rate < 50%, non-constant (matches `validate_forecast`).
  - Coverage logic: low-coverage columns dropped per fold; imputation causal.
- **Regression:** existing combiner / pipeline golden tests stay green (we did
  not touch those layers). Legacy weekly-mode golden Sharpe 0.892293 unaffected.
- **Comparison harness:** current-book vs ML-book OOS IC side-by-side per book,
  reported per fold (not just pooled).

---

## 10. Scope & Sequencing

**All three books (TF, CT, FC) are in scope and delivered in this spec**, each
with both the linear and nonlinear model families. The harness is shared; the
books differ only in feature family (§4).

- **Build order (engineering, not scope reduction):** stand up the shared
  `src/signals/ml/` pipeline + `src/validation/nested_wf.py` harness against the
  **CT** book first — it has the cleanest idiosyncratic edge (idio IC 0.0316 >
  raw 0.0288), so it's the best signal to debug the harness on. Then apply the
  *same* harness to **TF** and **FC**. CT is the first integration target, not a
  gate on whether TF/FC get done — all three ship.
- **Per-book independence:** each book runs the full linear + nonlinear bake-off
  and is judged on its own kill criterion (§8). A book whose ML fails the floor
  falls back to the **equal-weight de-contaminated** version of its feature family
  (not the contaminated original) and is flagged for redesign; the other two are
  unaffected.
- **Spec #2 (separate):** data expansion (Deribit options backfill, CoinGlass
  implementation if justified, `long_short_ratio` activation), each measured as a
  causal OOS increment using *this* harness.

---

## 11. Key File Touch-Points (for the implementation plan)

| Area | File(s) | Change |
|---|---|---|
| Book internals | `src/signals/books/ct.py`, `tf.py`, `fc.py` (all three) | Swap weighted-sum → ML model behind same interface (CT is first integration target) |
| New: ML pipeline | `src/signals/ml/` (new module) | Per-book pipeline (transforms, reducer, model), causal |
| New: nested-WF harness | `src/validation/nested_wf.py` (new) | Outer/inner loops, purge/embargo, per-fold retrain |
| Combiner | `src/portfolio/combiner.py` | **Unchanged** — consumes ML book output as before |
| Pipeline | `src/portfolio/pipeline_v4.py` | **Unchanged** |
| Tests | `tests/test_signals/`, `tests/test_validation/` | Leakage, fold mechanics, interface, comparison |

---

## 12. Open Questions (resolve during planning, not blocking)

- Exact inner-fold count and embargo length (start: 3 inner folds, 14-day
  embargo).
- GBT library choice (LightGBM vs sklearn HistGradientBoosting) — prefer one with
  deterministic seeding for reproducibility.
- Whether previously-ablated signals are added all at once or in a documented
  batch (affects how we narrate the "fair re-test").
