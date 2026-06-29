# Regime-Augmented ML, Nested-WF Validated, cvx-Sized, Empirical-Cost — Design

**Date:** 2026-06-28
**Status:** Approved design — pending implementation plan
**Branch:** `claude/ml-pipeline-monetization-test` (continuation of the monetization investigation)

## 1. Motivation

The turnover-frontier run (`docs/research/2026-06-28-turnover-frontier-results.md`) produced a
swept-best **net Sharpe 0.855** (slow-only + smooth42) that *nominally* beat the books (0.559) at
equal turnover — but it is **not trustworthy**: it is the max over ~14 globally-swept configs
(selection-on-the-OOS-path), its CI lower bound is ≈0, and heavy smoothing converges to book-like
behavior. Three additional gaps were identified:

1. **No regime conditioning in the ML signal.** The override path inherits the pipeline's regime
   *exposure* (`exposure_scalar`) and regime-conditional *gating*, but the ML **forecast** is a
   single pooled model that predicts identically in every regime — while the books' core edge is
   *routing signal authority by regime*.
2. **Not using the cost-aware optimizer** (was Carver inverse-vol; the cost-aware cvx sizer recovers
   ~+0.2 and should be used).
3. **Costs were the flat per-bps model**, not the realistic size-aware empirical model.

This spec builds the **honest, unbiased** test: a regime-augmented model, validated by a **nested
walk-forward** that selects the tuned knob (smoothing span) *per fold* (removing the selection
bias), monetized through the **cost-aware cvx optimizer** under the **empirical cost model**, with
the **vol budget matched** to the books — and compares apples-to-apples against the books under the
identical setup.

## 2. Confirmed decisions

| # | Decision | Choice |
|---|----------|--------|
| D1 | Regime incorporation | **Posterior features + interactions.** Add the 3 causal regime posteriors (p_trending/p_choppy/p_stress) as broadcast features; the **linear** arm also gets feature×posterior interactions (ridge-regularized, no selection); the **GBT** arm gets base+posteriors and learns interactions natively. |
| D2 | Feature pool | **Combined 374** (292 slow + 82 fast) **+ regime** (per the "use both slow+fast" directive). Pool is fixed — not a tuned knob. |
| D3 | Bias removal | **Nested walk-forward.** The only globally-tuned knob that produced 0.855 — smoothing span — is selected **per outer fold** by inner CV. No global tuning. |
| D4 | Optimizer | **`sizer="cvx"`** (cost-aware `μ'w − cost·|Δw|`) for the outer evaluation. |
| D5 | Cost model | **`cost_model="empirical"`** (fee + CS/AR spread + Almgren √-law size-aware impact + funding), same `cost_nav` and `participation_cap` for **both** ML and books. |
| D6 | Vol budget | Same `base_vol_target` for both (the `vt_factor` already equalizes portfolio vol); **verify realized-vol parity** and ex-post normalize CAGR/MaxDD to a common vol for the non-Sharpe stats. |
| D7 | Holdout | **Untouched** this round (Rule 7). It is the separate one-touch final gate only if the nested WF holds. |

**Cost scale (`cost_nav`):** default to the project's re-validation standard **$10MM** with
`participation_cap=0.10` (capacity-stress scale where impact actually bites — the honest setting for
a high-turnover signal), applied identically to ML and books. Configurable.

## 3. Components

### 3.1 Regime-augmented feature builder (new `src/signals/ml/daily_harness/regime_features.py`)
- `regime_posterior_panel(fs, symbols, **pipeline_kwargs) -> pd.DataFrame`: run the books pipeline
  once, take `result.blended_posterior` (causal p_trending/p_choppy/p_stress per date), return a
  date-indexed frame of the 3 posteriors. (Causal — the pipeline's HMM uses a rolling monthly refit.)
- `augment_with_regime(library, posterior, *, interactions: bool) -> dict[str, pd.DataFrame]`:
  add 3 broadcast posterior panels to the library; when `interactions=True` (linear arm), add
  `feature_i × posterior_r` panels (374 × 3). GBT arm uses `interactions=False`.

### 3.2 Nested walk-forward harness (new `src/signals/ml/daily_harness/nested_wf.py`)
- `nested_wf_oos(X, y, returns_panel, *, model, spans, n_outer=5, embargo=2) -> tuple[pd.DataFrame, list[int]]`:
  - Outer = `purged_walk_forward_folds(dates, n_outer, embargo)`.
  - Per outer fold: split the outer-**train** once (inner purge); for each `span` in `spans`, fit
    `model` on inner-train → predict inner-val → `_smooth_predictions(span)` → score by the cheap
    **naive-book net Sharpe** (`metrics.long_short_weights`+`book_pnl`+`sharpe`); pick the best span.
    Refit `model` on full outer-train, predict outer-test, smooth with the selected span.
  - Return the assembled outer-test OOS prediction panel + the per-fold selected spans.
  - Inner selection touches only train data; no outer-test leakage.

### 3.3 Evaluation (reuse `evaluate_via_pipeline` / `evaluate_books_baseline`)
- ML: `evaluate_via_pipeline(fs, symbols, oos_panel, sizer="cvx", cost_model="empirical", cost_nav=1e7, participation_cap=0.10)` (smooth already applied per-fold, so `smooth_span=1` here).
- Books: `evaluate_books_baseline(fs, symbols, oos_start, sizer="cvx", cost_model="empirical", cost_nav=1e7, participation_cap=0.10)` over the same outer-test union.
- Metrics: net Sharpe + **per-fold distribution** + bootstrap CI + turnover + CAGR + MaxDD. Add a
  realized-vol check (ML vs books) and ex-post vol-normalized CAGR/MaxDD.

### 3.4 Runner + results (new `scripts/run_nested_wf_validation.py`)
For model ∈ {linear, gbt}: build the regime-augmented pool (interactions for linear, not gbt) →
`nested_wf_oos` → evaluate (cvx, empirical). Plus the books baseline (cvx, empirical) over the same
union. Emit a markdown report (per-fold table + summary) to
`docs/research/2026-06-28-nested-wf-validation-results.md`.

## 4. Data flow

```
books pipeline run ─▶ blended_posterior (causal regime) ─┐
combined 374 library ────────────────────────────────────┼─▶ augment_with_regime ─▶ X (regime-aug)
                                                          │
        nested_wf_oos(model, spans):  outer folds; inner span-selection (naive-book Sharpe);
                                      refit train → predict test → smooth(selected span)
                                                          ▼  assembled unbiased OOS forecast
              evaluate_via_pipeline(sizer="cvx", cost_model="empirical", cost_nav=1e7)  ◀── books baseline (same)
                                                          ▼
              net Sharpe + per-fold dist + CI + turnover + CAGR/MaxDD (vol-matched)  ─▶ verdict
```

## 5. Verdict

The decisive output: the **per-fold-selected nested-WF OOS net Sharpe** (unbiased) with its **fold
distribution + CI**, under cvx + empirical cost, vs the books under the identical setup. Positive
and competitive *across folds* (not one lucky fold) ⇒ the 0.855 was real and regime/optimization/
realistic-cost survive; collapse ⇒ it was selection bias. Either way it is the honest answer.

## 6. Guardrails / non-goals

- **Causality:** regime posterior is causal (pipeline HMM rolling refit); inner span selection uses
  only outer-train; smoothing is causal EWMA; outer folds purged/embargoed. No global tuning.
- **Apples-to-apples:** identical pool-independent pipeline config for ML and books — same `sizer`,
  `cost_model`, `cost_nav`, `participation_cap`, `base_vol_target`, window, and outer-test union.
- **Honesty:** report fold distribution + CIs, never a single point; recall the books' gross ceiling
  was ≥ ML's — state whether nested WF clears the books *with* fold-consistency, not just on the mean.
- **Non-goals:** no holdout this round (Rule 7); no leverage; no new raw features beyond 374∪regime;
  inner-selection proxy (naive-book Sharpe) is a cheap stand-in for the cvx-empirical outer metric
  (acknowledged); per-fold selection is over smoothing span only (pool fixed by directive).

## 7. Open questions / follow-ups

- If nested WF holds: the one-touch **holdout** is the final gate; also report **Calmar** (the
  drawdown gap) and test the ML as an **overlay** on the books (orthogonality) vs replacement.
- `cost_nav` sensitivity (retail $25K vs capacity $10MM) is a quick follow-up sweep if the $10MM
  result is borderline.
