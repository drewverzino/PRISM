# Causal Per-Fold ICIR Feature Filter — Design

**Date:** 2026-06-28
**Status:** Approved design — pending implementation plan
**Branch:** `claude/ml-pipeline-monetization-test` (continuation)

## 1. Motivation

The honest nested-WF validation put the regime-augmented daily ML at net **+0.264** (retail $25K) vs
the books' **0.742** — a real but weak, genuinely orthogonal (corr +0.05) signal. Diagnosis: the ML
spreads weight across **374 base features (≈1,500 with regime interactions), most low-ICIR noise**,
while the books are a few concentrated, theory-driven signals. Diluting a weak signal across hundreds
of noisy dimensions plausibly caps the gross ceiling (ML ≈0.84 vs books ≈1.08).

This adds the one untested, well-targeted lever: **prune to the ICIR-rich features, causally,
per-fold**. Unlike meta-labeling (precision) or uniqueness sampling (label overlap — a no-op at our
h=1 target), feature filtering attacks *signal concentration* directly.

**Non-negotiable:** the selection must be **causal and per-fold** — ranking features on the full
sample would reproduce the exact selection bias that inflated the (later-refuted) 0.855.

## 2. Confirmed decisions

| # | Decision | Choice |
|---|----------|--------|
| D1 | Rank metric | **ICIR** (mean per-date IC / std), computed on the **train block only** — rewards consistent predictors that generalize. |
| D2 | Cutoff K | Selected **per outer fold by inner CV, jointly with the smoothing span** (no global tuning). |
| D3 | K grid | `(50, 150, None)` where `None` = keep all → the filter is **opt-in per fold** (can only help, never forced). |
| D4 | Scale | **$25K** retail only (signal-visible; $10MM is capacity-null regardless). Same `EVAL_KW` as the validation (cvx, empirical, participation_cap=0.10) for ML and books. |
| D5 | Model arms | linear (with regime interactions) + gbt, as separate tracks (as before). |

## 3. Components

### 3.1 Feature ICIR ranker (new, in `src/signals/ml/daily_harness/nested_wf.py`)
`feature_icir(X_train: pd.DataFrame, y_train: pd.Series) -> pd.Series` — per-feature train ICIR.
Vectorized: for each date, cross-sectionally rank each feature column and the target across assets,
take the per-date Spearman of (feature-rank, target-rank); ICIR = mean / std across train dates.
Returns a Series indexed by feature name, sorted descending. Causal — uses only the passed train rows.
(Mirrors `ic_diagnostics.cross_sectional_ic`/`icir` semantics; the target `y_train` is already the
forward demeaned/vol-scaled return, so no extra forward shift.)

### 3.2 Extend `nested_wf_oos` (modify same file)
Add `k_grid: tuple[int | None, ...] = (50, 150, None)`. Per outer fold:
1. `ranked = feature_icir(X[train], y[train])` (train-only).
2. Inner-CV over **(K, span)** grid: for each K (top-K features by `ranked`, `None`=all) and each
   span, fit on the inner-train subset → predict inner-val → smooth → score by naive-book Sharpe.
3. Pick best (K, span); refit on full outer-train using the top-K features; predict outer-test on
   those K features; smooth with the chosen span.
4. Record per-fold `(K, span)`. Return the assembled OOS panel + the list of `(K, span)` choices.
Backward-compat: default behavior must remain a superset — existing callers (no `k_grid` change)
should be bit-compatible if `k_grid=(None,)` is passed; the new default `(50,150,None)` always
includes `None` so the filter never *forces* pruning.

### 3.3 Runner (new `scripts/run_icir_filter_validation.py`)
Reuse the nested-WF validation path with the IC-filter active: regime-augmented linear + gbt through
`nested_wf_oos(..., k_grid=(50,150,None))` → `evaluate_via_pipeline(**EVAL_KW @ $25K)` vs
`evaluate_books_baseline(**EVAL_KW)`; plus the placebo-controlled overlay (reuse
`scripts/run_overlay_test.py` logic) on the filtered ML. Emit a results doc.

## 4. Measurement / verdict

- Did filtering **lift the standalone** vs the un-filtered regime ML (0.264)? Toward the books (0.742)?
- **What (K, span) did the inner CV pick per fold?** If it mostly picks `K=None` (keep-all), the
  filter isn't helping — report that plainly.
- Fold distribution + bootstrap CI (single OOS path — cite CIs, not points).
- Overlay: does the (possibly stronger) filtered ML diversify the books better than the 0.264 version
  (50/50 blend > 0.742, noise placebo does not)?

## 5. Guardrails / non-goals

- **Causality (the whole point):** ICIR ranked on train only; (K, span) selected per-fold by inner
  CV; no full-sample feature selection anywhere. `None`-in-grid keeps the filter opt-in.
- **Honesty:** feature selection typically buys ~0.1–0.3 Sharpe — could lift the standalone and the
  overlay but may narrow rather than close the 0.48 gap. If the inner CV prefers keep-all, say so.
  Report fold CIs, not point estimates.
- **Non-goals:** meta-labeling / uniqueness sampling are the **next** cycle (informed by this result;
  uniqueness needs a multi-day horizon to be non-trivial); no new data; holdout untouched; $25K only.

## 6. Open questions / follow-ups

- If filtering helps, a finer K grid and a per-fold ICIR-threshold variant are cheap follow-ups.
- Meta-labeling on the (filtered) primary signal is the planned next cycle; uniqueness sampling only
  if a multi-day-horizon variant is revisited (no-op at h=1).
