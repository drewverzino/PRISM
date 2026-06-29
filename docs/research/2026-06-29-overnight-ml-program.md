# Overnight ML Research Program — ground-up, first-principles (2026-06-29)

**Directive (user, going to bed):** work through the night, run the current IC-filter plan to
completion, then iterate ground-up to improve the daily pooled ML toward/beyond the books. Do not
stop; always try to improve. Ground-up order: **data → feature creation → feature selection →
model selection → model design/engineering → target variable → sizing/holding period.**

**Honest-research commitment (non-negotiable, overrides the user's "it will beat the book" prior):**
every result stays **causal, per-fold, placebo-controlled, honest CIs, no global selection**. Report
NULL as NULL. The bar that distinguishes real edge from overfit is not lowered by enthusiasm. (This
is why the 0.855 was killed and the 0.642 is trusted.)

**Standing authorization:** the user pre-approved continuous autonomous iteration, so I proceed
without per-experiment approval. New CODE still gets hermetic tests; every measurement keeps the
causal/placebo discipline. Heavy runs go to the background (serialize — one heavy pipeline run at a
time to avoid CPU contention); each completion re-invokes me to interpret + launch the next.

## State at start of program

- Branch: `claude/ml-pipeline-monetization-test`. Scale for signal: **$25K** (cvx + empirical).
- **Best so far: regime linear, IC-filtered, nested-WF = net Sharpe 0.642** (CI [−0.27,1.49],
  turnover 0.60, MaxDD −31%) vs **books 0.742** (CI [−0.12,1.64], turnover 0.99, MaxDD −47%).
  Within-noise, better risk profile. (Un-filtered was 0.264 → IC-filter was a +0.38 lift.)
- Overlay-on-filtered ML running (`byxqluu07`) — does the ~0.64 orthogonal ML blend > books 0.742?
- Harness (all causal/tested): `build_combined_feature_library` (374), `regime_features`
  (posterior+interactions), `nested_wf_oos(k_grid=...)` (per-fold (K,span) selection),
  `evaluate_via_pipeline`/`evaluate_books_baseline` (cvx+empirical), `run_overlay_test`,
  `feature_icir`. Targets: `demeaned_forward_return`, `vol_scaled_demeaned_forward_return`.

## Experiment queue (prioritized; will reorder as results inform)

Each experiment: hypothesis → (new code TDD'd if needed) → causal run → honest read (+ placebo
where a blend/selection is involved) → append result below → decide next.

1. **[in progress] Finish IC-filter plan:** overlay on filtered ML + results doc + final review.
2. **Diagnose the signal carriers** (cheap, high-info): dump the per-fold top-ICIR features — *what*
   is the signal? (families, horizons). Informs feature creation + selection.
3. **Feature selection depth:** finer K grid {10,25,50,100}; ICIR *stability* selection (features
   consistently high across folds); correlation-pruning of redundant high-IC features.
4. **Model selection:** elastic-net (L1+L2 → built-in sparse selection, complements IC-filter);
   per-fold ridge-alpha / gbt-depth tuning by inner CV; LightGBM if available.
5. **Target variable** (historically a big lever — vol-scaled >> demeaned): triple-barrier labels;
   sign/quantile classification; multi-horizon (h=3/5 with embargo); smoothed target.
6. **Model design:** linear+gbt ensemble/stack; richer regime conditioning.
7. **Sizing/holding:** turnover-budgeted cvx (cost-penalty knob); no-trade-band / holding-period
   sweep; the overlay/blend as the deployable form if it diversifies.
8. **Data layer:** coverage repair / drop chronically-NaN features (largely subsumed by IC-filter);
   NO new external data overnight (options/IV needs API/keys — flag for the user).

## Running log (append per experiment)

- E1 (IC-filter): regime linear 0.264 → **0.642** at $25K; inner CV chose K=50 in 3/5 folds (filter
  genuinely selected). gbt 0.561. Within noise of books 0.742, better turnover/drawdown. ✅ real lift.
- E1b (overlay on filtered ML): **books+ML blend 0.956 (50/50) / 0.969 (inv-vol) vs books 0.742**;
  corr 0.02; noise placebo 0.30/−0.10 (valid). ✅ DEPLOYABLE diversifying overlay (placebo-confirmed,
  not the prior mirage). Caveat: single path, wide CIs. → north star = max(ML standalone × orthogonality).
- E2 (next): model selection — elastic-net (sparse, complements IC-filter) + per-fold alpha tuning;
  evaluate by BLEND Sharpe, not just ML standalone.
