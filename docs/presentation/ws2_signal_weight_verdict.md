# WS2 — Within-book signal-weight optimization: verdict

**Date:** 2026-06-24 · Branch `feature/regime-ic-optimization` · WS2 of the regime-aware
IC-optimization spec.

**Question:** Can a learned, causal optimizer improve on the hand-set within-book sub-signal
weights (`TF_PRIOR_WEIGHTS`) by maximizing out-of-sample rank-IC?

**Method:** `src/signals/signal_weight_opt.py` — a panel ridge regression of *future* returns
(`returns.rolling(h).sum().shift(-h)`, strictly causal) on the standardized sub-signal panels,
refit on an expanding monthly window, coefficients clipped non-negative, normalized, and shrunk
toward the prior. Evaluated OOS via `evaluate_learned_weights` (pooled rank-IC on the post-burn-in
dates, both composites scored on the same dates). TF book, 2019-11→2026-06, 6 active features
(options/macro feeds absent on the Mac re-backfill), n=14,148 pooled obs.

**Result:**

| Composite | OOS rank-IC |
|---|---|
| Hand-set prior | **+0.0173** |
| Ridge-learned (λ=0.3) | **−0.0018** |

**The hand-set prior beats the learned weights out-of-sample.** Per the spec's
ship-only-if-it-wins-OOS gate, **the learned weights are NOT wired into the live pipeline; the
priors stand.** (`compute()` output is unchanged; only a `compute_panels()` accessor was added.)

**Interpretation (and why this is a valuable result):** on thin data with book ICs ~0.05, the
optimizer overfits in-sample and degrades OOS relative to the theory-grounded weights — exactly
the failure mode the discipline anticipated. The hand-set weights are not improvable by this
optimizer on this data, and adding the learned layer would only have inflated the trial count.

**Implication for WS3 (C3):** regime-conditional re-optimization splits the data into ~110
obs/regime — *more* data-starved than this within-book case that already lost. WS2 is strong
prior evidence that C3 will also lose to the locked authority matrix OOS. C3 should still be run
as the spec's validated experiment, but the expected (and defensible) outcome is "keep the locked
matrix."

**Status:** WS2 complete. Infrastructure shipped + tested (238 signal tests pass); verdict is a
documented negative result. No live behavior change.
