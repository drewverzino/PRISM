# WS3 — C3 regime-conditional re-optimization: verdict

**Date:** 2026-06-24 · Branch `feature/regime-ic-optimization` · WS3 of the regime-aware
IC-optimization spec.

**Question:** Can a learned, regime-conditional book-authority weighting beat the locked
`SCALAR_MATRIX` (the first-principles TF/CT/FC × regime authority) out-of-sample?

**Method:** the WS2 causal optimizer applied per regime — book composites (TF/CT/FC) as the
features, the locked matrix column for each regime as the prior, evaluated OOS via
`evaluate_learned_weights` (pure-learned, lambda=0) on the leakage-audited causal machinery.
Window 2019-11→2026-06, rule-based regime labels.

**Result (OOS pooled rank-IC, learned vs locked):**

| Regime | Locked | Learned | n | Verdict |
|---|---|---|---|---|
| Trending | +0.0127 | **−0.0684** | 7,698 | locked holds (learner overfits badly) |
| Choppy | +0.0279 | +0.0366 | 27,337 | learned edges (most-data regime) |
| Stress | +0.1794 | +0.1770 | 2,203 | locked holds (tie) |

**Learned beat locked in 1 of 3 regimes → KEEP THE LOCKED MATRIX.** The locked, first-principles
authority is not improvable by regime-conditional learning on this data; in the low-data trending
regime the learner overfits catastrophically (−0.068 OOS). Per the spec's ship-only-if-it-wins
gate, **C3 ships nothing — the locked matrix stands, and Rule 6's DSR protection is preserved.**

**Side-finding worth keeping:** the IC is by far highest in **stress** (~0.18, both schemes) — the
strategy's edge is concentrated in the capitulation/contrarian regime, consistent with the
behavioral thesis. Choppy carries the most data; trending the least signal.

**Status:** WS3 complete. A documented negative result; no live behavior change.
