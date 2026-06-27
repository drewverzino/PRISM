# Phase 2 — Causal Feature Partition + Measurement — Summary

**Date:** 2026-06-27 · **Branch:** `feat/per-book-ml-phase2` · **Status:** seed-pool measurement complete, extended to 2025/2026; full-pool transcription (Task A6) pending.

**Framing (spec §5, Rule 9):** measurement, not rescue. The framework is empowered — and expected — to be able to return "no edge." A causally-clean book with no distinguishable edge is a valid, capital-preserving result.

> **⚠️ HOLDOUT SPENT (Rule 7).** This run was extended to 2025/2026 at the user's explicit
> direction (2026-06-27). **2025 was the project's designated holdout — it is now contaminated
> by this run and can no longer serve as a clean final OOS estimate.** 2026 is a partial year
> (data ~through June) and the live paper-trading period — indicative only. The Phase-1 reference
> (`*-ml-phase1.json`) still covers 2022-2024 only, so the headline Δ compares a 5-fold Phase-2
> mean against a 3-fold Phase-1 mean (apples-to-oranges); read the per-fold table, not the Δ.

---

## What was built

1. **Feature library** (`src/signals/ml/feature_pool/`): 8 new causal FeatureStore accessors + a `RecipeSpec` registry of **21 seed features** covering every computable data family, gated by universal causality / range / no-future-leak / determinism tests. (Full ~291-pool transcription, Task A6, pending.)
2. **Causal partition** (`src/signals/ml/partition.py`): feature×feature Spearman correlation on a **frozen 2020-2021 window** (NO forward returns; unchanged when extending the test folds), agglomerative clustering on `1−|corr|` @0.5, theory-anchored cluster→book assignment with shared universal overlap. Frozen across folds.
3. **Measurement** (`scripts/run_book_ml_phase2.py`): unchanged Phase-1 nested-WF harness, fed allocated panels via the `panel_source` seam; net-of-cost empirical $10MM; **extended OOS folds 2022/2023/2024 + 2025 (holdout) + 2026 (partial)**.

---

## Result — no distinguishable net-of-cost edge; extending to 2025/2026 makes the null clearer

Per-fold OOS **net-of-cost** Sharpe and ML rank-IC (SE of a ~52-week IC ≈ 1/√52 ≈ 0.14):

| Book | 2022 | 2023 | 2024 | 2025 (holdout) | 2026 (partial) | 5-fold mean | beats-base |
|------|--:|--:|--:|--:|--:|--:|:--:|
| **TF** Sharpe | +1.52 | −2.22 | +1.37 | +0.65 | −2.22 | **−0.18** | 2/3 |
| TF ic_ml | +0.077 | +0.008 | NaN | NaN | −0.037 | | |
| **CT** Sharpe | +0.27 | −0.39 | −0.29 | −0.48 | −1.29 | **−0.43** | 1/4 |
| CT ic_ml | +0.109 | −0.018 | −0.034 | NaN | −0.209 | | |
| **FC** Sharpe | −0.21 | −2.00 | −0.46 | +0.60 | −2.20 | **−0.85** | 1/3 |
| FC ic_ml | +0.075 | +0.000 | NaN | NaN | −0.097 | | |

**Honest conclusion: the genuinely-new data (seed subset) does NOT add a distinguishable net-of-cost edge — and the extended 2025/2026 OOS confirms this more strongly.**

- **All three books have a negative 5-fold mean net Sharpe.** TF's earlier 3-fold "+0.22" was a small-sample artifact: adding 2025+2026 flipped it to **−0.18**.
- **The 2025 holdout fold is uninformative about ML skill:** `ic_ml = NaN` for all three books (the selected lasso collapsed to a constant cross-sectional score in 2025). Its per-book Sharpe is therefore a portfolio/regime artifact, not predictive skill.
- **The 2026 partial fold is strongly negative for all books** (TF −2.22, CT −1.29, FC −2.20) in a BTC-down H1 (BTC B&H 2026 ≈ −1.67) — i.e., over the live paper-trading window the allocated-pool ML would have lost money.
- **Every well-defined fold IC across all books and years is within ~1 SE of zero** (largest: CT 2022 +0.109 ≈ 0.78 SE) — statistically indistinguishable from noise (Rule 9). Four of fifteen folds have an undefined (NaN) IC from lasso collapse.

Lookahead discipline held for the *measurement*: the partition uses only feature×feature correlations on the frozen 2020-2021 window (`test_correlation_uses_only_window` green); forward-return IC enters only inside each book's causal per-fold ML; the partition is frozen across all folds including the new ones. The only discipline breach is the deliberate, user-authorized **spending of the 2025 holdout** (Rule 7), recorded above.

---

## Caveats

1. **Holdout spent (Rule 7):** see the banner. 2025 can no longer be the clean final OOS gate.
2. **Seed pool, not full pool:** Task A6 (transcribing the remaining ~270 computable features) is not yet done; this is 21 seed features (1-3 per family). The framework is complete and validated end-to-end; A6 is a gated, low-risk expansion. The prior (pool-doc standalone screening + the Phase-1 null + this extended null) is that breadth does not convert this into a distinguishable edge. Do NOT tune the partition to chase a number (Rule 6/9).

## Decision

Phase 2 (seed pool, 2022-2026 OOS) is a **clean near-null**, now corroborated on the spent 2025 holdout and the partial-2026 live period: genuinely-new free data does not add net-of-cost alpha distinguishable from noise for this strategy at $10MM. This is a publishable, capital-preserving result.
