# Phase 2 — Causal Feature Partition + Measurement — Summary

**Date:** 2026-06-27 · **Branch:** `feat/per-book-ml-phase2` · **Status:** seed-pool measurement complete; full-pool transcription (Task A6) pending.

**Framing (spec §5, Rule 9):** measurement, not rescue. The framework is empowered — and expected — to be able to return "no edge." A causally-clean book with no distinguishable edge is a valid, capital-preserving result.

---

## What was built

1. **Feature library** (`src/signals/ml/feature_pool/`): 8 new causal FeatureStore accessors (order_flow, perp_basis, book_depth, spread_estimate, realized_vol, exchange_flow, stablecoin_supply, crypto_macro) + a `RecipeSpec` registry of **21 seed features** covering every computable data family, gated by universal causality / range / no-future-leak / determinism tests. (The full ~291-pool transcription, Task A6, is not yet done — see Caveat.)
2. **Causal partition** (`src/signals/ml/partition.py`): feature×feature Spearman correlation on a **frozen 2020-2021 window** (NO forward returns), agglomerative clustering on `1−|corr|` at threshold 0.5, theory-anchored cluster→book assignment with a shared universal overlap. Frozen across folds.
3. **Measurement** (`scripts/run_book_ml_phase2.py`): the unchanged Phase-1 nested-WF harness, fed each book's allocated panels via a minimal `panel_source` seam; net-of-cost empirical $10MM gate; Phase-2-vs-Phase-1 increment per book.

Partition on the real 18-asset seed library: 12 clusters; allocations TF=18 / CT=14 / FC=13 (heavy universal overlap at this small N); orthogonality within-book |corr| 0.24 > cross-book 0.10.

---

## Result — no distinguishable net-of-cost edge (seed pool)

| Book | Phase-1 mean netSharpe | Phase-2 mean netSharpe | Δ | beats-baseline (P2 / P1) | best fold IC |
|------|--:|--:|--:|:--:|--:|
| TF | −0.55 | +0.22 | +0.77 | 2/2 / 2/3 | 2022 +0.077 |
| CT | −0.77 | −0.14 | +0.64 | 1/3 / 0/3 | 2022 +0.109 |
| FC | −0.22 | −0.89 | −0.67 | 1/2 / 1/2 | 2022 +0.075 |

**Honest conclusion: the genuinely-new data, in this 21-feature seed subset, does NOT add a distinguishable net-of-cost edge.**

- **TF's positive mean is a high-variance artifact, not an edge.** Per-fold net Sharpe is +1.52 (2022) / −2.22 (2023) / +1.37 (2024) — range > 3.7 over n=3. The 2024 fold has `ic_ml = NaN` (the selected lasso collapsed to a near-constant cross-sectional score), so its +1.37 Sharpe is a portfolio/regime artifact, not cross-sectional skill. The one above-floor IC (2022, +0.077) is < 1 standard error from zero (SE ≈ 1/√52 ≈ 0.14).
- **CT improved but remains net-negative on average** (−0.14). Its 2022 IC (+0.109) is the single most interesting number but is still < 1 SE from zero and is contradicted by negative ICs in 2023/2024.
- **FC got worse** (−0.22 → −0.89). Clear no-edge / negative; the 2024 fold again shows a lasso `NaN` IC.
- **Across all three books, every fold IC is within ~1 SE of zero** — statistically indistinguishable from noise (Rule 9). Two of nine folds have undefined IC.

Lookahead discipline held: the partition uses only feature×feature correlations on the frozen 2020-2021 window (`test_correlation_uses_only_window` green), forward-return IC enters only inside each book's causal per-fold ML (the unchanged Phase-1 harness), and the partition is frozen across folds. No new leak versus Phase 1.

---

## Caveat — this is the SEED pool, not the full 378-pool

Task A6 (transcribing the remaining ~270 computable features into the registry) is **not yet done**. The measurement above is on 21 seed features (1-3 per family). The framework is complete and validated end-to-end; expanding the registry is a gated, low-risk data-entry step (the universal causality/range tests validate every addition, and the partition/measurement are agnostic to registry size). The prior — from the pool doc's own standalone screening ("rejected standalone" for most candidates) and the Phase-1 null — is that breadth within families does not convert this near-null into a distinguishable edge. A6 will test that directly; do NOT tune the partition (cut threshold, overlap set) to chase a number (Rule 6/9).

---

## Decision

On current evidence, Phase 2 (seed pool) is a **clean near-null** consistent with Phase 1: genuinely-new data does not add net-of-cost alpha distinguishable from noise. This is a publishable, capital-preserving result. Next lever: complete A6 and re-run; if it remains null, the honest finding stands that the existing + new free data does not carry a tradeable net-of-cost edge for this strategy at $10MM.
