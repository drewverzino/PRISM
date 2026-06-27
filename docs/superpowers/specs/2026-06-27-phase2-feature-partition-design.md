# Phase 2 — Causal Per-Book Feature Partition + Measurement (Design Spec)

**Date:** 2026-06-27
**Branch context:** `feat/per-book-ml-phase1`
**Status:** Approved design, pending implementation plan
**Author:** Drew Verzino + Claude (brainstorming session)
**Builds on:** `docs/superpowers/specs/2026-06-26-causal-per-book-ml-design.md` (Spec #1 + the
2026-06-27 cost-realism amendment). Phase 1 (linear ML on each book's *existing* per-signal
columns) is complete and established a clean, fair **null** across all three books — see
`docs/presentation/2026-06-27-{ct,tf,fc}-ml-phase1.json`. Phase 2 is the next lever the
amendment anticipated: admit the genuinely-new 378-feature pool.

---

## 1. Motivation & the Phase-1 result we are building on

Phase 1, fairly tested (available-since coverage gate, 4-model linear bake-off, net-of-cost
empirical $10MM, nested walk-forward, all causal), found **no tradeable net-of-cost edge in
any book** on the *existing* per-signal columns:

| Book | ML beats baseline | best ML IC | mean net Sharpe | floor/gate |
|------|:--:|--:|--:|---|
| CT | 0/3 | +0.015 | −0.77 | FAIL |
| TF | 2/3 | +0.018 | −0.55 | FAIL (narrow) |
| FC | 1/2 | +0.037 | −0.22 | FAIL |

Every IC is below the ~52-week noise floor (≈0.05, Rule 9); cost dominates any whisper of
signal; even the hindsight-advantaged hand-built books are ~0 IC. The existing columns are
near-noise on clean data at real cost.

**Phase 2's narrow bet:** the 378-pool (`docs/research/2026-06-27-feature-pool-per-book.md`)
contains ~291 candidate features built from data the existing columns never used — order flow
/ CVD, perp basis, book depth, microstructure spread, 5-minute realized vol, on-chain
momentum, stablecoin liquidity, dominance/rotation. Phase 2 tests whether this genuinely-new
information, **de-redundified and routed to the book it fits best**, carries a marginal
net-of-cost edge the existing columns lacked. The prior remains near-null (the earlier
screening, `2026-06-27-new-data-feature-library.md`, rated most candidates "rejected
standalone"); the framework is empowered, and expected to be able, to return **"no edge."**

---

## 2. Goals / Non-Goals

### Goals
- Build the computable subset of the 378-pool as a reusable **feature library** of causal
  `(dates × assets)` columns with coverage masks.
- Compute a **causal per-book feature partition** ("the best divide") — theory-anchored,
  refined by feature-correlation clustering, so each book (TF/CT/FC) gets a coherent,
  relatively-independent feature set with a small shared overlap.
- Measure each book's ML on its **allocated** set with the *unchanged* Phase-1 nested-WF
  harness, reporting the **Phase 2 vs Phase 1** net-of-cost OOS increment per book.

### Non-Goals
- **No GBT / nonlinear models** — still linear-first (elastic-net, ridge, lasso, PLS bake-off).
  Nonlinearity is a later phase, gated on a linear book clearing the floor.
- **No change to the nested-WF harness's causal logic, gates, regime `SCALAR_MATRIX`,
  combiner, cost model, or available-since coverage gate.** The only harness change is a
  minimal **panel-source injection** (a `panel_source` callable defaulting to
  `base_book.compute_panels`) so a book consumes its *allocated* panels instead. Phase 2 only
  changes *which feature panels* a book sees.
- **No forward-return IC in the allocation** (see §4) — that would reintroduce the 2026-06-24
  audit's lookahead.
- **No per-fold re-allocation** — the partition is frozen (see §4), for causality and
  interpretability.

---

## 3. Architecture — three layers

### Layer 1 — Feature library (`src/signals/ml/feature_pool/`)
A library that builds the **computable** subset of the 378-pool as a `dict[str, pd.DataFrame]`
of causal, standardized `(dates × assets)` columns, plus a per-feature **coverage mask**.

- **New FeatureStore accessors** (the not-yet-wired tables from `schema.py`; the pool doc notes
  these must be added): `order_flow` (taker_buy_ratio, net_taker_base, quote_volume),
  `perp_basis` (basis), `book_depth` (depth_imbalance, bid/ask notional), `spread_estimate`
  (cs/ar spread bps), `realized_vol` (rv_5m, n_bars), `stablecoin_supply` (usdt/usdc/total),
  `crypto_macro` (btc_dominance_proxy, eth_btc, btc_mcap), `exchange_flow` (BTC/ETH).
- **Feature construction** follows the pool doc's causal recipes (`.shift(1)`, rolling
  `min_periods`, `ts_standardize`/`xs_standardize`, tanh where specified). Price/funding/OI
  families reuse existing accessors. Parameterized variants (multi-horizon tsmom, multi-window
  funding, etc.) are generated, not hand-written one-by-one.
- **Coverage masks** record each feature's availability class (full-18, BTC/ETH-only, 11–12/18
  on-chain, 2023-06+ book_depth, market-wide broadcast). Features are never imputed across
  data-source gaps; the available-since coverage gate (Phase 1) handles sparsity downstream.
- Output contract: `build_feature_library(fs) -> dict[str, pd.DataFrame]`, each value a causal
  `(dates × assets)` panel. This is the universe the partition draws from.

### Layer 2 — Causal partition (`src/signals/ml/partition.py`)
Computes the fixed per-book allocation `{ "tf": [...], "ct": [...], "fc": [...] }` (with
overlap) from the library.

1. **Theory anchor (a priori):** each feature's theoretical home book comes from the pool
   doc's family→book mapping (momentum/trend → TF, contrarian/mean-reversion/cycle → CT,
   carry/vol-premium → FC; cross-book/macro → candidate-shared).
2. **Correlation structure (causal, no forward returns):** compute the feature×feature
   Spearman correlation matrix on a **frozen early in-sample window (2020-01-01 → 2021-12-31)**,
   pooled across assets (stacked long). This uses only feature *relationships*, never forward
   returns or IC — so it cannot leak test-period performance.
3. **Cluster:** agglomerative hierarchical clustering on distance `1 − |corr|`; cut at a
   distance threshold to form clusters of mutually-correlated features.
4. **Assign cluster → book:** by the cluster's majority theoretical home **and horizon fit**
   (fast features → TF h=5, cycle/slow → CT h=21, carry → FC h=7). A cluster whose features
   span books, or a "universal" cluster (funding, breadth, market-regime, vol), is assigned to
   **all** books it bridges — this is the controlled **overlap**.
5. **Outputs:** the frozen allocation dict + an **orthogonality report** (mean within-book vs
   cross-book feature correlation; the partition is "good" when cross-book ≪ within-book) + the
   cluster→book assignment table for the spec/wiki record.

**Causality note:** the allocation is computed **once** on 2020–2021 and **frozen** for all
folds. For fold 1 (train 2020–2021) it is in-sample-train; for folds 2–3 it is strictly a
priori. Because it uses correlations (a structural property), not fitted forward-return
performance, it is lookahead-safe in all folds. It is a *design artifact*, not a predictor.

### Layer 3 — Measurement (reuse the Phase-1 `src/validation/nested_wf.py` harness)
Add one minimal seam: a `panel_source` callable (defaulting to `base_book.compute_panels`, so
Phase-1 behavior and tests are bit-unchanged). Phase 2 passes a **feature provider** that
returns the book's *allocated* panels — `allocated_panels(library, partition, book_name)`.
Everything else — the 4-model bake-off, available-since coverage, demeaned target, per-fold
causal refit, net-of-cost empirical $10MM, BTC B&H reference — is identical to Phase 1.

Per book, report **Phase 2 (allocated pool) vs Phase 1 (existing columns)**:
net-of-cost OOS IC per fold, vs the equal-weight de-contaminated baseline of the *allocated*
set, vs BTC B&H, and the net-of-cost OOS Sharpe distribution.

---

## 4. Lookahead discipline (the load-bearing constraint)

- The partition consumes **only feature×feature correlations** on a **frozen 2020–2021 window**
  — no forward returns, no IC, no test-period data.
- Forward-return IC enters **only** inside each book's per-fold ML (causal, train-only, as in
  Phase 1).
- The partition is **frozen** across folds (not refit), so it is identical and a priori for the
  OOS test years.
- This is precisely structured to avoid the 2026-06-24 audit's failure mode (end-of-sample IC
  used to curate). Leakage tests (the Phase-1 suite) remain gating.

---

## 5. Kill criteria (net-of-cost, per the Phase-1 amendment + the increment)

- **Per book (floor):** allocated-pool ML OOS rank IC positive in ≥3/4 folds, distinguishable
  from zero, AND beats the equal-weight de-contaminated baseline of the allocated set.
- **Full strategy (gate):** net-of-cost OOS Sharpe positive in ≥3/4 folds.
- **The Phase-2 increment (the point):** Phase 2 must **beat Phase 1** net-of-cost OOS (IC
  and/or Sharpe) per book to justify the added features. If Phase 2 ≈ Phase 1 (both null), the
  honest conclusion is **"genuinely-new data does not add net-of-cost edge"** — a publishable,
  capital-preserving result.
- **Reported, not gated:** vs BTC B&H; the orthogonality report; per-fold coverage (which
  late-arriving families were admissible per fold).

---

## 6. Overfitting guards (≈156 effective weekly samples vs a large pool)

- **Linear-first** 4-model bake-off (elastic-net / ridge / lasso / PLS); ridge guarantees a
  non-collapsing candidate.
- **The partition itself is dimensionality control:** clustering de-redundifies (correlated
  features collapse into the book they fit), and each book sees only its allocated subset, not
  all 378 — materially smaller per-book design matrices.
- **Available-since coverage** gate drops insufficiently-covered features per fold.
- **Per-fold causal refit + purge/embargo**, demeaned cross-sectional target, winsorized.
- **No allocation tuning to a number** (Rule 6/9): the partition is fixed by theory +
  correlation structure, not chosen to maximize OOS.

---

## 7. Scope & sequencing

Large; sequenced as two build phases under this one spec:
- **2A — Feature library:** wire the ~8 new accessors + build the computable feature panels +
  coverage masks. The bulk of the mechanical work; TDD per accessor/family.
- **2B — Partition + measurement:** the clustering/allocation module + the feature provider +
  the per-book Phase-2 runs and the Phase-1-vs-Phase-2 comparison artifact.

Realistically multi-session, especially while tooling is intermittent.

---

## 8. Key file touch-points (for the implementation plan)

| Area | File(s) | Change |
|---|---|---|
| New: FeatureStore accessors | `src/data/features.py` | Add accessors for order_flow, perp_basis, book_depth, spread_estimate, realized_vol, stablecoin_supply, crypto_macro, exchange_flow |
| New: feature library | `src/signals/ml/feature_pool/` (new) | Build computable 378-pool panels + coverage masks |
| New: partition | `src/signals/ml/partition.py` (new) | Theory-anchored correlation clustering → frozen per-book allocation + orthogonality report |
| New: feature provider | `src/signals/ml/feature_pool/provider.py` (new) | `allocated_panels(library, partition, book_name)` for the harness |
| Harness | `src/validation/nested_wf.py` | **Unchanged** — consumes allocated panels via the provider (a `panel_source` injection point may be added if not already present) |
| Run | `scripts/run_book_ml_phase1.py` → Phase-2 variant | Drive the allocated-pool runs; emit Phase-1-vs-2 comparison |
| Tests | `tests/test_signals/`, `tests/test_validation/` | Accessor causality, feature recipes, partition determinism/causality + orthogonality, leakage |

---

## 9. Open questions (resolve in planning, not blocking)

- Cluster cut threshold / target cluster count (start: distance threshold ≈ 0.5 on `1−|corr|`,
  i.e. group features with |corr| ≳ 0.5; tune by the orthogonality report, NOT by OOS).
- Overlap aggressiveness: which "universal" clusters are shared across all books vs assigned
  to a primary (start: share only funding, breadth, market-regime, broad vol).
- Whether the partition-correlation window should be the frozen 2020–2021 or the full
  pre-holdout IS pool (start: frozen 2020–2021 — most conservative; correlations make either
  low-risk).
- Exact list of features that are computable now vs deferred (options/Kraken tables remain
  empty — those features stay out, masked).
