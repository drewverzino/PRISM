# Phase 2 — Causal Per-Book Feature Partition + Measurement — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Admit the genuinely-new 378-feature pool as a causal feature library, route a frozen theory-anchored + correlation-clustered partition to each book (TF/CT/FC), and measure the net-of-cost OOS increment over the Phase-1 null using the unchanged nested-WF harness.

**Architecture:** Three layers. **(A) Feature library** — wire 8 not-yet-wired FeatureStore accessors, then build the *computable* subset of the pool as causal `(dates x assets)` panels via a recipe registry, with per-feature coverage masks. **(B) Partition + measurement** — compute the per-book allocation once on a frozen 2020-2021 window using ONLY feature-feature Spearman correlations (never forward returns), cluster on `1-|corr|`, assign clusters to TF(h=5)/CT(h=21)/FC(h=7) by theory + horizon with a shared universal overlap; inject the allocated panels into the harness through a `panel_source` seam and report Phase-2-vs-Phase-1 per book.

**Tech Stack:** Python 3.12, pandas, NumPy, scikit-learn (`AgglomerativeClustering`), scipy, pytest. Reuses `src/signals/signal_processing.py` causal primitives (`ts_standardize`, `xs_standardize`, `weighted_composite`), `src/signals/ml/` (pipeline, models, selection, baseline, coverage), and `src/validation/nested_wf.py`.

**Source-of-truth docs (read before starting):**
- `docs/superpowers/specs/2026-06-27-phase2-feature-partition-design.md` (APPROVED design — the spec this plan implements)
- `docs/research/2026-06-27-feature-pool-per-book.md` (the 378-pool; the **authoritative recipe list** for every feature, with per-feature causal recipe + coverage class)
- `docs/superpowers/specs/2026-06-26-causal-per-book-ml-design.md` (Phase-1 harness spec + 2026-06-27 cost amendment)

**Non-negotiable constraints (carry into every task):**
- **Linear-first.** No GBT / nonlinear models anywhere in Phase 2.
- **Partition uses ONLY feature-feature correlations** on a frozen 2020-2021 window. NEVER forward-return IC (that was the 2026-06-24 audit's lookahead). Forward-return IC stays inside each book's per-fold ML.
- **Everything causal:** `.shift(1)`, rolling/expanding with `min_periods`, per-fold scaler/winsor fit. Never full-sample fit of anything that touches the target.
- **Net-of-cost empirical $10MM gate** (`cost_model="empirical"`, `cost_nav=10_000_000`, `participation_cap=0.10`) — unchanged from Phase 1.
- **Available-since coverage** (the Phase-1 per-fold gate in `src/signals/ml/coverage.py`) handles sparse/late features downstream — do NOT impute across data-source gaps in the library.
- **Honest near-null framing.** The framework is free to return "no edge." Do NOT tune the partition (cut threshold, overlap set) to an OOS number. The partition is fixed by theory + correlation structure only.
- **Do NOT change** the harness's causal logic, gates, `SCALAR_MATRIX`, combiner, cost model, or the available-since coverage gate. The ONLY harness change is the `panel_source` injection (Task B5).

**Baseline to beat (per book, net-of-cost OOS, from `docs/presentation/2026-06-27-{ct,tf,fc}-ml-phase1.json`):**
| Book | h | ML beats baseline | best ML IC | mean net Sharpe |
|------|---|:--:|--:|--:|
| TF | 5 | 2/3 | +0.018 | -0.55 |
| CT | 21 | 0/3 | +0.015 | -0.77 |
| FC | 7 | 1/2 | +0.037 | -0.22 |

---

## File Structure

**Part A — Feature library**
- `src/data/features.py` — **MODIFY**: add 8 raw-table accessors (6 symbol-table, 2 market-wide). Mirror existing `funding_rate`/`liquidations`/`open_interest` accessors exactly.
- `src/signals/ml/feature_pool/__init__.py` — **NEW**: package marker; re-export `build_feature_library`.
- `src/signals/ml/feature_pool/recipes.py` — **NEW**: `RecipeSpec` + causal builders (`per_symbol_ts`, `panel_xs`, `broadcast_ts`, `interaction`).
- `src/signals/ml/feature_pool/registry.py` — **NEW**: registered `RecipeSpec`s for the computable subset, grouped by data family.
- `src/signals/ml/feature_pool/masks.py` — **NEW**: `CoverageClass` + `coverage_mask(panel)`.
- `src/signals/ml/feature_pool/library.py` — **NEW**: `build_feature_library(fs)` + `library_coverage(library)`.

**Part B — Partition + measurement**
- `src/signals/ml/partition.py` — **NEW**: `feature_correlation`, `cluster_features`, `assign_clusters_to_books`, `orthogonality_report`, `build_partition`, `Partition`.
- `src/signals/ml/feature_pool/provider.py` — **NEW**: `allocated_panels(library, partition, book_name)`.
- `src/validation/nested_wf.py` — **MODIFY**: add the `panel_source` seam (one parameter, one defaulted call site).
- `scripts/run_book_ml_phase2.py` — **NEW**: drive each book's Phase-2 run and emit the comparison JSON.

**Tests:** `tests/test_data/test_new_accessors.py` (NEW), `tests/test_signals/test_feature_recipes.py` (NEW), `tests/test_signals/test_feature_library.py` (NEW), `tests/test_signals/test_partition.py` (NEW), `tests/test_signals/test_feature_provider.py` (NEW), `tests/test_validation/test_nested_wf.py` (MODIFY).

**Test commands (worktree root):** Targeted `uv run pytest <path> -q -o addopts=""`; full gate `uv run pytest tests/test_signals tests/test_validation tests/test_data -q -o addopts=""`.

---

# PART A — Feature Library

## Task A1: Symbol-table FeatureStore accessors (6)

Wire the 6 per-symbol unwired tables. Mirror `funding_rate`/`liquidations`: cache key `"{table}_{symbol}"`, `self._store.query(table, symbol=..., start=self._start, end=self._end)`, return value column(s) or empty Series/DataFrame. **No `.shift()`/`.ffill()`** — raw daily series; causality is the recipe's job. `realized_vol` returns raw `rv_5m`+`n_bars` (the n_bars<200 gate is applied in recipes).

**Files:** Modify `src/data/features.py` (after `dvol` ~line 353); Test `tests/test_data/test_new_accessors.py`.

Schema (from `src/data/schema.py`):
- `order_flow` (symbol,date): `taker_buy_ratio`, `net_taker_base`, `quote_volume`, `n_trades`
- `perp_basis` (symbol,date): `perp_close`, `spot_close`, `basis`
- `book_depth` (symbol,date): `bid_notional`, `ask_notional`, `depth_imbalance`
- `spread_estimate` (symbol,date): `cs_spread_bps`, `ar_spread_bps`
- `realized_vol` (symbol,date): `rv_5m`, `n_bars`
- `exchange_flow` (symbol,date): `flow_in_usd`, `flow_out_usd` (BTC/ETH only)

- [ ] **Step 1: Write the failing test** — `fs` fixture on `real_store` (2021-2024, 5 symbols); assert each accessor returns the documented columns, `perp_basis` a Series named `basis`, `exchange_flow("SOL")` an empty 2-col frame, and second call returns the cached object. If `real_store` does not exist, reuse the real-DB FeatureStore fixture name from `tests/conftest.py`.
- [ ] **Step 2: Run to verify it fails** — `uv run pytest tests/test_data/test_new_accessors.py -q -o addopts=""` -> `AttributeError: ... 'order_flow'`.
- [ ] **Step 3: Implement** the 6 accessors below in `src/data/features.py` (in `FeatureStore`, after `dvol`):

```python
    def order_flow(self, symbol: str) -> pd.DataFrame:
        """Daily taker order-flow (taker_buy_ratio, net_taker_base, quote_volume)."""
        key = f"order_flow_{symbol}"
        if key not in self._cache:
            df = self._store.query("order_flow", symbol=symbol, start=self._start, end=self._end)
            cols = ["taker_buy_ratio", "net_taker_base", "quote_volume"]
            self._cache[key] = df[cols] if not df.empty else pd.DataFrame(dtype=float, columns=cols)
        return self._cache[key]  # type: ignore[return-value]

    def perp_basis(self, symbol: str) -> pd.Series:
        """Daily perp-spot basis for *symbol* (column: basis)."""
        key = f"perp_basis_{symbol}"
        if key not in self._cache:
            df = self._store.query("perp_basis", symbol=symbol, start=self._start, end=self._end)
            self._cache[key] = df["basis"] if not df.empty else pd.Series(dtype=float, name="basis")
        return self._cache[key]  # type: ignore[return-value]

    def book_depth(self, symbol: str) -> pd.DataFrame:
        """Daily order-book depth (bid_notional, ask_notional, depth_imbalance). 2023-06+."""
        key = f"book_depth_{symbol}"
        if key not in self._cache:
            df = self._store.query("book_depth", symbol=symbol, start=self._start, end=self._end)
            cols = ["bid_notional", "ask_notional", "depth_imbalance"]
            self._cache[key] = df[cols] if not df.empty else pd.DataFrame(dtype=float, columns=cols)
        return self._cache[key]  # type: ignore[return-value]

    def spread_estimate(self, symbol: str) -> pd.DataFrame:
        """Daily effective-spread estimates in bps (cs_spread_bps, ar_spread_bps)."""
        key = f"spread_estimate_{symbol}"
        if key not in self._cache:
            df = self._store.query("spread_estimate", symbol=symbol, start=self._start, end=self._end)
            cols = ["cs_spread_bps", "ar_spread_bps"]
            self._cache[key] = df[cols] if not df.empty else pd.DataFrame(dtype=float, columns=cols)
        return self._cache[key]  # type: ignore[return-value]

    def realized_vol(self, symbol: str) -> pd.DataFrame:
        """Daily 5m realized vol (rv_5m annualized, n_bars). Raw — no n_bars gate here."""
        key = f"realized_vol_{symbol}"
        if key not in self._cache:
            df = self._store.query("realized_vol", symbol=symbol, start=self._start, end=self._end)
            cols = ["rv_5m", "n_bars"]
            self._cache[key] = df[cols] if not df.empty else pd.DataFrame(dtype=float, columns=cols)
        return self._cache[key]  # type: ignore[return-value]

    def exchange_flow(self, symbol: str) -> pd.DataFrame:
        """Daily on-chain exchange flows (flow_in_usd, flow_out_usd). BTC/ETH only."""
        key = f"exchange_flow_{symbol}"
        if key not in self._cache:
            df = self._store.query("exchange_flow", symbol=symbol, start=self._start, end=self._end)
            cols = ["flow_in_usd", "flow_out_usd"]
            self._cache[key] = df[cols] if not df.empty else pd.DataFrame(dtype=float, columns=cols)
        return self._cache[key]  # type: ignore[return-value]
```

- [ ] **Step 4: Run to verify it passes** -> PASS.
- [ ] **Step 5: Commit** — `git add src/data/features.py tests/test_data/test_new_accessors.py && git commit -m "feat(features): wire 6 symbol-table accessors"`

---

## Task A2: Market-wide FeatureStore accessors (2)

Mirror the existing market-wide accessor pattern (`commodity_prices`/`vix`: `self._store.query(table, start=..., end=...)` with **no** `symbol`). Return a date-indexed DataFrame.

**Files:** Modify `src/data/features.py` (after `exchange_flow`); Test append `TestMarketWideAccessors`.
Schema: `stablecoin_supply` (date PK): `usdt`,`usdc`,`total`; `crypto_macro` (date PK): `btc_mcap_usd`,`btc_dominance_proxy`,`eth_btc`.

- [ ] **Step 1: Write the failing test** — assert `fs.stablecoin_supply()` has `total`, `fs.crypto_macro()` has `btc_dominance_proxy`/`eth_btc`, both cached.
- [ ] **Step 2: Run to verify it fails** — `AttributeError`.
- [ ] **Step 3: Implement:**

```python
    def stablecoin_supply(self) -> pd.DataFrame:
        """Market-wide stablecoin circulating supply (usdt, usdc, total). Date-indexed."""
        key = "stablecoin_supply"
        if key not in self._cache:
            df = self._store.query("stablecoin_supply", start=self._start, end=self._end)
            cols = ["usdt", "usdc", "total"]
            self._cache[key] = df[cols] if not df.empty else pd.DataFrame(dtype=float, columns=cols)
        return self._cache[key]  # type: ignore[return-value]

    def crypto_macro(self) -> pd.DataFrame:
        """Market-wide crypto-macro conditioners (btc_mcap_usd, btc_dominance_proxy, eth_btc)."""
        key = "crypto_macro"
        if key not in self._cache:
            df = self._store.query("crypto_macro", start=self._start, end=self._end)
            cols = ["btc_mcap_usd", "btc_dominance_proxy", "eth_btc"]
            self._cache[key] = df[cols] if not df.empty else pd.DataFrame(dtype=float, columns=cols)
        return self._cache[key]  # type: ignore[return-value]
```

> **Verify** the no-`symbol` query signature against an existing market-wide accessor (`commodity_prices`/`credit_spread`/`vix`) and match it exactly.

- [ ] **Step 4: Run to verify it passes.**
- [ ] **Step 5: Commit** — `git add src/data/features.py tests/test_data/test_new_accessors.py && git commit -m "feat(features): wire 2 market-wide accessors (stablecoin_supply, crypto_macro)"`

---

## Task A3: Causal recipe primitives (`recipes.py`)

A `RecipeSpec` binds name -> theory-home book, kind (`ts`/`xs`), coverage class, and a causal `build(fs)->DataFrame`. Helpers compose existing causal primitives (`ts_standardize` applies `.shift(1)` internally).

**Files:** Create `src/signals/ml/feature_pool/__init__.py`, `recipes.py`; Test `tests/test_signals/test_feature_recipes.py`.

- [ ] **Step 1: Failing test** — `_FakeFS` with `_symbols`/`close(s)`/`crypto_macro()`; assert `per_symbol_ts` shape+columns, `panel_xs` row mean ~0, `broadcast_ts` identical across assets, `interaction(a,b)==a*b`, `RecipeSpec` frozen.
- [ ] **Step 2: Run -> fails** (`ModuleNotFoundError: ...recipes`).
- [ ] **Step 3: Implement:**

```python
# src/signals/ml/feature_pool/__init__.py
"""Phase-2 feature library. NOTE: library.py is added in Task A5; until then this file is
empty of re-exports (recipes imported directly). Task A5 adds the re-export."""
```

```python
# src/signals/ml/feature_pool/recipes.py
"""Causal recipe primitives. RecipeSpec binds name -> book/kind/coverage/build(fs). Builders
compose ts_standardize (applies .shift(1) internally) — NEVER full-sample fit, NEVER forward returns."""
from __future__ import annotations
from collections.abc import Callable
from dataclasses import dataclass
import pandas as pd
from src.signals.signal_processing import ts_standardize, xs_standardize


@dataclass(frozen=True)
class RecipeSpec:
    """book: 'tf'|'ct'|'fc'|'xbook'; kind: 'ts'|'xs'; coverage: a CoverageClass key;
    build: fs -> (dates x assets) causal panel, values ~[-3,3] or [-1,1]."""
    name: str
    book: str
    kind: str
    coverage: str
    build: Callable[[object], pd.DataFrame]


def per_symbol_ts(fs, fn: Callable[[object, str], pd.Series]) -> pd.DataFrame:
    """(dates x assets) panel from a per-symbol causal Series fn."""
    cols = {}
    for s in fs._symbols:
        out = fn(fs, s)
        cols[s] = out if isinstance(out, pd.Series) else pd.Series(dtype=float)
    return pd.DataFrame(cols)


def panel_xs(fs, fn: Callable[[object, str], pd.Series]) -> pd.DataFrame:
    """Per-symbol raw panel then cross-sectional z each date."""
    return xs_standardize(per_symbol_ts(fs, fn))


def broadcast_ts(fs, fn: Callable[[object], pd.Series]) -> pd.DataFrame:
    """Market-wide causal Series broadcast to every asset column."""
    s = fn(fs)
    return pd.DataFrame({sym: s for sym in fs._symbols})


def interaction(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """Elementwise product of two aligned panels."""
    return a * b


__all__ = ["RecipeSpec", "per_symbol_ts", "panel_xs", "broadcast_ts",
           "interaction", "ts_standardize", "xs_standardize"]
```

- [ ] **Step 4: Run -> passes.**
- [ ] **Step 5: Commit** — `git add src/signals/ml/feature_pool/__init__.py src/signals/ml/feature_pool/recipes.py tests/test_signals/test_feature_recipes.py && git commit -m "feat(ml): Phase-2 feature-recipe primitives (RecipeSpec + causal builders)"`

---

## Task A4: Coverage masks (`masks.py`)

**Files:** Create `src/signals/ml/feature_pool/masks.py`; Test starts `tests/test_signals/test_feature_library.py`.

- [ ] **Step 1: Failing test** — assert the 5 class keys in `CoverageClass.ALL`, and `coverage_mask(df).equals(df.notna())`.
- [ ] **Step 2: Run -> fails** (`ModuleNotFoundError: ...masks`).
- [ ] **Step 3: Implement:**

```python
# src/signals/ml/feature_pool/masks.py
"""Per-feature coverage classes + empirical availability mask. Classes are documented
availability; coverage_mask is the EMPIRICAL not-NaN frame. Neither imputes."""
from __future__ import annotations
import pandas as pd


class CoverageClass:
    FULL18 = "full18"
    BTC_ETH_ONLY = "btc_eth_only"
    ONCHAIN_12 = "onchain_12"
    BOOK_DEPTH_2023 = "book_depth_2023"
    MARKET_WIDE = "market_wide"
    ALL = ("full18", "btc_eth_only", "onchain_12", "book_depth_2023", "market_wide")


def coverage_mask(panel: pd.DataFrame) -> pd.DataFrame:
    """Boolean (dates x assets) frame of where the feature is empirically present."""
    return panel.notna()
```

- [ ] **Step 4: Run -> passes.**
- [ ] **Step 5: Commit** — `git add src/signals/ml/feature_pool/masks.py tests/test_signals/test_feature_library.py && git commit -m "feat(ml): Phase-2 feature coverage classes + empirical mask"`

