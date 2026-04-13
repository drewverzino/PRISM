# Alpha Machine: 5-Priority Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Increase PRISM's honest IS Sharpe from 1.04 toward the Fundamental Law ceiling (~2.3+) via breadth expansion (25 assets), new orthogonal signals (macro + on-chain), higher-frequency evaluation, and IC estimation stabilization.

**Architecture:** Five independent workstreams that can be executed in any order. Each increases either IC (signal quality), breadth (number of independent bets), or estimation stability (PBO). The pipeline, signal books, and portfolio constructor are already built to handle arbitrary universe sizes — the primary work is data backfill, signal wiring, and validation re-runs.

**Tech Stack:** Python 3.12, pandas, numpy, scipy, hmmlearn, yfinance, Gate.io API, FRED API, Kraken Futures API, SQLite (DataStore), pytest.

**Pre-S32 vs post-S32 baseline:** All numbers in this plan reference the honest causal IC pipeline (S32). Pre-S32 numbers were inflated by ~38% due to IC weight lookahead. Do NOT compare against pre-S32 results.

---

## File Structure Overview

| Priority | New Files | Modified Files |
|----------|-----------|---------------|
| P1: Universe | `src/data/fetchers/kraken.py` (Fetcher class) | `src/data/fetchers/__init__.py`, `src/data/backfill.py` |
| P2: Macro signals | — | `src/signals/books/tf.py` |
| P3: On-chain flows | `src/data/fetchers/glassnode.py`, `src/signals/components/exchange_flows.py` | `src/data/schema.py`, `src/data/fetchers/__init__.py`, signal book |
| P4: Daily CPCV | — | `src/validation/cpcv.py`, `src/portfolio/pipeline_v4.py` |
| P5: IC shrinkage | — | `src/portfolio/combiner.py` |

---

## Priority 1: Phase 2 Universe Expansion (25 Assets)

**Expected impact:** +58% breadth (sqrt(25/10) = 1.58x), theoretical Sharpe ceiling 1.48 -> 2.34

**Current status:** All symbol maps, venue routing, cost BPS, eligibility dates, portfolio constructor (adaptive LW window, granularity filter, div_mult) are DONE. The only gap is a proper Kraken Futures Fetcher class and data backfill.

### Task 1.1: Create KrakenFuturesFetcher class

**Files:**
- Create: `src/data/fetchers/kraken.py` (new Fetcher class wrapping existing helpers)
- Modify: `src/data/fetchers/__init__.py` (register in FETCHER_REGISTRY)
- Test: `tests/test_data/test_fetchers/test_kraken.py`

- [ ] **Step 1: Write the failing test**

```python
"""Tests for KrakenFuturesFetcher."""
import pytest
from src.data.fetchers.kraken import KrakenFuturesFetcher


class TestKrakenFuturesFetcher:
    def test_fetcher_has_required_tables(self):
        f = KrakenFuturesFetcher()
        assert "funding_rate" in f.tables
        assert "ohlcv_spot" in f.tables

    def test_fetcher_maps_symbols(self):
        f = KrakenFuturesFetcher()
        assert f._map_symbol("ATOM") == "PF_ATOMUSD"

    def test_fetcher_skips_unmapped_symbols(self):
        f = KrakenFuturesFetcher()
        result = f.fetch("UNKNOWN_SYMBOL", "2024-01-01", "2024-01-31")
        assert result == {}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_data/test_fetchers/test_kraken.py -v`
Expected: FAIL with ImportError

- [ ] **Step 3: Implement KrakenFuturesFetcher**

Create `src/data/fetchers/kraken.py` that:
- Inherits from `BaseFetcher` (check `src/data/fetchers/gate.py` for the pattern)
- `tables` property returns `["funding_rate", "ohlcv_spot"]`
- `_map_symbol()` uses `KRAKEN_SYMBOL_MAP` from `src/config.py`
- `fetch()` delegates to existing helper functions in `src/data/fetchers/kraken_futures.py`:
  - `fetch_funding_rates(symbol, start, end)` -> funding_rate table
  - `fetch_ohlcv(symbol, start, end)` -> ohlcv_spot table
- Returns `dict[str, pd.DataFrame]` matching DataStore schema

- [ ] **Step 4: Register in FETCHER_REGISTRY**

In `src/data/fetchers/__init__.py`, add:
```python
from src.data.fetchers.kraken import KrakenFuturesFetcher
FETCHER_REGISTRY["kraken"] = KrakenFuturesFetcher
```

- [ ] **Step 5: Run tests and verify they pass**

Run: `uv run pytest tests/test_data/test_fetchers/test_kraken.py -v`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add src/data/fetchers/kraken.py src/data/fetchers/__init__.py tests/test_data/test_fetchers/test_kraken.py
git commit -m "feat: add KrakenFuturesFetcher for Phase 2 universe data"
```

### Task 1.2: Backfill Phase 2 data

- [ ] **Step 1: Backfill OHLCV for all 25 assets via yfinance**

```bash
uv run python -m src data backfill --source yfinance --symbols BTC ETH SOL AVAX LINK XRP DOT DOGE LTC ADA ATOM FIL NEAR TRX UNI OP APT ARB SUI BCH AAVE ETC INJ RUNE ICP --start 2020-01-01 --end 2026-01-01
```

- [ ] **Step 2: Backfill Gate.io funding/OI for Phase 2 assets**

```bash
uv run python -m src data backfill --source gate_funding --symbols ATOM FIL NEAR TRX UNI OP APT ARB SUI BCH AAVE ETC INJ RUNE ICP --start 2022-01-01 --end 2026-01-01
```

- [ ] **Step 3: Backfill Kraken funding for Phase 2 assets**

```bash
uv run python -m src data backfill --source kraken --symbols ATOM FIL NEAR TRX UNI OP APT ARB SUI BCH AAVE ETC INJ RUNE ICP --start 2022-01-01 --end 2026-01-01
```

- [ ] **Step 4: Run data QC**

```bash
uv run python -m src data qc --symbols BTC ETH SOL AVAX LINK XRP DOT DOGE LTC ADA ATOM FIL NEAR TRX UNI OP APT ARB SUI BCH AAVE ETC INJ RUNE ICP
```

Verify: no gaps > 2 days for OHLCV, no gaps > 7 days for funding.

- [ ] **Step 5: Commit data QC results**

### Task 1.3: Run 25-asset pipeline and validate

- [ ] **Step 1: Run Tier 1 evaluation with 25 assets**

Update `DEFAULT_SYMBOLS` in config.py to include all 25 assets, or pass the full list via CLI. Run:
```bash
uv run python autoresearch/evaluate.py
```

Record: composite, per-book IC, pairwise correlation.

- [ ] **Step 2: Run Tier 3 evaluation (IS Sharpe, CPCV, PBO)**

```bash
uv run python autoresearch/evaluate_portfolio.py
```

Record: IS Sharpe, CPCV mean, PBO. Compare against 10-asset baseline (Sharpe 1.04).

- [ ] **Step 3: Run WFCV with 25 assets**

```bash
uv run python scripts/s32_walk_forward.py
```

- [ ] **Step 4: Document results and commit**

---

## Priority 2: Activate Copper/Gold + Credit Spread Signals

**Expected impact:** +IC from orthogonal macro information (3-6 month lead on crypto)

**Current status:** `FeatureStore.copper_gold_ratio()` and `FeatureStore.credit_spread()` are fully implemented. Fetchers exist (`CommoditiesFetcher`, `FredFetcher`). Schema tables defined. Just need to wire into a signal book and backfill data.

### Task 2.1: Backfill macro data

- [ ] **Step 1: Backfill commodity prices**

```bash
uv run python -m src data backfill --source commodities --start 2018-01-01 --end 2026-01-01
```

This fetches HG=F (copper) and GC=F (gold) via yfinance.

- [ ] **Step 2: Backfill credit spread**

```bash
uv run python -m src data backfill --source fred --start 2018-01-01 --end 2026-01-01
```

This fetches BAMLH0A0HYM2 (HY OAS) from FRED. Requires `FRED_API_KEY` in `.env`.

- [ ] **Step 3: Verify data availability**

```python
from src.data.store import DataStore
from src.config import DB_PATH
store = DataStore(DB_PATH)
print(len(store.query("commodity_prices", start="2018-01-01", end="2026-01-01")))
print(len(store.query("credit_spread", start="2018-01-01", end="2026-01-01")))
```

Both should have 1500+ daily observations (6+ years).

### Task 2.2: Wire macro signals into TF book

**Files:**
- Modify: `src/signals/books/tf.py` (add copper_gold and credit_spread as market-wide features)
- Test: `tests/test_signals/test_tfl.py` (add test for new signal components)

The TF book is the natural home for macro signals because they capture trend-level
information (risk-on/risk-off regime shifts) with multi-month lead times.

- [ ] **Step 1: Read current TF book structure**

Read `src/signals/books/tf.py` to understand the prior weights dict and how
market-wide signals (e.g., `btc_leadlag`, `vol_dispersion`) are added.

- [ ] **Step 2: Add copper_gold_ratio signal**

In `tf.py`'s `compute()` method, add after the existing market-wide signals:

```python
# Macro: copper/gold ratio momentum (market-wide, applied to all assets)
cg_ratio = fs.copper_gold_ratio()
if not cg_ratio.empty:
    for sym in symbols:
        signals[sym]["copper_gold"] = cg_ratio
```

Add to prior weights: `"copper_gold": 0.05` (start conservative — 5% weight).

- [ ] **Step 3: Add credit_spread signal**

```python
# Macro: HY credit spread (market-wide, risk-on/risk-off)
credit = fs.credit_spread()
if not credit.empty:
    for sym in symbols:
        signals[sym]["credit_spread"] = credit
```

Add to prior weights: `"credit_spread": 0.05`.

- [ ] **Step 4: Run Tier 1 to check IC impact**

```bash
uv run python autoresearch/evaluate.py
```

Check: TF IC should increase if macro signals add orthogonal information.
Check: `avg_pairwise_corr` should stay below 0.70 (orthogonality gate).

- [ ] **Step 5: Run tests**

```bash
uv run pytest tests/test_signals/test_tfl.py -v
```

- [ ] **Step 6: Commit**

```bash
git add src/signals/books/tf.py
git commit -m "feat: wire copper/gold ratio and credit spread into TF book"
```

---

## Priority 3: On-Chain Flow Signals (Exchange Net Flows)

**Expected impact:** +IC from less crowded alternative data

**Current status:** No infrastructure exists. Needs: data source selection, API integration, fetcher, schema, signal design.

**Note:** This priority requires a research/brainstorming phase before implementation.
The plan below outlines the infrastructure; the specific signal design should be
determined through IC analysis after the data is available.

### Task 3.1: Research data source

- [ ] **Step 1: Evaluate CryptoQuant vs Glassnode**

Check API access, pricing, and data availability for:
- Exchange net flow (BTC, ETH — inflow minus outflow, daily)
- Exchange reserves (total BTC/ETH held on exchanges)
- Whale transaction count (>$1M transfers)

CryptoQuant Hobbyist ($29/mo) or Glassnode Advanced ($29/mo) — pick one.
Requires: daily granularity, at least 3 years history, BTC+ETH minimum.

- [ ] **Step 2: Sign up and get API key**

Store in `.env` as `CRYPTOQUANT_API_KEY` or `GLASSNODE_API_KEY`.

### Task 3.2: Build fetcher and schema

**Files:**
- Create: `src/data/fetchers/glassnode.py` (or `cryptoquant.py`)
- Modify: `src/data/schema.py` (add `exchange_flows` table)
- Modify: `src/data/fetchers/__init__.py` (register)
- Test: `tests/test_data/test_fetchers/test_glassnode.py`

- [ ] **Step 1: Add schema table**

In `src/data/schema.py`, add:
```python
CREATE TABLE IF NOT EXISTS exchange_flows (
    date    TEXT    NOT NULL,
    symbol  TEXT    NOT NULL,
    net_flow REAL   NOT NULL,
    reserves REAL,
    source  TEXT    NOT NULL DEFAULT 'glassnode',
    PRIMARY KEY (date, symbol)
);
```

- [ ] **Step 2: Implement fetcher class**

Follow the `GateFetcher` pattern. Implement `fetch(symbol, start, end)` that
returns `{"exchange_flows": pd.DataFrame}`.

- [ ] **Step 3: Add FeatureStore accessor**

In `src/data/features.py`, add:
```python
def exchange_net_flow(self, symbol: str) -> pd.Series:
    """Daily exchange net flow for *symbol* (BTC/ETH only)."""
```

- [ ] **Step 4: Design signal and wire into CT book**

Exchange net flows are contrarian signals (large outflows = accumulation = bullish).
Wire as a component in the CT book with conservative prior weight (0.05).

- [ ] **Step 5: Test, evaluate IC, commit**

---

## Priority 4: Daily Rebalance Cadence for CPCV

**Expected impact:** +5x breadth from daily evaluation (252 vs 52 observations/year)

**Current status:** Pipeline already runs daily internally. CPCV consumes weekly
aggregated returns. The weekly bucketing is done in `pipeline_v4.py` lines 1018-1045.
CPCV in `cpcv.py` has no strict weekly requirement — just needs annualization and
embargo/purge scaling.

### Task 4.1: Add daily CPCV support

**Files:**
- Modify: `src/validation/cpcv.py` (add `periods_per_year` parameter)
- Modify: `src/portfolio/pipeline_v4.py` (expose daily returns in PipelineResult — already done)
- Test: `tests/test_validation/test_cpcv.py`

- [ ] **Step 1: Write failing test for daily CPCV**

```python
def test_cpcv_daily_returns():
    """CPCV should work with daily returns and correct annualization."""
    rng = np.random.default_rng(42)
    # ~750 daily observations (3 years)
    daily_rets = pd.Series(rng.normal(0.001, 0.015, 750))
    result = run_cpcv(daily_rets, periods_per_year=252.0, purge=5, embargo=10)
    assert len(result["path_sharpes"]) == 15
    assert result["pct_positive"] >= 0.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_validation/test_cpcv.py::test_cpcv_daily_returns -v`
Expected: FAIL (run_cpcv doesn't accept periods_per_year)

- [ ] **Step 3: Add periods_per_year parameter to run_cpcv**

In `src/validation/cpcv.py`, modify `run_cpcv()` signature:

```python
def run_cpcv(
    weekly_returns: pd.Series,  # rename to `returns` in docstring
    n_groups: int = 6,
    k_test: int = 2,
    purge: int = 1,
    embargo: int = 2,
    cost_per_period: float = 0.0,
    periods_per_year: float = 52.0,  # NEW: 52 for weekly, 252 for daily
) -> dict:
```

Pass `periods_per_year` through to `_annualized_sharpe()`.

- [ ] **Step 4: Run tests**

```bash
uv run pytest tests/test_validation/test_cpcv.py -v
```

All existing tests must still pass (they use default periods_per_year=52.0).

- [ ] **Step 5: Commit**

```bash
git add src/validation/cpcv.py tests/test_validation/test_cpcv.py
git commit -m "feat: add periods_per_year param to CPCV for daily return support"
```

### Task 4.2: Run daily CPCV evaluation

- [ ] **Step 1: Create evaluation script**

Create `scripts/s33_daily_cpcv.py` that:
1. Runs `run_v4_pipeline` with `enable_daily_mode=True`
2. Extracts `result.daily_returns`
3. Calls `run_cpcv(daily_returns, periods_per_year=252.0, purge=5, embargo=10)`
4. Compares daily CPCV results vs weekly CPCV results

- [ ] **Step 2: Run and record results**

```bash
uv run python scripts/s33_daily_cpcv.py
```

Compare: daily CPCV Sharpe (annualized at 252) vs weekly CPCV Sharpe (at 52).
The daily version should have more observations per path, reducing noise.

- [ ] **Step 3: Document and commit**

---

## Priority 5: James-Stein IC Shrinkage

**Expected impact:** Stabilize IC estimates -> better PBO (currently 0.500)

**Current status:** `_james_stein_shrink()` exists in `src/signals/ic_weighting.py`
with constants `LAMBDA_CROSS=0.20`, `FLOOR_DELTA=0.05`. Used for within-book feature
weighting and cross-book weighting. NOT applied to the expanding-window IC in
`compute_rolling_book_ic_weights()`.

### Task 5.1: Add shrinkage to rolling IC weights

**Files:**
- Modify: `src/portfolio/combiner.py` (`compute_rolling_book_ic_weights`)
- Test: `tests/test_portfolio/test_combiner_v4.py`

- [ ] **Step 1: Write failing test**

```python
def test_rolling_ic_with_shrinkage():
    """Shrinkage should pull extreme IC values toward the cross-book mean."""
    from src.portfolio.combiner import compute_rolling_book_ic_weights
    # Create synthetic book scores with one book having much higher IC
    # After shrinkage, the gap between books should narrow
    book_scores = _make_synthetic_books(n_dates=500, n_assets=5)
    returns = _make_synthetic_returns(n_dates=500, n_assets=5)

    # Without shrinkage
    ic_no_shrink = compute_rolling_book_ic_weights(
        book_scores, returns, shrinkage_lambda=0.0,
    )
    # With shrinkage
    ic_shrink = compute_rolling_book_ic_weights(
        book_scores, returns, shrinkage_lambda=0.30,
    )

    # Shrinkage should reduce the spread between book IC weights
    # (pull toward uniform 1/3 per book)
    spread_no = _compute_ic_spread(ic_no_shrink)
    spread_yes = _compute_ic_spread(ic_shrink)
    assert spread_yes < spread_no
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_portfolio/test_combiner_v4.py::test_rolling_ic_with_shrinkage -v`
Expected: FAIL (shrinkage_lambda not accepted)

- [ ] **Step 3: Add shrinkage_lambda to compute_rolling_book_ic_weights**

In `src/portfolio/combiner.py`, modify `compute_rolling_book_ic_weights()`:

```python
def compute_rolling_book_ic_weights(
    book_scores: dict[str, pd.DataFrame],
    returns_panel: pd.DataFrame,
    lookback: int | None = None,
    refit_freq: int = 21,
    ic_horizon: int = 7,
    min_obs: int = 90,
    shrinkage_lambda: float = 0.20,  # NEW: JS shrinkage toward uniform
) -> dict[str, pd.DataFrame]:
```

At each refit date, after computing per-book IC values:
```python
# Apply James-Stein shrinkage: pull IC weights toward uniform 1/n_books
if shrinkage_lambda > 0:
    n_books = len(book_scores)
    uniform = 1.0 / n_books
    for sym in symbols:
        raw_weights = {b: max(0, ic_at_refit[b].get(sym, 0)) for b in books}
        total = sum(raw_weights.values())
        if total > 1e-10:
            normed = {b: w / total for b, w in raw_weights.items()}
            shrunk = {b: (1 - shrinkage_lambda) * normed[b] + shrinkage_lambda * uniform
                     for b in books}
            # Write back
            for b in books:
                ic_at_refit[b][sym] = shrunk[b]
```

- [ ] **Step 4: Thread shrinkage_lambda through pipeline_v4**

Add `ic_shrinkage_lambda: float = 0.20` to `run_v4_pipeline()` and pass through
to `compute_rolling_book_ic_weights(shrinkage_lambda=ic_shrinkage_lambda)`.

- [ ] **Step 5: Run tests**

```bash
uv run pytest tests/test_portfolio/test_combiner_v4.py -v
uv run pytest tests/test_portfolio/test_pipeline_v4.py -v
```

- [ ] **Step 6: Run Tier 3 with shrinkage**

```bash
uv run python autoresearch/evaluate_portfolio.py
```

Record: IS Sharpe, CPCV mean, PBO. PBO should improve (more stable IC routing).

- [ ] **Step 7: Commit**

```bash
git add src/portfolio/combiner.py src/portfolio/pipeline_v4.py tests/
git commit -m "feat: add James-Stein shrinkage to rolling IC weights"
```

---

## Verification (end-to-end after all priorities)

After implementing all 5 priorities, run the full validation suite:

1. **Full test suite**: `uv run pytest tests/ -q` — all tests pass
2. **Tier 1**: `uv run python autoresearch/evaluate.py` — composite should increase
3. **Tier 3**: `uv run python autoresearch/evaluate_portfolio.py` — IS Sharpe, CPCV, PBO
4. **WFCV**: `uv run python scripts/s32_walk_forward.py` — 3/3 positive, mean > current 1.17
5. **Weekly golden test**: `uv run pytest tests/test_portfolio/test_pipeline_v4.py -v` — unchanged

Compare final numbers against S32 causal baseline:

| Metric | S32 Baseline (10 assets) | Target |
|--------|------------------------|--------|
| IS Sharpe | 1.04 | > 1.5 |
| CPCV mean | 1.10 | > 1.3 |
| PBO | 0.500 | < 0.40 |
| WFCV mean | 1.17 | > 1.5 |

---

## Priority Ordering and Dependencies

```
P5 (IC shrinkage) ──────────────── no dependencies, do first
P2 (macro signals) ─────────────── needs data backfill only
P4 (daily CPCV) ─────────────────── no dependencies
P1 (universe expansion) ─────────── needs Kraken fetcher + backfill
P3 (on-chain flows) ─────────────── needs API signup + research
```

**Recommended execution order:** P5 -> P2 -> P4 -> P1 -> P3

P5 is fastest (pure code change, no data needed) and directly targets PBO.
P2 is quick (data + wiring, infrastructure exists).
P4 is a validation improvement (no signal changes).
P1 requires data backfill (potentially slow, API rate limits).
P3 requires research and external API signup.
