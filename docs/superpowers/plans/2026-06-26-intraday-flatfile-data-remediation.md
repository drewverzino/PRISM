# Intraday Flat-File Data Remediation — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Stand up an intraday (5m) Parquet+DuckDB data lake, refine it into the existing daily SQLite tables, backfill deep funding/OI and expand on-chain, then validate data quality across ALL feature sets — with zero changes to the signal/regime/portfolio/validation pipeline.

**Architecture:** Approach A from the spec. Raw 5m flat files (Binance global spot + futures) land in `data/lake/*.parquet`; DuckDB refines them into daily rows UPSERTed into `prism.db`; QC reconciles three spot sources. No backtesting tonight — pure data engineering + quality validation.

**Tech Stack:** Python 3.12, httpx (download), pyarrow (Parquet), duckdb (refine/query), sqlite3 (existing store), pytest (TDD).

**Scope note (2026-06-26, user directive):** Gating/re-validation (spec §10, Phase 4 backtest) is DEFERRED. Tonight = acquire + clean + validate. Do not fabricate/interpolate to fake density; document gaps honestly.

---

## File Structure

```
src/data/lake/
  __init__.py
  flatfile_client.py    # download + checksum + parse (ms/µs, no-header) -> Parquet
  refine.py             # DuckDB: 5m -> daily OHLCV/RV/funding/OI/LSR -> prism.db upsert
  qc.py                 # 3-way reconciliation + coverage/sparsity audit
  onchain_expand.py     # CoinMetrics 12-asset MVRV/AdrActCnt + BTC/ETH flows
  sources.py            # URL builders + per-symbol earliest-month tables + symbol maps
src/data/schema.py      # +realized_vol, +addr_active, +exchange_flow tables
src/config.py           # extend BINANCE_SYMBOL_MAP to 18; LAKE_DIR, base URLs, tags
src/cli.py              # data lake-backfill | lake-refine | lake-qc | onchain-expand | data-audit
pyproject.toml          # +duckdb
tests/data/lake/
  test_flatfile_client.py
  test_refine.py
  test_qc.py
scripts/
  run_overnight_backfill.py   # orchestrates full backfill+refine+audit, logs to logs/
docs/data_quality/
  YYYY-MM-DD-coverage-audit.md  # GENERATED report (before/after sparsity across all tables)
```

---

## Phase 0 — Foundations

### Task 0.1: Add duckdb dependency
**Files:** Modify `pyproject.toml`
- [ ] Add `"duckdb>=1.0"` to `[project].dependencies`.
- [ ] Run `uv pip install -e ".[dev]"`; verify `python -c "import duckdb; print(duckdb.__version__)"`.
- [ ] Commit.

### Task 0.2: Schema additions
**Files:** Modify `src/data/schema.py`
- [ ] Add to `ALL_TABLES`: `realized_vol`, `addr_active`, `exchange_flow`.
- [ ] Add DDL (composite PK symbol+date):
```sql
CREATE TABLE IF NOT EXISTS realized_vol (
    symbol TEXT NOT NULL, date TEXT NOT NULL,
    rv_5m REAL NOT NULL,           -- annualized realized vol from 5m returns
    n_bars INTEGER NOT NULL,        -- # 5m bars used that day (quality flag)
    source TEXT NOT NULL DEFAULT 'binance_global',
    PRIMARY KEY (symbol, date)
);
CREATE TABLE IF NOT EXISTS addr_active (
    symbol TEXT NOT NULL, date TEXT NOT NULL,
    active_addresses REAL NOT NULL,
    source TEXT NOT NULL DEFAULT 'coinmetrics',
    PRIMARY KEY (symbol, date)
);
CREATE TABLE IF NOT EXISTS exchange_flow (
    symbol TEXT NOT NULL, date TEXT NOT NULL,
    flow_in_usd REAL, flow_out_usd REAL,
    source TEXT NOT NULL DEFAULT 'coinmetrics',
    PRIMARY KEY (symbol, date)
);
```
- [ ] Add date indexes for the three.
- [ ] Test: `create_all_tables` on `:memory:` then assert the 3 tables exist. Commit.

### Task 0.3: Config extensions
**Files:** Modify `src/config.py`
- [ ] Extend `BINANCE_SYMBOL_MAP` to all 18 (`{SYM: SYM+"USDT"}`).
- [ ] Add: `LAKE_DIR = PROJECT_ROOT/"data"/"lake"`, `BINANCE_VISION_BASE = "https://data.binance.vision/data"`, `BINANCE_US_BASE = "https://data.binance.us/public_data"`, `BINANCE_S3_LIST = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"`.
- [ ] Commit.

---

## Phase 1 — Spot ingestion + refine (TDD on the footguns)

### Task 1.1: Timestamp unit detection (TDD)
**Files:** Create `src/data/lake/flatfile_client.py`; Test `tests/data/lake/test_flatfile_client.py`
- [ ] **Failing test:** `detect_ts_unit(1704067200000) == "ms"` and `detect_ts_unit(1735689600000000) == "us"`. Heuristic: epoch in ms for a 2017–2030 date has 13 digits; µs has 16. Implement: `return "us" if value >= 1e15 else "ms"`.
- [ ] Run → fail → implement → pass. Commit.

### Task 1.2: No-header 5m CSV parse (TDD)
- [ ] **Failing test:** feed a 2-row no-header CSV string (12 cols, ms timestamps) to `parse_klines_csv(bytes, kind="spot")`; assert returns DataFrame with columns `[open_time(datetime UTC), open, high, low, close, volume, quote_volume, trade_count, taker_buy_base]` and that a µs-timestamp row parses to the correct 2025 date (not year 56000).
- [ ] Implement: read with `header=None`, positional names, detect unit per-file from first `open_time`, convert to UTC datetime, coerce numerics.
- [ ] Run → pass. Commit.

### Task 1.3: Checksum verification (TDD)
- [ ] **Failing test:** `verify_checksum(data: bytes, checksum_line: str)` returns True when sha256 matches, False otherwise. (Checksum file format: `"<sha256>  <filename>"`.)
- [ ] Implement with `hashlib.sha256`. Run → pass. Commit.

### Task 1.4: Download + write Parquet (integration-lite)
- [ ] Implement `download_month(dataset, sym, interval, ym) -> bytes` (httpx, retry/backoff, raise on non-200), `fetch_checksum(...)`, `write_parquet(df, dataset, sym)` (partition by symbol+year under `LAKE_DIR`, ZSTD), `append_manifest(...)` (url, sha256, rows, ts_unit, bytes).
- [ ] Idempotency: skip (dataset,sym,ym) already in manifest with matching sha256.
- [ ] `@pytest.mark.integration` test: download BTCUSDT spot 5m 2024-01, verify checksum, parse, assert ~8928 rows (31×288) and date bounds in 2024-01. Commit.

### Task 1.5: sources.py — URL builders + earliest-month tables
**Files:** Create `src/data/lake/sources.py`
- [ ] Per-symbol earliest 5m month dicts for spot and futures (from spec §3, verified). URL builders for spot/perp klines, fundingRate, metrics (incl. the daily-metrics path + S3 `&marker=` pager).
- [ ] Helper `months_between(earliest, latest)` → list of `YYYY-MM`.
- [ ] Unit test the URL builders + month enumeration. Commit.

### Task 1.6: refine.py — spot 5m → daily OHLCV + realized vol (TDD)
**Files:** Create `src/data/lake/refine.py`; Test `tests/data/lake/test_refine.py`
- [ ] **Failing test (daily OHLCV):** given a small DuckDB relation of 5m bars spanning 2 UTC days, `refine_daily_ohlcv()` returns open=first, high=max, low=min, close=last, volume=sum per day.
- [ ] **Failing test (RV):** given 5m closes with known log-returns, `refine_realized_vol(window=1)` returns annualized `sqrt(sum(r^2)*365)` and correct `n_bars`.
- [ ] Implement with DuckDB SQL over the Parquet lake (`read_parquet`), `date_trunc('day', open_time)`, `first/last` via `arg_min/arg_max` on open_time, `sum(volume)`. RV: `ln(close/lag(close))` within day → `sum(r*r)` → annualize.
- [ ] Run → pass. Commit.

### Task 1.7: Upsert into prism.db
- [ ] Implement `upsert_daily(conn, table, df)` reusing the store's `INSERT … ON CONFLICT(symbol,date) DO UPDATE` pattern; set `source='binance_global'`.
- [ ] Refine writes: `ohlcv_spot` (refined daily) + `realized_vol`. Keep yfinance rows for symbols/dates not covered (do NOT delete; binance rows overwrite on conflict).
- [ ] Test on `:memory:` with a 3-row fixture. Commit.

### Task 1.8: Backfill all 18 spot (RUN — background)
- [ ] `scripts/run_overnight_backfill.py` step: backfill spot 5m for all 18 from earliest→latest into lake; then refine → ohlcv_spot + realized_vol. Log progress to `logs/overnight_backfill.log`.
- [ ] Run in background. Gate: per-symbol refined daily row count ≈ calendar days since listing; realized_vol populated.

---

## Phase 2 — Futures ingestion (funding + OI/metrics)

### Task 2.1: Funding parse + refine (TDD)
- [ ] **Failing test:** `parse_funding_csv` reads `calc_time(ms), funding_interval_hours, last_funding_rate` (no header); `refine_daily_funding` averages the ≤3 events per UTC day → daily rate (matches Gate/binance.py convention).
- [ ] Implement; upsert `funding_rate` source='binance_global'. Run → pass. Commit.

### Task 2.2: Metrics parse + refine (TDD)
- [ ] **Failing test:** `parse_metrics_csv` reads the 8-col metrics schema (no header); `refine_daily_oi` takes last `sum_open_interest_value` per day → `open_interest.oi`; `refine_daily_lsr` takes last `count_long_short_ratio` → `long_short_ratio.ratio`.
- [ ] Implement; handle the daily-zip-per-day layout + S3 `&marker=` pagination in sources.py. Commit.

### Task 2.3: Backfill all 18 funding + metrics (RUN — background)
- [ ] Backfill funding (monthly zips) + metrics (daily zips, paged) for all 18 → lake → refine → funding_rate / open_interest / long_short_ratio.
- [ ] Gate: AVAX/ADA funding now dense from 2020 (was 2025-10); OI earliest now 2021-12/2020-09 (was 2023-10).

---

## Phase 3 — On-chain expansion

### Task 3.1: onchain_expand.py (TDD-lite + live)
**Files:** Create `src/data/lake/onchain_expand.py`
- [ ] `CM_ONCHAIN_12 = [btc,eth,link,xrp,dot,doge,ltc,ada,bch,uni,icp,aave]`.
- [ ] Fetch `CapMVRVCur` (12 assets) → upsert `mvrv`+derive `nupl`; `AdrActCnt` (12) → `addr_active`; `FlowInExUSD`/`FlowOutExUSD` (btc,eth) → `exchange_flow`. Reuse the CoinMetrics paging in existing `coinmetrics.py`.
- [ ] NaN-degrade (never 0.0) for the 6 uncovered assets. Test: mock one asset response → correct upsert. Commit.
- [ ] RUN: expand on-chain; gate: mvrv now covers 12 assets (was 2).

---

## Phase 4 — "Go beyond": full-coverage sweep of remaining feature sets

For EACH currently-sparse/empty table, determine the best free source, fill it, OR document why it can't be filled. (Parallel research agents may probe sources; ingestion code lands here.)

### Task 4.1: Audit every table's current source fetcher
- [ ] For each table in `schema.ALL_TABLES`, identify its fetcher in `src/data/fetchers/` and current coverage. Produce a target list: {table → free source → max obtainable depth}.

### Task 4.2: Refresh/extend the free, fillable sets to max depth
- [ ] `fear_greed` (alternative.me) → full history from 2018-02; `google_trends` (pytrends) → max weekly; `dvol` (Deribit) → confirm BTC/ETH from 2021-03 complete; macro (`vix`,`dxy`,`tips_10y`,`recession_prob`,`commodity_prices`,`credit_spread`) → re-backfill to max via existing fetchers; `cme_basis` → max.
- [ ] Run each existing fetcher with the widest start; upsert. Log deltas.

### Task 4.3: Document the not-free-fillable sets honestly
- [ ] `leverage_ratio` (CoinGlass): check `COINGLASS_API_KEY`. If absent → document as "requires paid key, NOT filled". If present → backfill.
- [ ] `liquidations`: Binance has no flat files; Gate depth ~2023+. Document floor; fill via CoinGlass only if key present.
- [ ] `options_chain`: historical not free → document deferred (forward-snapshot job optional, not run tonight).
- [ ] `kraken_ohlcv`/`kraken_funding_rate`: Phase-2 venue; fill via existing `kraken_futures.py` if reachable, else document.

---

## Phase 5 — Data quality validation report (the deliverable)

### Task 5.1: qc.py — three-way reconciliation
- [ ] For 2022+ overlap, compare daily closes {binance_global, binance_us, yfinance} per symbol; flag |Δ|>50bps majors / 100bps alts. Output a reconciliation table.

### Task 5.2: qc.py — coverage/sparsity audit (before vs after)
- [ ] For every table: per-symbol first/last date, row count, % NaN (where applicable), gap count (>2 days), staleness vs today. Compare against the pre-backfill baseline snapshot (`prism.db.pre_lake_baseline`).
- [ ] `data-audit` CLI verb generates `docs/data_quality/YYYY-MM-DD-coverage-audit.md`.

### Task 5.3: Generate the report + integrity assertions
- [ ] Run full audit. Assert: no daily dates outside [2017,2027] (ms/µs bug guard); refined OHLC invariants (high≥max(o,c)≥min(o,c)≥low); monotonic gap-free date indexes within coverage.
- [ ] Write the report; summarize what is now dense, what remains sparse + why.

---

## Self-Review (run after writing)
- Spec coverage: §3 sources → Tasks 1.x/2.x; §4 architecture → file structure; §5 footguns → Tasks 1.1–1.3; §6 refine → 1.6/2.x; §7 QC → 5.1; §8 RV → 1.6/0.2; §9 on-chain → 3.1, options→4.3; §10 re-validation → DEFERRED per user; §11 risks → integrity asserts 5.3. Covered.
- Expansion directive ("all feature sets") → Phase 4.
- No fabrication rule → enforced in 4.3/5.x (document, don't synthesize).
