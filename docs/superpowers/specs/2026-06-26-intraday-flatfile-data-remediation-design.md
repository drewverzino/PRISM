# Intraday Flat-File Data Remediation — Design Spec

**Date:** 2026-06-26
**Branch context:** `master`
**Status:** Approved design, pending implementation plan
**Author:** Drew Verzino + Claude (brainstorming session)
**Relationship to other specs:** This is the **"Spec #2" data foundation** deferred
by `2026-06-26-causal-per-book-ml-design.md` (which explicitly scoped out "no new
data sources" and "no intraday data"). The nested walk-forward harness built in
Spec #1 is the **measurement instrument** that will quantify the effect of the
data swap defined here.

---

## 1. Motivation

The current data layer has three structural defects, all verified against
`data/prism.db` on 2026-06-26 (not asserted from memory):

1. **Everything is daily.** `ohlcv_spot` is daily yfinance bars. There is no
   intraday tier at all. This is the root cause of the statistical-power problem
   CLAUDE.md repeatedly flags (~208 weekly observations; minimum detectable
   annualized Sharpe ≈ 1.0). It also forces the vol estimator to be
   close-to-close-adjacent (Parkinson on daily OHLC).

2. **The derivatives stack is shallow and broken on core assets.**
   - `open_interest`, `liquidations`, `long_short_ratio`: **every symbol starts
     2023-10-11** (~2.7 yr, 977 daily obs).
   - `funding_rate` (Gate.io): majors OK from 2019–20, but **AVAX (a Phase-1 core
     asset) starts 2025-10-04 (182 obs)** and **ADA starts 2025-10-04 (252 obs)**.
   - `leverage_ratio`, `kraken_ohlcv`, `kraken_funding_rate`, `options_chain`:
     **0 rows** (never populated).

3. **On-chain is BTC/ETH-only.** `mvrv`/`nupl` cover only BTC and ETH, despite
   free CoinMetrics community coverage for 12 of the 18 assets.

The remediation: ingest **intraday (5-minute) flat files** from publicly
available exchange archives to (a) rebuild clean daily bars on a consistent UTC
clock, (b) compute a principled **realized-variance** vol estimator, and (c)
backfill deep **funding** and **open-interest** history — without changing the
weekly forecast horizon or any signal/regime/portfolio/validation logic.

### Scope decisions locked with the user (2026-06-26 brainstorming)
- **Ambition:** *Fix data, keep weekly architecture.* This is a data-quality
  remediation, not a strategy redesign. Friday-weekly rebalance and the
  3-book/regime architecture are untouched.
- **Granularity:** **5-minute bars** (canonical realized-volatility sampling
  frequency; downsamples cleanly to 15m/1h/daily — dominates coarser choices).
- **Universe:** the **18 active assets** (`config.DEFAULT_SYMBOLS`).
- **Breadth:** Binance-solvable gaps (OHLCV/funding/OI) **plus** an on-chain
  expansion; options investigated and **deferred** (see §9).
- **Spot source:** **Binance global primary, Binance.US as QC** (see §3.1).

---

## 2. Goals / Non-Goals

### Goals
- Stand up an **intraday Parquet lake** (raw 5m klines, 8h funding events, 5m
  OI/L-S metrics) as the new source-of-truth, queried with **DuckDB**.
- **Refine** the lake into the *existing* daily SQLite tables so the entire
  downstream pipeline (signals → regime → portfolio → validation) consumes
  better/deeper daily data **with zero code changes**.
- Add a **realized-variance** daily vol estimator from 5m returns, gated behind a
  flag (it changes the backtest; see §8, §10).
- Backfill **funding** to 2020-01 (majors) and **OI/metrics** to 2021-12 (alts) /
  2020-09 (BTC), fixing the AVAX/ADA funding holes and the 2023-10 OI floor.
- Expand on-chain to the **12-asset free CoinMetrics cohort** as a partial-universe
  overlay.
- Provide a **three-way QC** reconciliation (Binance global vs Binance.US vs
  yfinance) for data integrity.

### Non-Goals (explicitly out of scope)
- **No forecast-horizon change.** Weekly Friday rebalance stays. No intraday
  trading, no intraday signals. The lake is intraday; the *strategy clock* stays
  daily-sampled-weekly.
- **No regime template-weight changes** (CLAUDE.md Rule 6, `SCALAR_MATRIX` locked).
- **No combiner / conviction / vol-target / risk logic changes** beyond the
  flag-gated realized-vol swap.
- **No historical options backfill.** Free historical options skew/IV is not
  obtainable (§9); deferred to an explicit paid-budget decision.
- **No liquidation flat-file ingestion** — confirmed they do not exist (§3).
- **No DuckDB-native migration of `prism.db`.** Rejected as Approach B (§4).
- **No on-chain signals applied panel-wide.** On-chain is a 12-of-18 overlay only.

---

## 3. Verified availability map

All entries below were probed live on 2026-06-26 via curl against the public CDNs
and APIs (HTTP 200 + file sizes + S3 XML listings observed; unzipped CSVs
inspected). Nothing here is from training memory.

### 3.1 Spot OHLCV — Binance global primary, Binance.US as QC

| Source | Path | Coverage |
|---|---|---|
| **Binance global** (primary) | `https://data.binance.vision/data/spot/monthly/klines/{PAIR}/5m/{PAIR}-5m-{YYYY-MM}.zip` | All 18 USDT pairs; BTC/ETH 2017-08, common floor 2021-05 (ICP); `.CHECKSUM` sidecars present; US-IP reachable (flat-file CDN is **not** geo-blocked, unlike the Futures REST API) |
| **Binance.US** (QC only) | `https://data.binance.us/public_data/spot/monthly/klines/{PAIR}/5m/{PAIR}-5m-{YYYY-MM}.zip` | klines + trades + aggTrades; **shallow for alts** (AVAX 2022-01, ICP 2023-01, **INJ absent through 2024**) |

**Decision:** Binance global is the **primary** spot source — it is fully mapped,
covers all 18 to ≥ 2021-05, and is **venue-consistent** with the funding/OI we
pull from the same provider. Binance.US is **not** suitable as primary (it would
re-create the alt-sparsity this effort exists to fix and drops INJ entirely), so
it is demoted to a **US-provenance QC cross-check** on the 2022+ overlap window.

Per-symbol earliest 5m month (Binance global spot), for the backfill planner:
```
BTC 2017-08  ETH 2017-08  LTC 2017-12  ADA 2018-04  XRP 2018-05  LINK 2019-01
DOGE 2019-07 BCH 2019-11  SOL 2020-08  DOT 2020-08  AVAX 2020-09 RUNE 2020-09
UNI 2020-09  NEAR 2020-10 AAVE 2020-10 FIL 2020-10  INJ 2020-10  ICP 2021-05
```
(All 18 have Binance **global** spot 5m; INJ's "absence" is specific to Binance.US.)

### 3.2 Funding + OI/metrics + perp klines — Binance global futures (proxy)

| Dataset | Path | Depth | Notes |
|---|---|---|---|
| **Funding (8h)** | `…/futures/um/monthly/fundingRate/{SYM}/{SYM}-fundingRate-{YYYY-MM}.zip` | 7 majors **2020-01**; DOGE 2020-07, DOT 2020-08, SOL/AVAX/UNI/RUNE 2020-09, NEAR/AAVE/FIL 2020-10, ICP 2021-05, INJ 2022-08 | CSV: `calc_time(ms), funding_interval_hours, last_funding_rate`. 8h cadence (verify the interval column per symbol — some periods moved to 4h) |
| **OI + L/S (5m)** | `…/futures/um/daily/metrics/{SYM}/{SYM}-metrics-{YYYY-MM-DD}.zip` | BTC **2020-09**, alts **2021-12**, INJ 2022-08 | CSV: `create_time, symbol, sum_open_interest, sum_open_interest_value, count_toptrader_long_short_ratio, sum_toptrader_long_short_ratio, count_long_short_ratio, sum_taker_long_short_vol_ratio`. **Daily** zips (must page S3 with `&marker=` to enumerate). |
| **Perp klines (5m)** | `…/futures/um/monthly/klines/{SYM}/5m/…` | all 18, 2020-01→2022-08 | Optional — for perp-vs-spot basis / perp realized vol |

**Provenance rule:** all futures data is tagged `source='binance_global'` and
treated as a **proxy** for the strategy's actual venues (Coinbase CFM / Kraken
Futures), exactly as OKX/Gate funding is already a proxy in the spec. CFM nano
perps are a new product (CLAUDE.md Rule 10) — Binance funding is a documented
substitute, never represented as the live tradable cost.

### 3.3 Confirmed NOT available
- **Liquidation flat files:** do not exist on Binance (no `liquidationSnapshot`
  prefix; 404 confirmed). Keep CoinGlass/Gate for the CTL liquidation-cascade
  component.
- **Historical options skew/IV (free):** not feasible — `get_instruments?expired=true`
  returns only the latest expiry batch; expired-instrument endpoints return price
  but no IV/greeks (matches the project's own `deribit_options.py` docstring).
  See §9.

### 3.4 On-chain — CoinMetrics community (partial universe)
- **Free, all 18:** `ReferenceRateUSD` (price), `CapMrktEstUSD` (est. market cap).
- **Free, 12-asset cohort** (NOT sol/avax/near/rune/fil/inj): `AdrActCnt`,
  `AdrBalCnt`, `TxCnt`, `TxTfrCnt`, `CapMVRVCur` (MVRV — currently used only for
  BTC/ETH), `CapMrktCurUSD`, `SplyCur`, `ROI30d/1yr`, issuance.
- **Free, BTC/ETH only:** exchange flows `FlowInExUSD`/`FlowOutExUSD`.
- **PRO-only (paywalled):** `CapRealUSD` (realized cap), `TxTfrValAdjUSD`,
  `NVTAdj`, `SOPR`, `FeeTotUSD`, active-supply, realized vol.

---

## 4. Architecture — Approach A (Parquet lake + DuckDB refine → existing SQLite)

The lake is **new and additive**; the existing pipeline is untouched.

```
data/lake/                              # NEW — raw intraday, DuckDB-queried, Parquet
  spot_klines_5m/   symbol=BTC/year=2024/part.parquet     (Hive-partitioned)
  perp_funding/     symbol=BTC/part.parquet               (8h events)
  perp_metrics_5m/  symbol=BTC/year=2024/part.parquet     (OI + L/S, 5m)
  qc_us_klines_5m/  symbol=BTC/year=2024/part.parquet     (Binance.US overlap, QC)
  _manifest.parquet                                        # ingestion ledger
data/prism.db                           # EXISTING — daily tables, consumed unchanged
  + NEW table: realized_vol(symbol, date, rv_5m, source)  # additive
```

### New package `src/data/lake/`
- **`flatfile_client.py`** — downloads monthly/daily zips from `data.binance.vision`
  (and `data.binance.us` for QC). Responsibilities: HTTP with retry/backoff,
  **`.CHECKSUM` SHA256 verification**, zip→CSV parse with the **no-header 12-col
  spot schema** and the **ms/µs timestamp auto-detection** (§5), write validated
  Parquet partitions, append to `_manifest.parquet`. Idempotent (skip months
  already in manifest with matching checksum).
- **`refine.py`** — **DuckDB SQL** transforms the lake into daily rows and UPSERTs
  into `prism.db`:
  - 5m spot → daily OHLCV (`ohlcv_spot`, `source='binance_global'`).
  - 5m spot log-returns → daily **realized variance** → `realized_vol`.
  - 8h funding → daily mean funding (`funding_rate`, `source='binance_global'`),
    matching the existing Gate.io daily convention (`binance.py` already does this
    aggregation — reuse the convention).
  - 5m metrics → daily OI (`open_interest`) + daily L/S (`long_short_ratio`),
    `source='binance_global'`.
- **`qc.py`** — three-way daily-close reconciliation (global vs Binance.US vs
  existing yfinance), gap detection (reuse `src/data/integrity.py` thresholds:
  flag gaps > 2 days, exclude not interpolate), staleness checks, and a divergence
  report (flag |Δclose| beyond a basis tolerance, default 50 bps for majors).
- **`onchain_expand.py`** — extend the CoinMetrics fetcher to the 12-asset cohort
  for `CapMVRVCur` + `AdrActCnt` (and BTC/ETH `FlowInExUSD`/`FlowOutExUSD`),
  writing to `mvrv` (expanded) + new `addr_active` / `exchange_flow` tables.

### Orchestration / config
- CLI verbs under `python -m src data`: `lake-backfill`, `lake-refine`,
  `lake-qc`, `onchain-expand`.
- `pyproject.toml`: add `duckdb>=1.0`.
- `config.py`: extend `BINANCE_SYMBOL_MAP` to all 18; add `LAKE_DIR`,
  `BINANCE_VISION_BASE`, `BINANCE_US_BASE`, provenance tag constants.
- `schema.py`: add `realized_vol`, `addr_active`, `exchange_flow` tables
  (idempotent `CREATE TABLE IF NOT EXISTS`); add to `ALL_TABLES`.

### Rejected alternatives
- **Approach B — DuckDB-native store** (replace `prism.db`): rejected. Blast
  radius spans `store.py` (435 lines) + `portfolio_db`/`signal_db`/`regime_db` +
  dashboard + paper_trading. Contradicts "keep architecture."
- **Approach C — FeatureStore reads Parquet directly:** rejected. Creates a
  split-brain feature layer (some data SQLite, some Parquet) and touches the
  feature-loading hot path. Approach A keeps the change contained to ingestion.

---

## 5. Ingestion footguns (caught by the probe — must be handled)

1. **No header row.** Binance 5m spot CSVs have **no header**, even in
   2024/2025 files. Loader assumes the fixed 12-column positional schema:
   `[open_time, open, high, low, close, volume, close_time, quote_volume,
   trade_count, taker_buy_base, taker_buy_quote, ignore]`.
2. **Timestamp unit switch (ms → µs).** `open_time`/`close_time` are
   **milliseconds before ~Jan 2025, microseconds after**. The loader **must
   detect the unit per file** (digit-count or magnitude heuristic) or 2025+ data
   parses to year ~56000. This is the single highest ingestion risk.
3. **Checksum verification.** Every file has a `.CHECKSUM` SHA256 sidecar — verify
   before accepting (data-integrity discipline; CLAUDE.md "fail fast on critical
   data quality issues").
4. **Metrics listing pagination.** The `metrics` tree is daily zips (1000s of
   keys); S3 listing truncates at 1000 — page with `&marker=` to enumerate fully.
5. **Funding interval column.** Don't assume 8h universally — read
   `funding_interval_hours` per symbol/period.

---

## 6. Refine logic (DuckDB SQL)

All aggregations are **causal by construction** (a daily bar at date D uses only
5m bars within D, UTC). Key derivations:

- **Daily OHLCV:** `open` = first 5m open of the UTC day, `high`/`low` = max/min,
  `close` = last 5m close, `volume` = sum.
- **Realized variance (daily):** `rv = Σ r_i²` over the day's 5m log returns
  `r_i = ln(close_i / close_{i-1})`; annualized realized vol
  `σ_RV = sqrt(mean(rv, window=21) × 365)` (365-day crypto clock, matching the
  existing Parkinson annualization convention in `features.py:535`). Stored daily,
  consumed by a new `FeatureStore.realized_vol()` (§8).
- **Daily funding:** mean of the (≤3) 8h funding events in the UTC day — identical
  convention to `binance.py` and the Gate.io fetcher, so the `funding_rate` table
  stays homogeneous across sources.
- **Daily OI:** last `sum_open_interest_value` (USD notional) of the day → existing
  `open_interest.oi`. Daily L/S: last `count_long_short_ratio` of the day →
  `long_short_ratio.ratio`.

Upserts use the existing composite-PK `INSERT … ON CONFLICT` pattern in
`store.py` so a re-run is idempotent and `source` is overwritten to
`binance_global` for refined rows.

---

## 7. Data integrity & QC (where Binance.US earns its place)

- **Three-way daily-close reconciliation:** for the overlap window (2022+ for
  alts, where Binance.US exists), compare daily closes across
  {binance_global, binance_us, yfinance}. Emit a QC report flagging any symbol-day
  with cross-source divergence beyond tolerance. This validates the global data
  against a US-regulated venue and against the incumbent yfinance series.
- **Gap policy:** reuse `integrity.py` — flag gaps > 2 days, **exclude (do not
  interpolate)**, never forward-fill beyond the existing 5-day rule.
- **Coverage assertion:** refine fails fast if a symbol's refined daily series has
  unexpected holes vs. its manifest month count.

---

## 8. Realized-vol feature integration (the one feature change)

- Add `FeatureStore.realized_vol(symbol, window=21)` reading the `realized_vol`
  table; keep `parkinson_vol()` as the fallback and the QC cross-check.
- The portfolio **constructor** uses Parkinson today. Switching the vol-target
  denominator to RV **changes the backtest**, so it is **gated behind a config
  flag** (`vol_estimator: "parkinson" | "realized"`, default `"parkinson"` until
  re-validation in §10 approves the swap). No silent change.
- Acceptance for the swap: RV must improve out-of-sample risk-targeting accuracy
  (realized portfolio vol closer to the 15% target) **without** degrading the
  walk-forward Sharpe distribution beyond noise.

---

## 9. Options & on-chain decisions

- **Options — DEFER.** Free historical skew/IV is not obtainable (§3.3). DVOL is
  already ingested. Pursuing options means a **paid** dependency (Laevitas
  ~$99/mo). Given the marginal post-remediation edge (IS Sharpe ~0.85, bootstrap
  lower and DSR already failing), adding a paid options dependency before the
  existing edge is firmed up is **not justified now**. Recorded as an explicit
  future budget decision, not a free-data assumption.
- **On-chain — EXPAND, as a 12-asset overlay.** Add (causal, `.shift(1)`,
  sampled at Friday):
  1. `CapMVRVCur` expanded from BTC/ETH to the **12 free assets** (we are
     under-using existing free coverage at zero cost).
  2. `AdrActCnt` (active addresses) — network-demand proxy, deep history.
  3. BTC/ETH `FlowInExUSD`/`FlowOutExUSD` (exchange flows) — novel vs current
     stack; flag CoinMetrics revision risk.
  - **Constraint:** on-chain is usable on **at most 12 of 18** assets (never
    sol/avax/near/rune/fil/inj). It is an *overlay*, not a panel-wide book input.
    Any on-chain signal must NaN-degrade gracefully on the 6 uncovered assets
    (never substitute 0.0). Each new feature passes the `|r|>0.70` IC-correlation
    orthogonality gate before adoption.

---

## 10. Mandatory re-validation plan (the non-negotiable part)

Swapping the price source (yfinance → Binance global) and adding ~3 years of
funding/OI history **changes every signal value and therefore the backtest**. The
current post-remediation edge **will move, possibly down**. This is treated as a
versioned, re-validated change — not a neutral cleanup.

1. **Freeze the baseline.** Snapshot the current yfinance-based `prism.db` (e.g.
   `prism.db.pre_lake_baseline`) — same discipline as the existing
   `.pre_ws0_backup`.
2. **Before/after comparison.** Run the full validation battery (CPCV, PBO,
   bootstrap CI, regime-stability, and the Spec #1 nested walk-forward) on **both**
   the baseline and the lake-refined data. Report deltas, not just new numbers.
3. **DSR trial-budget care.** Currently ~147 trials, ceiling ~300. The data swap
   itself is one configuration; each new feature (realized vol, each on-chain
   metric) spends budget. Adopt features deliberately; log every trial.
4. **Causal universe discipline.** The 2026-06-24 audit fixed a universe-selection
   lookahead. Deeper history must **not** reintroduce it — point-in-time IC
   curation stays causal; no end-of-sample IC.
5. **No performance claims** until walk-forward OOS confirms. Per CLAUDE.md Rule 4,
   every metric reported with full context (period, n, IS/OOS, costs, benchmark).

**Go/no-go:** the lake-refined data is adopted as the new default **only if** the
walk-forward OOS Sharpe distribution is statistically indistinguishable from or
better than the baseline, with no new lookahead introduced. If it degrades, we
investigate the cause (likely a data-alignment or convention bug) rather than
reverting blindly.

---

## 11. Risks & mitigations

| Risk | Mitigation |
|---|---|
| ms/µs timestamp bug silently corrupts 2025+ bars | Per-file unit detection + a refine assertion that all daily dates fall in [2017, 2027] |
| Global-vs-execution-venue basis misleads signals | Tag all futures data `binance_global` proxy; QC vs Binance.US; never represent as live cost |
| Data swap inflates/deflates Sharpe via a bug | Frozen baseline + before/after walk-forward; investigate deltas before adopting |
| On-chain 12-vs-18 asymmetry leaks into panel signals | Overlay-only; NaN-degrade on 6 uncovered assets; orthogonality gate |
| Storage growth (5m × 18 × ~8 yr × 3 datasets) | Parquet + ZSTD; ~hundreds of MB compressed; lake is gitignored |
| DSR trial-budget exhaustion | Log every trial; cap feature additions; re-check DSR before n=300 |
| CoinMetrics exchange-flow revisions | Flag as point-in-time-risky; verify revision behavior before signal use |

---

## 12. Build sequence (phased — each phase independently testable)

1. **Phase 0 — Foundations.** Add `duckdb` dep; `LAKE_DIR`/base-URL config;
   extend `BINANCE_SYMBOL_MAP` to 18; add `realized_vol`/`addr_active`/
   `exchange_flow` schema. *(No behavior change.)*
2. **Phase 1 — Spot ingestion + QC.** `flatfile_client.py` (checksum + ms/µs +
   no-header); backfill 18 spot 5m → lake; `refine.py` spot→daily OHLCV +
   `realized_vol`; `qc.py` three-way reconciliation. **Gate:** refined daily
   closes reconcile with yfinance within tolerance.
3. **Phase 2 — Futures ingestion.** Funding + metrics(OI/LSR) → lake → refine
   into `funding_rate`/`open_interest`/`long_short_ratio`. **Gate:** AVAX/ADA
   funding now dense from 2020; OI floor now 2021-12.
4. **Phase 3 — On-chain expansion.** 12-asset MVRV + AdrActCnt + BTC/ETH flows;
   orthogonality gate.
5. **Phase 4 — Re-validation.** Freeze baseline; before/after full battery +
   walk-forward; realized-vol flag decision; go/no-go.

Phases 1–3 are pure data work (no pipeline behavior change until refine writes new
rows, which only deepens/cleans existing tables). Phase 4 is the gate that decides
adoption.

---

## 13. Testing

- **Unit:** ms/µs detection; no-header parse; checksum mismatch → reject; daily
  OHLCV aggregation vs a hand-computed fixture; funding 8h→daily mean; RV formula
  vs a known series.
- **Integration (`-m integration`):** small end-to-end backfill→refine for one
  symbol-month against live CDN; assert row counts + date bounds + no year-56000
  rows.
- **Property:** refined daily `high ≥ max(open,close) ≥ min(open,close) ≥ low`;
  refined date index monotonic, gap-free within manifest coverage.
- **Regression:** the existing weekly-mode golden test (Sharpe 0.892293 @ 18
  assets) is run on the **frozen baseline** to prove the lake work didn't touch
  the legacy path; a **new** golden is recorded for the lake-refined data after
  Phase 4 adoption.

---

## 14. Open questions / future work
- Perp 5m klines ingestion (basis / perp realized vol) — built only if a signal
  needs it.
- Forward-only Deribit options snapshot job (yields no IS history) — only if
  options judged signal-critical out-of-sample.
- Optional pre-2019 BTC/ETH spot history extension — low priority.
- Whether to expose the lake to the Spec #1 ML harness as additional intraday-
  derived daily features (intraday skew, Amihud illiquidity) — separate spec.
