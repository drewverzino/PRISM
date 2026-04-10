# Implementation Session 8 — v4 Architecture Step 0
**Type:** experiments  **Updated:** 2026-04-07  
**Tags:** #session #v4 #implementation #step0 #data #universe

## Summary
v4 architecture implementation (Step 0 per `PRISM_v4_implementation_spec.md`). No experiments run —
this session was infrastructure work: Step 0 through Step 0E complete. All 67 tests passing.
Branch: `feat/v4-architecture` (from `master`).

## Step 0 — Foundation (Amendments A–F)

### Amendment B: All-Perp Execution Model
- **File:** `src/portfolio/risk.py`
- Added `compute_funding_pnl(weights, funding_rates, nav, holding_period_days)` — single formula
  `-f × w × nav × (holding_period/365)` handles long and short symmetrically; eliminates the
  v3 `if weight < 0` branch.
- Added `check_margin_buffer(target_weights, nav, initial_margin_rate, buffer_threshold=0.30)` —
  proportional scale-down when free margin < 30% threshold; preserves sign and relative weights.
- **Tests:** `tests/test_portfolio/test_all_perp_costs.py` — 11 tests, all passing.

### Amendment C: Execution Realism
- **File:** `src/portfolio/execution_realism.py` (new)
- `compute_idle_cash_yield`: FRED DFF minus 10bps haircut on non-margin NAV. Dual-venue aware
  (splits NAV by gross notional per venue between CFM and Kraken).
- `apply_contract_rounding`: rounds target_dollars / contract_notional to nearest whole contract
  BEFORE granularity filter. Sign preserved. Uses Python's banker's rounding.
- `check_nav_viability`: error_fraction = contract_notional / (2 × per_asset_target).
  FAIL > 0.50, WARN > 0.20, OK otherwise. $25K required for 10-asset universe.
- **Tests:** `tests/test_portfolio/test_execution_realism.py` — 14 tests, all passing.

### Amendment D: Options Chain Features
- **File:** `src/data/fetchers/deribit_options.py` (new)
- Five features: `compute_gex`, `compute_iv_skew_25d`, `compute_pc_oi_ratio`,
  `compute_term_structure`, `compute_call_put_volume`.
- All return NaN (not 0.0) for empty/illiquid chains — critical for IC weighting: NaN drops
  the feature weight to zero and renormalises; 0.0 would be treated as a valid signal.
- BTC/ETH only; all alts return NaN by design (no Deribit market for these).
- Schema: `options_chain (date, currency, instrument_name, mid_iv, delta, gamma, open_interest,
  volume, expiry_date, option_type, dte, underlying_price, source; PK: date, instrument_name)`
- **Tests:** `tests/test_fetchers/test_options_features.py` — 20 tests, all passing.

### Amendment E: Kraken Futures Fetcher
- **File:** `src/data/fetchers/kraken_futures.py` (new)
- `fetch_instruments`: filters PF_* perpetuals only. Returns symbol, base, contract_size, margin_rate,
  listing_date. Used for Gate 1/2/3 Phase 2 selection.
- `fetch_funding_rates`: 24 hourly premium records → daily sum → ×365 annualised. Matches Gate.io
  convention (sum of intraday periods × 365). Rate limit: 1.1s sleep between pages.
- `fetch_ohlcv`: uses `/api/charts/v1/trade/{symbol}/1D` (separate base URL from derivatives API).
  Dict-format candles with time in ms. Paginates via `more_candles` flag.
- `fetch_open_interest`: tickers endpoint, returns contracts × mark_price in USD.
- Schema: `kraken_funding_rate (symbol, date, rate, source; PK: symbol, date)`,
  `kraken_ohlcv (symbol, date, open, high, low, close, volume, source; PK: symbol, date)`
- **Bug fixed mid-session:** `/derivatives/api/v3/ohlc` returns 404; correct URL is
  `https://futures.kraken.com/api/charts/v1/trade/{symbol}/1D`. Fixed before any data was inserted.
- **Tests:** `tests/test_fetchers/test_kraken_fetcher.py` — 15 tests, all passing.

## Universe Expansion — Phase 2 Selection (Amendment F)

### Gate 1: Kraken Instruments
Fetched 321 PF perpetuals from `/instruments`. All have `contract_size=1, margin_rate=0.02`
(uniform across all PF contracts — confirmed, replaces PLACEHOLDERs in config).

### Gate 2+3: Phase 2 Selection (15 assets)
Cross-referenced Kraken listing dates with Gate.io funding availability in DB:

| Asset | Kraken Listed | Gate.io Funding Start | Eligibility Date |
|-------|--------------|----------------------|-----------------|
| ATOM  | 2022-03-22 | 2022-01-01 (confirmed) | 2022-01-01 |
| FIL   | 2022-03-22 | 2022-01-01 (confirmed) | 2022-01-01 |
| NEAR  | 2022-06-13 | 2022-01-01 (confirmed) | 2022-01-01 |
| TRX   | 2022-06-20 | 2022-01-01 (confirmed) | 2022-01-01 |
| UNI   | 2022-03-22 | 2022-01-01 (confirmed) | 2022-01-01 |
| OP    | 2022-06-02 | 2022-06-01 (confirmed) | 2022-06-01 |
| APT   | 2022-10-19 | 2022-10-19 (confirmed) | 2022-10-19 |
| ARB   | 2023-03-23 | 2023-03-23 (confirmed) | 2023-03-23 |
| SUI   | 2023-05-03 | 2023-05-03 (confirmed) | 2023-05-03 |
| BCH   | 2022-03-22 | 2022-01-01 (backfilled) | 2022-03-22 |
| AAVE  | 2022-06-27 | 2022-01-01 (backfilled) | 2022-06-27 |
| ETC   | 2022-08-03 | 2022-01-01 (backfilled) | 2022-08-03 |
| INJ   | 2023-04-05 | 2023-04-05 (backfilled) | 2023-04-05 |
| RUNE  | 2022-09-07 | 2022-01-01 (backfilled) | 2022-09-07 |
| ICP   | 2022-09-14 | 2022-01-01 (backfilled) | 2022-09-14 |

Total universe: 10 Phase 1 (CFM) + 15 Phase 2 (Kraken) = **25 assets**.

## Data Backfill — Final State (2026-04-07)

### All 25 assets: OHLCV and funding rate current
| Table | Coverage | Notes |
|-------|----------|-------|
| ohlcv_spot | 25/25 current to 2026-04-06 | APT/SUI/UNI gaps filled from Kraken Charts API |
| funding_rate | 25/25 current to 2026-04-07 | Gate.io for all; Kraken fallback available |
| open_interest | 25/25, from 2023-10-11 | Gate.io CoinGlass-level data |
| liquidations | 25/25, from 2023-10-11 | Gate.io |
| long_short_ratio | 25/25, from 2023-10-11 | Gate.io |
| leverage_ratio | 0/25 | Requires CoinGlass Hobbyist API key ($29/mo) |
| options_chain | 0 rows | Amendment D — not yet populated (Step 4+) |
| kraken_funding_rate | 0 rows | Amendment E — not yet populated (Step 1+) |
| kraken_ohlcv | 0 rows | Amendment E — not yet populated (Step 1+) |

### ADA Gate Pass
ADA funding rate confirmed available on Gate.io from 2022-01-01 (1,558 rows).
The earlier QC showing only 90 rows (from 2025-10-04) was a pre-backfill artifact.
ADA remains in Phase 1.

### yfinance Drop
APT-USD dropped from yfinance at 2025-06-24; UNI-USD at 2025-04-17; SUI-USD entirely unavailable.
Gaps filled using Kraken Futures Charts API (`source='kraken_futures'` in ohlcv_spot).
Perp prices are spot-equivalent (arbitrage-enforced convergence).

## Config Changes (src/config.py)
- `KRAKEN_SYMBOL_MAP`: 2 → 15 entries (all Phase 2 assets)
- `KRAKEN_CONTRACT_MULTIPLIERS`: all 1.0 (verified from /instruments, was PLACEHOLDER)
- `KRAKEN_MARGIN_RATES`: all 0.02 (verified from /instruments, was 0.05 PLACEHOLDER)
- `VENUE_ROUTING`: 2 → 15 Phase 2 entries
- `GATE_SYMBOL_MAP`: added BCH, AAVE, ETC, INJ, RUNE, ICP
- `YF_SYMBOL_MAP`: updated for Phase 2 complete set
- `COST_BPS`: BCH/AAVE/ETC at 40bps, core P2 at 50bps, INJ/RUNE/ICP at 60bps

## Test Summary
```
tests/test_fetchers/test_kraken_fetcher.py      15 passed
tests/test_fetchers/test_options_features.py    20 passed
tests/test_portfolio/test_all_perp_costs.py     11 passed
tests/test_portfolio/test_execution_realism.py  14 passed
Total: 67 passed
```

## Next Steps
Step 1: EWMA standardization (`ts_standardize`), Butterworth IC smoother, pooled panel IC estimator,
James-Stein shrinkage weight formula. Step 2: FC book implementation (Deribit options features +
GEX + skew). Step 3: Revised TF/CT books. Step 5: BOCPD hazard_lambda 100 → 252. Step 6: Regime
scalar matrix (3×3). Step 7: Combiner update (remove signal-agreement modulation).
