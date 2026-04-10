# Data Layer Architecture
**Type:** architecture  **Updated:** 2026-04-07  
**Tags:** #data #sources #gate #coinmetrics #v4 #universe #kraken

## Summary
v4 dual-venue universe: 10 Phase 1 assets (CFM) + 15 Phase 2 assets (Kraken Futures) = 25 total.
All 25 assets backfilled through 2026-04-07. Kraken Futures fetcher added (Step 0E).
Options chain features added (Step 0D, Deribit, BTC/ETH only).

## v4 Universe (as of 2026-04-07)

### Phase 1 — CFM Nano Perps (10 assets)
BTC, ETH, SOL, AVAX, LINK, XRP, DOT, DOGE, LTC, ADA.
OHLCV from yfinance; funding rates from Gate.io. All current to 2026-04-06/07.

### Phase 2 — Kraken Futures PF Perpetuals (15 assets)
ATOM, FIL, NEAR, TRX, UNI, OP, APT, ARB, SUI, BCH, AAVE, ETC, INJ, RUNE, ICP.
All Kraken contracts: `contract_size=1, initial_margin=0.02` (uniform, confirmed from /instruments 2026-04-07).
Funding rates from Gate.io (confirmed for ATOM/FIL/NEAR/TRX/UNI from 2022-01-01).
OHLCV: yfinance where available; Kraken Charts API fills yfinance gaps (APT/SUI/UNI had drops).

### COST_BPS (round-trip, Phase 2)
- BCH, AAVE, ETC: 40bps (liquid large-caps)
- ATOM, FIL, NEAR, TRX, UNI, OP, APT, ARB, SUI: 50bps (default)
- INJ, RUNE, ICP: 60bps (mid-tier liquidity)

## New Fetchers (v4 Step 0D/0E)

### `src/data/fetchers/deribit_options.py`
- `compute_gex`, `compute_iv_skew_25d`, `compute_pc_oi_ratio`, `compute_term_structure`, `compute_call_put_volume`
- BTC/ETH only; all other assets return NaN (not 0.0)
- NaN vs 0.0 is critical: NaN triggers graceful degradation in IC weighting (feature dropped + renorm);
  0.0 would be treated as a valid signal and contaminate IC for non-BTC/ETH assets

### `src/data/fetchers/kraken_futures.py`
- `fetch_instruments`: Gate 1 — 321 PF perpetuals available, all contract_size=1, margin_rate=0.02
- `fetch_funding_rates`: 24 hourly premiums → daily sum → ×365 annualised (matches Gate.io convention)
- `fetch_ohlcv`: `/api/charts/v1/trade/{symbol}/1D` (NOT `/derivatives/api/v3/ohlc` — that 404s)
- `fetch_open_interest`: tickers endpoint → contracts × mark_price in USD
- Rate limit: 1.1s sleep (within 1 req/s limit)

## New Schema Tables (v4)
- `options_chain (date, currency, instrument_name, mid_iv, delta, gamma, open_interest, volume, expiry_date, option_type, dte, underlying_price, source; PK: date, instrument_name)`
- `kraken_funding_rate (symbol, date, rate, source; PK: symbol, date)`
- `kraken_ohlcv (symbol, date, open, high, low, close, volume, source; PK: symbol, date)`

## Known Gaps
- `leverage_ratio`: 0 rows — CoinGlass Hobbyist API key required ($29/mo)
- `options_chain`, `kraken_funding_rate`, `kraken_ohlcv`: 0 rows — not yet populated (Steps 4+)

## Findings

## Cross-references

## From: project_extended_backtest.md

# Extended Backtest + Config v2 (2026-04-06)

## Data Extension
- Gate.io funding rates extended to 2019-11 (BTC/ETH), free + US-accessible
- Binance Futures API geo-blocked (HTTP 451) — fetcher built as infrastructure, unused
- AVAX funding backfilled to 2020-09-22 (was only 90 days, now full history)
- All free sources extended: yfinance OHLCV, CoinMetrics MVRV, Deribit DVOL, F&G, FRED, VIX/DXY
- Script: scripts/extend_backtest_backfill.py (idempotent, reruns cleanly)

## Extended Period Validation (v1 original, 321 weeks)
- Sharpe 1.568, CAGR +31.5%, MaxDD -18.5%
- PBO 0.250, CPCV 15/15 (100%), mean SR 1.603
- 2020-2021 New OOS: Sharpe 2.888 (inflated by bull market, genuinely OOS)
- Q4 (most recent): Sharpe 0.56 — the realistic forward estimate
- Performance decay: -0.475 SR/yr (p=0.000, R2=0.53) — SIGNIFICANT

## Decay Diagnosis
- TFL-1 TSMOM: IC decayed +0.159->+0.059 (p=0.006). TSMOM 14d worst.
- TFL-2 XSMOM: IC decayed +0.056->-0.072 (p=0.043). NOW ACTIVELY HARMFUL.
- TFS: IC IMPROVING (+0.030/yr)
- CTL: STABLE
- CTS: ROCK SOLID (IC +0.275, p=0.953 for no trend)
- Root cause: crypto momentum crowding (market maturation)
- Regime shift: NOT significant (p=0.564)
- Template weight redistribution ATTEMPTED -> PBO 0.250->0.500 -> REVERTED

## Config v2 — Adaptive IC Gating
- Carver (2015) forecast combination, monthly refit, 63d lagged Spearman IC
- IC threshold 0.02 (filter noise), unequal priors (originals 2x, new 1x)
- 8 new signals: TFL (F&G trend, DVOL compression), TFS (GT decline, F&G decline),
  CTL (F&G extreme+recovery from exp 28, DVOL spike+recovery from exp 18),
  CTS (F&G euphoria, GT mania peak)
- Template weights UNCHANGED (locked)
- Validation: PBO 0.125 (BEST EVER), CPCV 100%, Sharpe 1.239, Q4 SR 0.69
- Walk-forward Fold 7 (most recent): SR 0.96
- Decay slope reduced from -0.475 to -0.372 SR/yr

## Key Finding: PBO Sensitivity
- v1 original: PBO 0.250 (good)
- Template weight change (TFL->CTS): PBO 0.500 (FAILED, reverted)
- TFL-only IC gating: PBO 0.375 (marginal, best recent SR 0.91)
- All-book IC equal weights: PBO 0.125 (best ever, SR 1.178)
- All-book IC tuned (v2 active): PBO 0.125 (best ever, SR 1.239, Q4 0.69)

## Files Created
- configs/v1_original/ — frozen v1 snapshot
- configs/v2_adaptive_ic/ — frozen v2 snapshot
- src/data/fetchers/binance.py — Binance fetcher (geo-blocked, infrastructure)
- scripts/extend_backtest_backfill.py — data extension script
- analysis/extended_backtest/ — comparison scripts + charts
- analysis/extended_validation/ — 15-test validation suite
- analysis/decay_diagnosis/ — IC decay + TFL sub-component diagnostics
