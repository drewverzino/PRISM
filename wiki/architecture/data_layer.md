# Data Layer Architecture
**Type:** architecture  **Updated:** 2026-04-07  
**Tags:** #data #sources #gate #coinmetrics

## Summary
*(Populated from memory migration)*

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
