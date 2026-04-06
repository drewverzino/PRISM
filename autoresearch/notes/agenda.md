# Research Agenda — Session 7
**Date:** 2026-04-06
**Diagnostic reference:** notes/diagnostic.md

## Context: Wave 1 Post-Mortem (today, pre-session)
Wave 1 attempted copper/gold in TFL and credit in TFS as **book components** (8-10% weight).
ALL metrics degraded: Sharpe 1.25→1.12. Root cause: diluting proven high-IC signals (TSMOM 35%→31%).
Fully reverted. Infrastructure retained. **Lesson: use as SCALERS, not component replacements.**

## Data Triage Summary
- Track A.3 (Adaptive CUSUM): RESEARCH-BLOCKED — k=2.5 reverted for Sharpe 1.25→0.73
- Track A.2 (FGI demotion): NO-OP — FGI not used in any book
- All other tracks: data available

## Priority 1: Alt TSMOM weight rebalance [Track A.1]
- Source: PDF 1 §1.1, Dobrynskaya (2021) reversal effects
- Change: SOL/AVAX/LINK TSMOM weights from 0.25/0.35/0.40 to 0.30/0.35/0.35
- Risk: Low. BTC/ETH unchanged. Zero parameters.
- Expected: TFL IC improvement for alts

## Priority 2: Macro SCALER integration [Tracks B.2, B.3]
- Source: Wave 1 lesson — use as scalers not components
- Infrastructure: copper_gold_ratio(), credit_spread() already in FeatureStore
- Pattern: Same as autocorr/vol-dispersion scaling (1.0 + coeff * z).clip(range)
- B.3 Copper/Gold → TFL scaler (risk-on amplifier)
- B.2 Credit Spread → TFS/CTS scaler (stress amplifier)
- Risk: Medium. Must not increase avg_corr above 0.20

## Priority 3: VRP signal [Track B.4]
- Source: PDF 2, Feature 1. DVOL - RV = implied-realized gap
- Data: DVOL already in DB (2,924 rows). RV from OHLCV.
- Approach: VRP z-score as scaler for CTL (fear premium → contrarian buy)
- Note: Pattern #20 says VRP failed as CTL-4 replacement. Test as SCALER instead.

## Priority 4: Amihud Illiquidity [Track D.1]
- Source: PDF 2, Feature 8. Brauneis et al. (2021) for crypto
- Data: OHLCV only. Zero new data cost.
- Approach: Log-Amihud z-score residualized against TSMOM. Rising illiquidity → TFS.

## Priority 5: Absorption Ratio [Track D.2]
- Source: PDF 2, Feature 14. Module already exists from Wave 1.
- Check: Is it already wired into pipeline? If not, wire as position-sizing multiplier.
- Risk: Low — non-directional, no IC impact, sizing only.

## Priority 6: Global Liquidity [Track B.1]
- Source: PDF 2, Feature 5. FRED data (WALCL, RRP, TGA).
- Data: Requires backfill. Weekly FRED series.
- Approach: 13-week ROC z-score as TFL/TFS scaler
- Risk: Macro factor → must check common-factor overlap with DXY

## Tracks SKIPPED
- A.2: FGI not used (no-op)
- A.3: Adaptive CUSUM k=2.5 reverted for research reasons
- A.4: Suppression ratio grid — expensive (Tier 3 per grid point), deferred
- B.5: Check redundancy with CTL vol-TS first; likely redundant
- C.1/C.2: Data availability uncertain, deferred to Group E feasibility
- E.1/E.2/E.3: Feasibility checks only if time permits
