# Autoresearch Session 7
**Type:** experiments  **Updated:** 2026-04-07  
**Tags:** #session #autoresearch #session7

## Summary
8 experiments run, 0 kept, 8 discarded. - 8 experiments run, 0 kept, 2 data-blocked (A.3 adaptive CUSUM, A.2 FGI no-op), 8 discarded

## IC Metrics at Session End

| Book | IC |
|------|----|
| TFL  | 0.069803 |
| TFS  | 0.048590 |
| CTL  | 0.024928 |
| CTS  | 0.115994 |
| Composite | 0.039063 |

## Experiments

### Kept (0)

No experiments kept this session.

### Discarded (8)

| Description | Track | Rationale |
|-------------|-------|-----------|
| Alt TSMOM weight rebalance (0.30/0.35/0.35 for SOL/AVAX/LINK): TFL IC -0.0006, 28d component better for alts (longer = less noise) | A1 | Dobrynskaya reversal theory doesn't hold at this cadence |
| Copper/gold ratio as TFL scaler: zero effect (+0.000006 IC), 30% NaN from 104-wk warmup, 12-wk momentum too slow for weekly crypto | B3 | Wave 1 confirmed: macro signals don't improve crypto signal IC |
| Credit spread HY OAS as TFS scaler: zero effect, 520-wk percentile window requires 10yr data but DB only has 3yr (undercalibrated) | B2 | Data coverage issue — needs BAMLH0A0HYM2 backfill to 2012 |
| VRP (DVOL-RV) as CTL scaler: CTL IC -0.0001, negligible effect — CTL fires 8% of days and VRP only on BTC/ETH | B4 | Pattern #20 confirmed: VRP doesn't add value in any form |
| Amihud illiquidity as TFS scaler: TFS IC -0.00006, 21d rolling too slow for 3d IC horizon, 4/4 gate already selects conviction | D1 | Different timescale mismatch — Amihud monthly vs TFS 3d |
| CTL signal-agreement modulation (combiner): Sharpe 1.64->1.56, contrarian books MUST oppose consensus to function | C1 | Answers open question: modulation incompatible with contrarian books |
| TFS gate relaxation 4/4->3/4 full: TFS IC CRASHED 0.049->0.027, avg_corr +0.032 — gate is load-bearing at IC 0.049 | A4 | Gate relaxation requires high IC (CTS 0.116 yes, TFS 0.049 no) |
| Directional CUSUM gating (CTL neg-only, CTS pos-only): Sharpe 1.64->1.56, halves events per book and removes valid contexts | C2 | Symmetric CUSUM is correctly designed — both books need all events |

## Morning Report (excerpt)

```
# Session 7 Morning Report — Novel Feature Integration

## Summary
- 8 experiments run, 0 kept, 2 data-blocked (A.3 adaptive CUSUM, A.2 FGI no-op), 8 discarded
- Composite score: 0.039063 → 0.039063 (unchanged)
- Tier 3 (via diagnostic): Sharpe 1.6434 → 1.6434 (unchanged)
- Parameter count: 13/25 (target: unchanged) ✓
- Tests: 567/567 passing throughout

## Pre-Session: Wave 1 Post-Mortem Context
Before session 7 began, a "Wave 1" integration attempt had already tried copper/gold
in TFL and credit in TFS as **book components** (8-10% weight). ALL metrics degraded
(Sharpe 1.25→1.12). Root cause: diluting proven high-IC signals like TSMOM. Fully
reverted. Key lesson: use macro signals as SCALERS, not component replacements.
Adaptive CUSUM (k=2.5) also tried and reverted (Sharpe 1.25→0.73 — too restrictive).

## Group A — Structural recalibrations
- **A.1 Alt TSMOM weights:** DISCARDED. SOL/AVAX/LINK weights 0.30/0.35/0.35 reduced
  TFL IC by 0.0006. The 28d component is MORE predictive for alts (longer window filters
  noise from higher vol). Dobrynskaya's reversal finding doesn't translate at weekly cadence.
- **A.2 FGI demotion:** NO-OP. Fear & Greed Index is not used in any signal book.
  Already removed in earlier sessions. No action needed.
- **A.3 Adaptive CUSUM:** RESEARCH-BLOCKED. k=2.5 already tried and reverted (commit
  30dd039) for firing 40% fewer events, Sharpe 1.25→0.73. This was a research finding,
  not a bug. Lower k values might work but were not explored thi
```

## Cross-references
- [[experiments/signals/tfl]]
- [[experiments/signals/tfs]]
- [[experiments/signals/ctl]]
- [[experiments/signals/cts]]
- [[performance/v4_current]]