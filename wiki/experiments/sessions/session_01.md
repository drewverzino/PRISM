# Autoresearch Session 1
**Type:** experiments  **Updated:** 2026-04-12  
**Tags:** #session #autoresearch #session1

## Summary
10 experiments run, 5 kept, 5 discarded. - 8 experiments run, 0 kept, 2 data-blocked (A.3 adaptive CUSUM, A.2 FGI no-op), 8 discarded

## IC Metrics at Session End

| Book | IC |
|------|----|
| TFL  | 0.061014 |
| TFS  | -0.009414 |
| CTL  | 0.027383 |
| CTS  | -0.062868 |
| Composite | -0.142855 |

## Experiments

### Kept (5)

| Description | Track | TFL IC | CTS IC |
|-------------|-------|--------|--------|
| baseline: 4 books as-built, no signal expansion yet | 0 | 0.067203 | -0.062868 |
| TFL-5 funding carry: avg_corr 0.357->0.346 (anti-corr w/ CTL), composite +0.004 | 2 | 0.063270 | -0.062868 |
| CTL-3 net long liq (liq_long-liq_short): CTL IC 0.023->0.027, composite +0.001 | 1 | 0.063270 | -0.062868 |
| TFL-2 OI-growth weighting: mcap-inverse->OI-growth rank, avg_corr 0.346->0.316 (more asset-specific XSMOM), composite +0.015 | 1 | 0.063722 | -0.062868 |
| TFL-4 volume-trend replaces breadth: asset-specific, avg_corr 0.316->0.294 (market-wide common factor removed), composite +0.010 | 1 | 0.061014 | -0.062868 |

### Discarded (5)

| Description | Track | Rationale |
|-------------|-------|-----------|
| replace CTL-4 DVOL with Fear&Greed extreme: market-wide signal increased avg_corr 0.357->0.434 (common factor across all assets) | 2 | replace CTL-4 DVOL with Fear&Greed extreme: market-wide signal increased avg_cor |
| TFL-3 sign->z-score: TFL IC +0.004 but avg_corr +0.005 (more momentum = more TFL-TFS overlap), net composite -0.001 | 1 | TFL-3 sign->z-score: TFL IC +0.004 but avg_corr +0.005 (more momentum = more TFL |
| TFS-2 diff 7->14: TFS IC -0.009 (more noise in longer window), composite -0.003 | 1 | TFS-2 diff 7->14: TFS IC -0.009 (more noise in longer window), composite -0.003 |
| CTL-4 negative TSMOM reversal: abs(r) penalizes anti-corr same as positive corr; avg_corr exploded 0.346->0.483 | 2 | CTL-4 negative TSMOM reversal: abs(r) penalizes anti-corr same as positive corr; |
| CTS-3 L/S momentum: L/S pct_change correlated with price momentum, avg_corr 0.346->0.380 | 2 | CTS-3 L/S momentum: L/S pct_change correlated with price momentum, avg_corr 0.34 |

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