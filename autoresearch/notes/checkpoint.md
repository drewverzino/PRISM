# Autoresearch Checkpoint
**Updated:** 2026-04-04 (post-perps-expansion, pre-session-6)
**Branch:** master

## Current State (v2 freeze baseline)

- Signal score (composite): 0.031740
- IC breakdown: TFL=0.066 (7d), TFS=0.048 (3d), CTL=0.025 (7d), CTS=0.083 (28d)
- Avg pairwise corr: 0.079
- Param count: 13/25

## Tier 3 Results (post-perps-expansion)

- Sharpe: 1.347, CAGR: 30.2%, MaxDD: -14.8%, Calmar: 2.042
- Sortino: 1.634, CPCV: 100% (15/15), mean Sharpe: 1.420
- PBO: 0.250, portfolio_score: 1.651

## Full Pipeline IS Backtest

- Sharpe: 0.96, CAGR: 15.8%, MaxDD: -14.0%, 194 weeks
- Tier 3 → pipeline compression: ~71% pass-through

## Cumulative Experiments

| Session | Experiments | Kept | Key achievement |
|---------|-------------|------|-----------------|
| 1 | 14 | 8 | Per-asset signal optimization |
| 2 | 10 | 2 | DXY macro + OI exhaustion |
| 3 | 13 | 5 | Transition gating pattern |
| 4 | 13 | 5 | Regime scaling (autocorr + vol dispersion) |
| 5 | 16 | 5 | Signal-agreement modulation |
| **Total** | **66** | **25** | |

## Post-Session-5 Changes (not from autoresearch)

- TFS/CTS expanded to SOL/LINK (diagnostic-validated, all gates pass)
- AVAX excluded (90d funding data)
- CTS 3-component mode for alts (activation >=2/3)
- Full pipeline Sharpe 0.60→0.96, CPCV 93.3%→100%
- FROZEN_CONFIG.md updated to v2
