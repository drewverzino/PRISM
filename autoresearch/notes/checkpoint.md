# Autoresearch Checkpoint
**Updated:** 2026-04-04 19:15 (after experiment 66 — SESSION COMPLETE)
**Branch:** autoresearch/20260404-1342

## Current State
- Best signal_score: 0.038864 (signal-level; portfolio_score 1.066)
- IC breakdown: TFL=0.066 TFS=0.066 CTL=0.025 CTS=0.098
- Avg pairwise corr: 0.082
- Param count: 13/25
- Experiments this session: 16 run, 5 net keeps (after ablation), 11 discarded

## Tier 3 (final)
- Sharpe: 0.999, CAGR: 19.8%, MaxDD: -15.0%
- Calmar: 1.318, Sortino: 1.131
- CPCV: 93.3%, mean Sharpe: 1.055
- PBO: 0.250, portfolio_score: 1.066

## Final Keeps
| # | Track | Description | Impact |
|---|-------|-------------|--------|
| 57 | 11 | TFL BTC lead-lag for alts | TFL IC +0.0018 |
| 63 | 1 | CTL vol dispersion 0.5→0.8 | CTL IC +0.0002 |
| 65 | 14 | CTS signal-agreement modulation | Sharpe +0.089 |
| 66 | 14 | TFS signal-agreement modulation | Sharpe +0.015 |
