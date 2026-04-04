# Autoresearch Checkpoint
**Updated:** 2026-04-04 19:35 (after experiment 70 — SESSION COMPLETE)
**Branch:** autoresearch/20260404-1342

## Current State
- Signal score: 0.038864
- Portfolio score: 1.079 (Tier 3)
- IC breakdown: TFL=0.066 TFS=0.066 CTL=0.025 CTS=0.098
- Avg pairwise corr: 0.082
- Param count: 13/25
- Experiments this session: 20 run, 7 kept (6 net after ablation), 13 discarded

## Tier 3 (final)
- Sharpe: 0.988, CAGR: 21.1%, MaxDD: -15.1%, Calmar: 1.399
- Sortino: 1.116, CPCV: 93.3%, mean Sharpe: 1.053
- PBO: 0.250, portfolio_score: 1.079

## Final Keeps (net after ablation)
| # | Track | Description | Impact |
|---|-------|-------------|--------|
| 57 | 11 | TFL BTC lead-lag for alts | TFL IC +0.0018 |
| 63 | 1 | CTL vol dispersion 0.5→0.8 | CTL IC +0.0002 |
| 65 | 14 | CTS signal-agreement modulation | Sharpe +0.089 |
| 66 | 14 | TFS signal-agreement modulation | Sharpe +0.015 |
| 69 | 5 | Choppy exposure 0.70→0.80 | CAGR +1.3pp, Calmar +0.081 |

## Tracks Used This Session
| Track | Experiments | Keeps | Description |
|-------|-------------|-------|-------------|
| 1  | 4 | 1 | Signal improvement |
| 2  | 1 | 0 | Signal expansion |
| 3  | 1 | 0 | Data sources (L/S ratio — strong but coverage incomplete) |
| 4  | 2 | 0 | Portfolio construction |
| 5  | 1 | 1 | Regime parameters |
| 7  | 1 | 0 | Ablation (CTS — PBO failed) |
| 8  | 2 | 0 | Feature engineering |
| 9  | 1 | 0 | Cost & execution |
| 11 | 3 | 1 | Cross-asset dynamics |
| 12 | 1 | 0 | Signal interaction (ablated) |
| 14 | 3 | 2 | Quantitative methods |
