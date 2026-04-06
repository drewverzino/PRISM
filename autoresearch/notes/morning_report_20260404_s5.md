# Autoresearch Report — Session 5 (2026-04-04)

## Session Summary
- **Branch:** autoresearch/20260404-1342
- **Experiments:** 13 run, 3 kept, 10 discarded, 1 ablated (net 2 keeps)
- **Stop reason:** Signal-level plateau confirmed across 6 Tier A tracks + Track 4 Tier B. Two portfolio-level experiments (CTS target scale, CTS-TFL suppression) both degraded portfolio_score.

## Score Progression (signal_score)
- Start: 0.038310 (v2 baseline)
- End: **0.038864** (after ablation)
- Net change: **+0.000554 (+1.4%)**

## IC Breakdown (start vs. end)
| Book | Start IC | End IC | Delta |
|------|----------|--------|-------|
| TFL | 0.064 | **0.066** | **+0.002** |
| TFS | 0.066 | 0.066 | 0.000 |
| CTL | 0.025 | **0.025** | **+0.000** |
| CTS | 0.097 | 0.097 | 0.000 |
| **avg_corr** | 0.082 | 0.082 | 0.000 |

## Experiments Summary
| # | Track | Type | Status | Description |
|---|-------|------|--------|-------------|
| 51 | 1 | single | discard | CTS weighted-avg blend |
| 52 | 1 | single | discard | CTS gate 3/4→2/4 (SUSPICIOUS_IC) |
| 53 | 1 | single | discard | TFS gate 4/4→3/4 (IC collapsed) |
| 54 | 12 | single | **ablated** | CTS momentum suppression (+0.00007, ablated as weakest) |
| 55 | 2 | single | discard | CTL carry scaling |
| 56 | 8 | single | discard | CTS vol premium (DVOL-realized) |
| 57 | 11 | single | **KEEP** | TFL BTC lead-lag for alts (+0.00045) |
| 58 | 11 | single | discard | CTL BTC contagion suppression |
| 59 | 11 | single | discard | CTL BTC lead-lag |
| 60 | 8 | single | discard | TFS EMA smoothing |
| 61 | 4 | single | discard | CTS per-book target_scale 0.25 (Tier B, Tier3 degraded) |
| 62 | 4 | single | discard | CTS-TFL conflict suppression (Tier B, Tier3 degraded) |
| 63 | 1 | single | **KEEP** | CTL vol dispersion 0.5→0.8 (+0.00010) |

## Tier 3 Results (Final, post-ablation)
| Metric | Session 4 (start) | Session 5 (end) | Delta | Status |
|--------|------------------|------------------|-------|--------|
| Sharpe | 0.839 | **0.895** | +0.056 | **IMPROVED** |
| CAGR | 18.1% | **19.1%** | +1.0pp | **IMPROVED** |
| Max DD | -18.0% | **-17.4%** | +0.6pp | **IMPROVED** |
| Calmar | 1.009 | **1.094** | +0.085 | **IMPROVED** |
| Sortino | N/A | **0.930** | N/A | New |
| Portfolio score | N/A | **0.905** | N/A | New (v2) |
| CPCV % positive | 86.7% | **93.3%** | +6.7pp | **IMPROVED** |
| CPCV mean Sharpe | 0.951 | **1.002** | +0.051 | **>1.0 milestone** |
| PBO | 0.250 | 0.250 | 0 | UNCHANGED |

## Key Findings

### 1. BTC Lead-Lag Asymmetry (Major Discovery)
BTC momentum scaling works for TREND books (+0.0018 IC for TFL) but fails for CONTRARIAN books (-0.0002 IC for CTL). Trend signals benefit from momentum propagation; contrarian signals are about divergence.

### 2. CTS Paradox Fully Characterized
CTS has the highest IC (0.097 at 28d) but hurts the portfolio by -0.15 Sharpe. This is an irreducible architecture feature:
- Reducing CTS magnitude (exp 61): costs correct fires more than it saves wrong ones
- Suppressing CTS when TFL disagrees (exp 62): removes hedging value
- The CTS-TFL long-short cancellation in Choppy provides drawdown protection that offsets return drag
- Resolution requires either template weight adjustment (Track 6, Tier C, human decision) or acceptance as an intentional diversification-returns trade-off

### 3. Signal-Level Plateau Confirmed
After 63 total experiments across 5 sessions, signal-level composite improvements have reached diminishing returns. The 2 final keeps (BTC lead-lag, vol dispersion sensitivity) totaled +0.00055 composite. Future improvements require portfolio construction (Tier B) or new data sources.

### 4. CPCV Mean Sharpe > 1.0 Milestone
For the first time, the average out-of-sample CPCV path has annualized Sharpe > 1.0 (1.002). This is a strong robustness indicator — the strategy is not just profitable in-sample but consistent across 15 different train/test splits.

## Failure Patterns (New This Session)
1. CTS target_scale reduction: reduces correct fires more than wrong ones (exp 61)
2. CTS-TFL conflict suppression: CTS provides hedging value even when opposing TFL (exp 62)
3. BTC lead-lag on contrarian books: contrarian = divergence, not alignment (exp 59)
4. EMA smoothing on TFS: converts event signal to persistent, destroys 3d timing edge (exp 60)

## Recommended Next Actions
1. **Human decision: CTS architecture** — CTS hurts returns but helps drawdowns. The -0.15 Sharpe drag is real, but attempts to fix it make things worse. Consider: (a) accept as intentional, (b) reduce CTS Choppy weight via Track 6 Tier C, (c) replace CTS with a different contrarian short signal family.
2. **Consider paper trading** — Sharpe 0.895, CPCV 93.3%, CPCV mean Sharpe 1.002, PBO 0.250. All validation gates pass. Portfolio quality may be sufficient for paper deployment.
3. **Track 9 (Tier B): TFS rebalance** — if pursuing further optimization, investigate whether TFS can contribute through conditional sub-weekly rebalancing.

## Parameter Budget
13/25 used. **Zero parameters added across 5 sessions (63 experiments).** This is the strongest possible anti-overfitting outcome.

## Composite Trajectory (All 5 Sessions)
| Session | Experiments | Keeps | Key Method | Portfolio Sharpe |
|---------|-------------|-------|------------|-----------------|
| 1 | 14 | 8 | Per-asset signal replacement | — |
| 2 | 10 | 2 | DXY macro + OI exhaustion | — |
| 3 | 13 | 5 | Transition gating pattern | — |
| 4 | 13 | 5 | Regime scaling (autocorr + vol disp) | 0.839 |
| 5 | 13 | 2* | BTC lead-lag + vol disp sensitivity | **0.895** |
| **Total** | **63** | **22** | | |

*3 kept, 1 ablated = 2 net keeps
