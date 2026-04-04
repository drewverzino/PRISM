# Autoresearch Checkpoint
**Updated:** 2026-04-04 15:30 (after experiment 47)
**Branch:** autoresearch/20260404-2230

## Current State
- Best composite: +0.011987 (experiment 47)
- IC breakdown: TFL=0.064 TFS=0.049 CTL=0.025 CTS=+0.075
- Avg pairwise corr: 0.082
- Param count: 13/25
- Experiments this session: 10 run, 5 kept, 5 discarded
- Tier 3: Sharpe 0.839, CAGR 18.1%, MaxDD -18.0%, PBO 0.250, Calmar 1.009

## Last 5 Experiments
| # | Track | Status | Composite | Description |
|---|-------|--------|-----------|-------------|
| 43 | 5 | DISCARD | 0.009018 | TFL-2 XSMOM autocorr (momentum common factor) |
| 44 | 5 | KEEP | 0.009799 | CTL vol-dispersion (+0.0004) |
| 45 | 5 | DISCARD | 0.009472 | CTS vol-dispersion (BTC/ETH-only, not informative) |
| 46 | 5 | KEEP | 0.011674 | TFL vol-dispersion (+0.0019, best improvement!) |
| 47 | 5 | KEEP | 0.011987 | TFS vol-dispersion (+0.0003) |

## Key Discoveries This Session

### 1. Autocorrelation Regime Scaling
Works on PERSISTENT signals (TFL TSMOM, CTS min-of-components), NOT on
event-driven signals (CTL transition gating, TFS reversal gating).
Applied: TFL-1 (keep), CTS (keep), CTL (discard), TFS (discard).

### 2. Cross-Asset Vol Dispersion
Parkinson vol dispersion across 5 assets = orthogonal regime metric.
Works on ALL-ASSET books (TFL: +0.0019, CTL: +0.0004) and trend books
(TFS: +0.0003). Does NOT work on contrarian BTC/ETH-only books (CTS: -0.0003).
Largest single-step improvement via TFL (+0.0019).

### 3. Book-Level Regime Scaling Rules
| Book | Autocorrelation | Vol Dispersion | Mechanism |
|------|-----------------|----------------|-----------|
| TFL | positive autocorr amplifies TSMOM | high dispersion amplifies all | persistent + all-asset |
| TFS | does NOT work (reversal gating conflict) | high dispersion amplifies | trend + BTC/ETH |
| CTL | does NOT work (already event-driven) | high dispersion amplifies | event-driven + all-asset |
| CTS | negative autocorr amplifies | does NOT work (BTC/ETH-only + contrarian) | event-driven + BTC/ETH |

## Failure Patterns (do NOT repeat)
- Vol-regime scaling via vol_30d/vol_90d: common factor between books
- Autocorrelation on event-driven signals: redundant with transition gating
- TFS autocorrelation: conflicts with reversal gating timing
- XSMOM autocorrelation: amplifies momentum common factor, increases avg_corr
- Vol dispersion on contrarian BTC/ETH-only: dispersion driven by alts, not informative

## Track Status
| Track | Experiments | Consecutive Discards | Status |
|-------|-------------|---------------------|--------|
| 1 | 15 (prior) | 7+ | exhausted |
| 2 | 22 (prior) | 3+ | exhausted |
| 3 | 0 | 0 | active |
| 4 | 0 | 0 | active |
| 5 | 10 | 0 (keep at 47) | active |
| 6 | 0 | 0 | active |

## Next Hypotheses (ranked)
1. Accept structural ceiling — 2 mechanisms (autocorrelation, vol dispersion) have been thoroughly explored, with clear rules for where they apply.
2. Track 3/4: correlation-adjusted divisor in position sizing (Tier 3 only).
3. Track 5: Completely different regime metric (e.g., funding rate regime, breadth regime).
4. Track 5: Apply vol dispersion to specific COMPONENTS within books (not whole book).
