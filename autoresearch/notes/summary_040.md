# Autoresearch Summary — Experiments 38–50
**Date:** 2026-04-04
**Branch:** autoresearch/20260404-2230
**Starting composite:** +0.008584 (from experiment 34, session 3)
**Final composite:** +0.011987 (+0.003403)
**Net improvement this session:** +0.0034 (39.6% improvement)

---

## Results Table

| # | Track | Status | Composite | Description |
|---|-------|--------|-----------|-------------|
| 38 | 5 | DISCARD | 0.008468 | CTL vol-regime scaling (30d/90d Parkinson) |
| 39 | 5 | **KEEP** | 0.009051 | TFL autocorrelation trend confirmation (+0.0005) |
| 40 | 5 | **KEEP** | 0.009362 | CTS mean-reversion regime scaling (+0.0003) |
| 41 | 5 | DISCARD | 0.009309 | CTL mean-reversion (redundant w/ transition gating) |
| 42 | 5 | DISCARD | 0.009137 | TFS autocorrelation (conflicts w/ reversal gating) |
| 43 | 5 | DISCARD | 0.009018 | TFL-2 XSMOM autocorrelation (momentum common factor) |
| 44 | 5 | **KEEP** | 0.009799 | CTL vol-dispersion regime scaling (+0.0004) |
| 45 | 5 | DISCARD | 0.009472 | CTS vol-dispersion (BTC/ETH-only, not informative) |
| 46 | 5 | **KEEP** | 0.011674 | TFL vol-dispersion (+0.0019, best improvement!) |
| 47 | 5 | **KEEP** | 0.011987 | TFS vol-dispersion (+0.0003) |
| 48 | 5 | DISCARD | 0.011249 | CTL-3 F&G gating (over-filters sparse signal) |
| 49 | 5 | DISCARD | 0.011545 | XSMOM return dispersion (suppresses during trends) |
| 50 | 5 | DISCARD | 0.011762 | TFS DVOL regime (predicts both directions, noise) |

---

## Key Findings

### Finding 1: Two Regime Scaling Mechanisms Discovered

**Mechanism A: Autocorrelation (20d return autocorrelation)**
- Positive autocorr = trending = amplify trend-follow (TFL TSMOM)
- Negative autocorr = mean-reverting = amplify contrarian (CTS)
- Does NOT work on event-driven signals (CTL transition gating, TFS reversal gating) — redundant
- Applied to: TFL-1 TSMOM (keep), CTS (keep), CTL (discard), TFS (discard)

**Mechanism B: Cross-asset vol dispersion (Parkinson vol CoV)**
- High dispersion = assets diverging = asset-specific signals more differentiated
- Low dispersion = assets correlated = common factor dominates
- Works on ALL-ASSET books (TFL, CTL) and TREND books (TFS)
- Does NOT work on contrarian BTC/ETH-only books (CTS)
- Applied to: TFL (keep), CTL (keep), TFS (keep), CTS (discard)

### Finding 2: Book-Level Regime Scaling Rules

| Book | Autocorrelation | Vol Dispersion | Why |
|------|-----------------|----------------|-----|
| TFL | WORKS (persistent TSMOM) | WORKS (all-asset) | Persistent + broad |
| TFS | FAILS (reversal gating conflict) | WORKS (trend identification) | Event + BTC/ETH but trend |
| CTL | FAILS (already event-driven) | WORKS (all-asset) | Event + broad |
| CTS | WORKS (persistent min blend) | FAILS (BTC/ETH contrarian) | Persistent + narrow contrarian |

### Finding 3: Over-Gating Is the Primary Failure Mode
Adding regime gating to already-event-driven signals (CTL transition gating, TFS reversal
gating, CTL-3 liquidation cascade) consistently HURTS because it over-filters already-sparse
signals. The pattern: event-driven + regime gating = too few firing days = noise.

### Finding 4: Momentum Common Factor Is Scale-Dependent
XSMOM autocorrelation scaling (exp 43) improved TFL IC but increased avg_corr — scaling
XSMOM by momentum persistence amplifies the very factor that drives cross-book correlation.
Component-level scaling must consider whether the regime metric shares variance with the
common factor.

---

## Current Signal Architecture (after 50 experiments)

### TFL (IC: 0.064)
- TFL-1: Multi-speed TSMOM 7/14/28d (0.35) × autocorrelation scale — **CHANGED THIS SESSION**
- TFL-2: XSMOM with OI-growth weighting (0.25)
- TFL-3: OI delta confirmation (0.15)
- TFL-4: CME basis carry (BTC) / volume-trend (others) (0.10)
- TFL-5: Funding rate carry (0.15)
- All × vol dispersion scale — **ADDED THIS SESSION**

### TFS (IC: 0.049)
- TFS-1: Neg-TSMOM reversal gating (0.35)
- TFS-2: Funding decline from elevated (0.25)
- TFS-3: Price-vs-63d-MA deviation (0.25)
- TFS-4: DXY momentum + 4/4 gate (0.15)
- All × vol dispersion scale — **ADDED THIS SESSION**

### CTL (IC: 0.025)
- CTL-1: MVRV recovery gating (0.35, BTC/ETH)
- CTL-2: Extreme negative funding (0.30)
- CTL-3: Net long liquidation cascade (0.20)
- CTL-4: VIX-spike risk-off fear (0.15, BTC/ETH)
- All × vol dispersion scale — **ADDED THIS SESSION**

### CTS (IC: 0.075)
- CTS-1: MVRV decline gating (0.30)
- CTS-2: Funding decline gating (0.30)
- CTS-3: OI exhaustion at price highs (0.25)
- CTS-4: Recession probability momentum (0.15)
- All × mean-reversion autocorrelation scale — **ADDED THIS SESSION**

---

## Composite Decomposition (Final State)

| Component | Value | Impact on composite |
|-----------|-------|-------------------|
| TFL IC | +0.064 | +0.016 (÷4) |
| TFS IC | +0.049 | +0.012 (÷4) |
| CTL IC | +0.025 | +0.006 (÷4) |
| CTS IC | +0.075 | +0.019 (÷4) |
| **mean_ic** | **+0.053** | **+0.053** |
| avg_corr | 0.082 | -0.041 (×0.5) |
| **composite** | | **+0.012** |

---

## Parameter Budget
**Used:** 13 / 25
**Added this session:** 0 (all improvements from signal LOGIC, not parameters)

## Trial Count
**Total experiments:** 50 (14 session 1 + 10 session 2 + 13 session 3 + 13 session 4)
**Kept:** 20 (8 + 2 + 5 + 5)
**Discarded:** 28
**No effect:** 2

## Composite Trajectory (All Sessions)
| Session | Start | End | Improvement | Key Method |
|---------|-------|-----|-------------|------------|
| Session 1 (14 exp) | -0.174 | -0.105 | +0.069 | Replace market-wide with per-asset signals |
| Session 2 (10 exp) | -0.105 | -0.095 | +0.011 | DXY macro + OI exhaustion |
| Session 3 (13 exp) | -0.095 | +0.009 | +0.103 | Transition gating pattern |
| **Session 4 (13 exp)** | **+0.009** | **+0.012** | **+0.003** | **Regime scaling (autocorr + vol dispersion)** |
| **Total (50 exp)** | **-0.174** | **+0.012** | **+0.186** | |
