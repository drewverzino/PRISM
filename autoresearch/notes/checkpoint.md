# Autoresearch Checkpoint
**Updated:** 2026-04-08 (Session 18 complete — 25 keeps, 60+ discards)

## Current State (v4 architecture — 3 books: TF/CT/FC)
- Current composite: +0.036047 (up from +0.022442 at S17 end, +61%)
- IC breakdown: TF=+0.052 (14d), CT=+0.099 (21d), FC=+0.043 (7d)
- Avg pairwise corr: 0.096 (down from 0.100 at S17 end)
- Param count: 25/25 (saturated)
- Experiments session 18: 25 keeps, ~60 discards
- Total v4 keeps: 43

## S18 Final Tier 2 (keep #43, 2026-04-08T16:04)
| Book | IC decay (7d/14d/28d) | Turnover | Notes |
|------|----------------------|----------|-------|
| TF   | +0.023/+0.052/+0.033 | 8.90×    | IC_UNSTABLE (small-universe), HIGH_TURNOVER |
| CT   | +0.054/+0.085/+0.089 | 6.33×    | IC_UNSTABLE (small-universe), HIGH_TURNOVER |
| FC   | +0.043/+0.046/+0.037 | 4.67×    | IC_UNSTABLE (small-universe) |

## S18 Tier 3 Results
| Keep # | Sharpe | CPCV | PBO | Status |
|--------|--------|------|-----|--------|
| #25 (S17-7 baseline) | 0.435 | 93.3% | 0.375 | FAIL |
| #30 (after S18-54) | 0.576 | 100% | 0.250 | PASS |
| #40 (after S18-74) | 0.729 | 100% | 0.750 | FAIL |
| #42 (after S18-79) | 0.987 | 100% | 0.125 | PASS |

Key diagnostic finding: CT funding_extreme 7d avg (S18-57) caused PBO 0.250→0.750
regression. FC stability EWM (S18-64/65/66) added PBO +0.125. Both REVERTED.

## Session 18 Keeps (condensed)
| # | Status | Composite | Description |
|---|--------|-----------|-------------|
| S18-13 | keep | +0.0237 | FC VRP frac_diff (d=0.4) |
| S18-15 | keep | +0.0252 | FC funding_momentum EWM smooth (span=3) before 28d diff |
| S18-17 | keep | +0.0258 | CT mvrv_zscore 252d percentile rank (stationarity + level) |
| S18-27 | keep | +0.0261 | TF Parkinson vol window 21d→14d (horizon-matched) |
| S18-31 | keep | +0.0264 | TF tsmom_21d EWM smooth span=3 |
| S18-33 | keep | +0.0269 | TF oi_momentum EWM span 3→5 |
| S18-34 | keep | +0.0272 | TF oi_momentum EWM span 5→7 |
| S18-35 | keep | +0.0274 | TF oi_momentum EWM span 7→10 |
| S18-38 | keep | +0.0278 | CT funding_divergence EWM smooth (span=3) before xs_std |
| S18-42 | keep | +0.0280 | FC funding_persistence EWM smooth (span=3) |
| S18-46 | keep | +0.0283 | FC VRP clip ±5 |
| S18-53 | keep | +0.0293 | CT mvrv percentile rank 252d→126d |
| S18-54 | keep | +0.0301 | CT mvrv percentile rank 126d→84d |
| S18-57 | **REVERTED** | — | CT funding_extreme 14d→7d (PBO regression) |
| S18-61 | keep | +0.0316 | TF tsmom_21d EWM span 3→5 |
| S18-64/65/66 | **REVERTED** | — | FC funding_stability EWM chain (PBO regression) |
| S18-70 | keep | +0.0325 | FC funding_momentum double EWM (before+after diff) |
| S18-71/72 | keep | +0.0332 | CT recession_momentum VIX EWM span 3→5 |
| S18-73/74 | keep | +0.0335 | CT recession_momentum VIX EWM span 7→10 |
| S18-77 | keep | +0.0347 | CT recession_momentum DXY EWM span=5 before momentum |
| S18-79 | keep | +0.0358 | CT recession_momentum DXY EWM span 5→7 |
| S18-85 | keep | +0.0360 | TF oi_momentum pre-smooth raw OI (span=3) |

## Key Findings (S18)

### 1. PBO Diagnostic (CRITICAL)
- **CT funding_extreme 7d avg (S18-57)**: Causes PBO 0.250→0.750 (+0.500). ROOT CAUSE.
  Window shortening below 14d for funding_extreme creates IS-specific overfit in the
  contrarian gate. 14d is the correct avg window.
- **FC funding_stability EWM chain**: Adds PBO +0.125 even at span=3. Root cause:
  stability signal responds to funding regime changes; pre-smoothing amplifies the
  regime-specific periods that drive IS performance.
- **SAFE signals**: VIX EWM, DXY EWM, tsmom_21d EWM, oi_momentum EWM — all
  reduce cross-book correlation without inflating PBO.

### 2. DXY EWM Before Momentum (MAJOR FINDING — S18-77/79)
The single most impactful improvement: smoothing DXY (span=7) before computing 21d
log momentum for the CT recession_momentum signal.
- CT IC: +0.088 → +0.099 (+0.011)
- PBO: 0.250 → 0.125 (IMPROVED not degraded)
- Mechanism: DXY has daily macro events (FOMC, jobs report) that create spikes
  not representative of the 21d macro trend. EWM span=7 smooths these out.
- Stopped at span=7 (SUSPICIOUS_IC gate triggered at span=10: CT IC=0.101).

### 3. Progressive EWM Smoothing Pattern
Multiple signals benefit from EWM smoothing of raw inputs before derivative/pct_change:
- oi_momentum: pre-smooth OI span=3 + post-smooth span=10 (S18-85 + S18-35)
- DXY momentum: pre-smooth DXY span=7 before log(dxy/dxy.shift(21)) (S18-77/79)
- VIX z-score: smooth VIX span=10 before ts_standardize (S18-73/74)
- tsmom_21d: smooth 21d return span=5 before ts_standardize (S18-61)
- NOT: tsmom_7d (destroys short-term signal), mvrv window shortening beyond 84d

### 4. mvrv Percentile Rank Window
- Optimal: 84d (3 months) — captures recent cycle range
- Mechanism: shorter window makes MVRV rank relative to recent high/low, not the full
  history that includes bear market extremes
- SUSPICIOUS_IC gate stops us at 63d (slight IC gain but at the boundary)

### 5. CT funding_divergence EWM (S18-38)
Smoothing the 14d funding panel before XS ranking reduces daily rank-reversal turnover.
CT turnover improved from 6.76 to 6.33 over the session.

## Next Session Priorities (S19)
1. **TF Track 2**: With all 4 TF features at local optima, explore new feature candidates
   - Signal candidates: BTC dominance momentum, funding_rate_zscore (TF version different from CT)
   - Test whether short-side TF signals from xsmom work better at 28d horizon
2. **CT Track 2**: CT IC at 0.099 (approaching SUSPICIOUS_IC at 0.10)
   - Focus on reducing turnover (currently 6.33×) without IC cost
   - Test EWM on liquidation_cascade after sum (S17-8b was discarded at old architecture)
3. **FC Track 2**: FC IC still at 0.043 — largest improvement potential
   - VRP window experiments (span=504? span=756?)
   - funding_momentum with wider diff windows (35d, 42d?)
   - Composite-level: explore whether FC weight increase improves portfolio
4. **PBO monitoring**: Every Tier 3 check PBO. If PBO approaches 0.25 again, be conservative.
   The DXY+VIX EWM series improved PBO; these are the "safe" experiment types.
5. **Holdout readiness**: Sharpe 0.987 + PBO 0.125 + 100% CPCV positive is
   approaching readiness for holdout. Need ≥4 weeks paper trading first.
