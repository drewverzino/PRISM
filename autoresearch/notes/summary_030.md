# Autoresearch Summary — Experiments 25–34
**Date:** 2026-04-04
**Branch:** autoresearch/20260404-0130
**Starting composite:** -0.094639 (from experiment 23, session 2)
**Final composite:** +0.008584 (+0.103223)
**Net improvement this session:** +0.103 (109% improvement, composite flipped positive)

---

## Results Table

| # | Track | Status | Composite | Description |
|---|-------|--------|-----------|-------------|
| 25 | 2 | **KEEP** | -0.075390 | CTS-4 recession prob momentum replaces DVOL complacency |
| 26 | 2 | DISCARD | -0.082931 | CTS-2 TIPS yield replaces sustained funding |
| 27 | 2 | DISCARD | -0.104758 | CTL-3 F&G sentiment velocity (all assets) |
| 28 | 2 | DISCARD | -0.097144 | CTL-3 F&G sentiment velocity (BTC/ETH only) |
| 29 | 2 | DISCARD | -0.075717 | CTS min()→weighted avg combination |
| 30 | 2 | **KEEP** | -0.065503 | CTS-1 MVRV decline gating |
| 31 | 2 | **KEEP** | -0.049801 | CTS-2 funding decline gating |
| 32 | 2 | **KEEP** | -0.012469 | CTL-1 MVRV recovery gating |
| 33 | 2 | DISCARD | -0.013063 | CTL-2 z-score recovery gating |
| 34 | 2 | **KEEP** | **+0.008584** | TFS-1 momentum reversal gating |

---

## Key Finding: The Transition Gating Pattern

**The most impactful discovery in 34 experiments of autoresearch.**

Level-based signals in contrarian and short books (CTL/CTS/TFS) are
fundamentally mismatched with the 7-day evaluation horizon because
they fire PERSISTENTLY during market regimes:
- "MVRV is elevated" fires for months during bull markets
- "Funding is elevated" fires for weeks during crowded positioning
- "MVRV is depressed" fires for months during bear markets
- "Momentum is negative" fires throughout downtrends

These persistence patterns cause two problems:
1. **Anti-predictive IC**: The signal fires early and stays on during regime
   continuation, penalized at 7d horizon when price keeps moving against it.
2. **High cross-book correlation**: Persistent signals fire on many of the
   same days across books, inflating avg_pairwise_corr.

**The fix: transition gating.** Gate each level signal by its own DIRECTION
CHANGE. This converts persistent level signals into event-driven transition
signals that fire only at the actual regime change:

| Signal | Before | After | IC Change | avg_corr impact |
|--------|--------|-------|-----------|-----------------|
| CTS-1 | MVRV elevated | MVRV elevated AND declining | -0.011→+0.022 | -0.004 |
| CTS-2 | Funding persistently elevated | Funding elevated AND declining | +0.022→+0.074 | -0.005 |
| CTL-1 | MVRV depressed | MVRV depressed AND recovering | 0.025→0.024 | -0.075(!) |
| TFS-1 | Momentum negative | Momentum positive→negative | 0.015→0.048 | -0.025 |

Total composite impact: -0.094639 → +0.008584 (+0.103)

The mechanism is the same in all four cases: the transition gate fires
at the actual regime change (not during the regime), which is:
1. Better timed for 7d forward returns
2. Sparse and event-driven, reducing cross-book temporal overlap

---

## What Failed and Why

### Market-wide signals (experiments 26–28)
Three experiments tried adding market-wide macro signals:
- TIPS real yield momentum (experiment 26): correlated with DXY (TFS-4)
- F&G sentiment velocity, all assets (experiment 27): common factor, avg_corr +0.061
- F&G sentiment velocity, BTC/ETH only (experiment 28): still correlates via price path

**Root cause:** Market-wide signals share temporal patterns with price momentum
(TSMOM in TFL/TFS). Even when restricted to BTC/ETH, the correlation with
the price-driven components of other books exceeds the diversity benefit.

**Exception:** Recession probability (experiment 25) worked because it
operates at monthly frequency, genuinely orthogonal to daily crypto signals.

### Combination method change (experiment 29)
min()→weighted average in CTS produced near-identical results.
**Root cause:** The 3/4 activation gate zeros most days. On active days,
the ranking between min() and weighted-avg is similar because one component
usually dominates clearly.

### CTL-2 z-score gating (experiment 33)
Marginal negative (-0.001). CTL-2 already had a recovery filter (.diff(7)>0).
The z-score approach was more adaptive but didn't provide enough improvement
to overcome the slight avg_corr increase.

---

## Tier 3 Portfolio Validation (after 5th keep)

| Metric | Value | Target | Status |
|--------|-------|--------|--------|
| Sharpe | 0.741 | 0.6–1.2 | **PASS** |
| CAGR | 15.7% | 8–20% | **PASS** |
| Max DD | -19.6% | 20–35% | **PASS** |
| Realized vol | 19.6% | ~15% | Slightly high |
| Calmar | 0.798 | — | Healthy |
| CPCV % positive | 73.3% | >=60% | **PASS** |
| CPCV mean Sharpe | 0.855 | — | Strong |
| PBO | 0.250 | <0.30 | **PASS** |

All validation gates pass. The strategy produces meaningful positions
with ~20% realized volatility (vs ~5% before signal improvements).

---

## Composite Decomposition (Final State)

| Component | Value | Impact on composite |
|-----------|-------|-------------------|
| TFL IC | +0.062 | +0.015 (÷4) |
| TFS IC | +0.048 | +0.012 (÷4) |
| CTL IC | +0.024 | +0.006 (÷4) |
| CTS IC | +0.074 | +0.019 (÷4) |
| **mean_ic** | **+0.052** | **+0.052** |
| avg_corr | 0.087 | -0.043 (×0.5) |
| **composite** | | **+0.009** |

All four books now have positive IC. CTS (formerly -0.059) is now
the strongest book at +0.074.

---

## Composite Trajectory

- Baseline (experiment 1): -0.174
- After session 1 (14 experiments): -0.105 (+0.069)
- After session 2 (10 experiments): -0.095 (+0.011)
- After session 3 (10 experiments): **+0.009 (+0.103)**
- **Total improvement from baseline: +0.183 (composite sign flipped!)**

---

## Parameter Budget
**Used:** 13/25. No parameters added this session.
All improvements came from signal LOGIC changes (transition gating),
not from adding parameters.

## Trial Count
**Total experiments:** 34 (14 session 1 + 10 session 2 + 10 session 3)
**Total kept:** 15 (8 + 2 + 5)
**Total discarded:** 17
**No effect:** 2
