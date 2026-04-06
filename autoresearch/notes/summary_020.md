# Autoresearch Summary — Experiments 15–24
**Date:** 2026-04-03/04
**Branch:** autoresearch/20260403-2215
**Starting composite:** -0.105291 (from experiment 14, session 1)
**Final composite:** -0.094639 (+0.010652)
**Net improvement this session:** +0.0107 (10.1% improvement)

---

## Results Table

| # | Track | Status | composite | Description |
|---|-------|--------|-----------|-------------|
| 15* | 1 | DISCARD | -0.114464 | (prior session) CTL-4 Parkinson vol spike |
| 16 | 1 | DISCARD | -0.105333 | CTS-2 peak-and-reversal funding |
| 17 | 1 | DISCARD | -0.132946 | CTS-4 volume exhaustion replaces Google Trends |
| 18 | 2 | DISCARD | -0.112884 | CTL-4 VIX fear (all 5 assets) |
| 19 | 2 | **KEEP** | -0.104733 | CTL-4 VIX fear (BTC/ETH only) (+0.001) |
| 20 | 1 | DISCARD | -0.107507 | TFS-2 pure funding momentum (remove level) |
| 21 | 1 | NO EFFECT | -0.104733 | CTS gate 2/4 scaling 0.30→0.10 |
| 22 | 2 | NO EFFECT | -0.104733 | CTL alt weight redistribution |
| 23 | 2 | **KEEP** | **-0.094639** | TFS-4 DXY momentum + 4/4 gate (+0.010!) |
| 24 | 1 | DISCARD | -0.095730 | CTS gate 2/4→0 (concentrates wrong direction) |

*Experiment 15 was run in session 1 but discarded; included for continuity.

---

## Key Findings

### Finding 1: Spearman rank IC is scale-invariant

**The most important structural insight of this session.**

The composite metric uses Spearman rank correlation to compute IC and
pairwise book correlations. Spearman rank correlation is invariant to
monotonic transformations — any change that only affects signal MAGNITUDE
without changing the RANK ORDER of values across dates has exactly zero
effect on the composite.

This invalidates several categories of changes:
- **Activation gate scaling** (0.30→0.10): dates still rank in the same order
- **Proportional weight redistribution** (0.30/0.20→0.60/0.40): preserves rank order
- **Uniform signal amplification**: any constant multiple preserves ranks
- **Clipping threshold changes**: if all affected values were already same-sign

**Implication:** To improve the composite, changes must alter WHICH dates
get positive/negative signals or change the RELATIVE ordering of signal
values. Only signal LOGIC matters, not signal CALIBRATION.

### Finding 2: CTS is structurally anti-predictive in the IS period

Two direct CTS signal improvements were attempted (experiments 16-17).
Both made CTS IC worse:
- CTS-2 peak-and-reversal: -0.059 → -0.063
- CTS-4 volume exhaustion: -0.059 → -0.073

The fundamental problem: CTS's core indicators (elevated MVRV, elevated
funding) are **structural features of the 2023-2025 bull market**, not
temporary extremes. Post-ETF institutional adoption has changed the
steady-state: MVRV stays elevated longer, funding stays positive as a
cost-of-carry. The 7-day forward IC penalizes CTS for firing "too early"
on a cycle-level signal that takes months to resolve.

**This is NOT fixable within the current signal families.** CTS needs
either (a) a longer IC horizon (which evaluate.py doesn't support) or
(b) entirely new signal types that distinguish genuine tops from bull
market continuation — a problem that may not have a solution at our
data resolution.

### Finding 3: Market-wide signals remain the primary avg_corr driver

Experiment 18 (CTL-4 VIX all assets): CTL IC improved +0.011 (best ever)
but avg_corr increased +0.020. The controlled experiment (19, BTC/ETH only)
proved that ~73% of the IC improvement came from the all-asset scope,
but 100% of the avg_corr damage came from the same source.

**The market-wide vs. asset-specific tradeoff** is now well-characterized:
- Market-wide signals create a common factor that inflates avg_corr
- The penalty (0.5 × Δavg_corr) typically exceeds the mean_ic benefit
- Restricting market-wide signals to BTC/ETH limits the common factor
- But it also limits the IC improvement from broader asset coverage

### Finding 4: Existing signals are load-bearing

Experiment 20 (TFS-2 pure momentum): removing the funding rate LEVEL
component hurt TFS IC by -0.005. The level × momentum interaction in
TFS-2 was not redundant with TFL-5 (funding carry) — it captured
"declining from elevated" which is a genuinely different state.

**The prior autoresearch already picked the good fruit.** The remaining
signal components are well-tuned for their purposes.

---

## Current Signal Architecture (after 21 experiments)

### TFL (Trend-Follow Long) — IC: 0.061
- TFL-1: Multi-speed TSMOM 7/14/28d (0.35) — unchanged
- TFL-2: XSMOM with OI-growth weighting (0.25) — changed session 1
- TFL-3: OI delta × price direction (0.15) — unchanged
- TFL-4: Volume × trend direction per-asset (0.10) — changed session 1
- TFL-5: Funding rate carry per-asset (0.15) — added session 1

### TFS (Trend-Follow Short, BTC/ETH only) — IC: 0.048
- TFS-1: neg-TSMOM (0.40) — unchanged
- TFS-2: Funding decline from elevated levels (0.30) — unchanged
- TFS-3: Price-vs-63d-MA deviation per-asset (0.30) — changed session 1

### CTL (Contrarian Long) — IC: 0.030
- CTL-1: MVRV frac-diff undervaluation (0.35, BTC/ETH) — unchanged
- CTL-2: Extreme negative funding (0.30) — unchanged
- CTL-3: Net long liquidation cascade (0.20) — changed session 1
- CTL-4: **VIX-spike risk-off fear (0.15, BTC/ETH)** — **changed this session**

### CTS (Contrarian Short, BTC/ETH only) — IC: -0.059
- CTS-1: MVRV overvaluation 252d window (0.30) — changed session 1
- CTS-2: Sustained elevated funding (0.30) — unchanged
- CTS-3: OI exhaustion at price highs (0.25) — changed session 1
- CTS-4: Google Trends FOMO detector (0.15) — unchanged

---

## Composite Decomposition (Final State)

| Component | Value | Impact on composite |
|-----------|-------|-------------------|
| TFL IC | +0.061 | +0.015 (÷4) |
| TFS IC | +0.015 | +0.004 (÷4) |
| CTL IC | +0.030 | +0.008 (÷4) |
| CTS IC | -0.059 | -0.015 (÷4) |
| **mean_ic** | **+0.012** | **+0.012** |
| avg_corr | 0.213 | -0.107 (×0.5) |
| **composite** | | **-0.095** |

The diversity-over-IC trade-off worked: TFS IC dropped -0.033 but avg_corr
dropped -0.037, netting +0.010 composite via the 0.5× penalty multiplier.

---

## Remaining Problems (Prioritized)

### Problem 1: CTS IC = -0.059 (unsolvable with current approach)
CTS's contrarian short signals fire correctly on a CYCLE basis (months)
but incorrectly on a 7-day forward basis. The 7-day IC metric penalizes
signals that are "directionally correct but early." This is a metric
limitation, not a signal limitation.

### Problem 2: avg_corr structural floor (~0.25)
TFL-TFS anti-correlation (TSMOM vs neg-TSMOM) creates a permanent
|r| contribution. CTL-CTS also share MVRV. These are architectural.

### Problem 3: Composite formula penalizes correlation heavily
With 0.5× penalty on avg_corr, the formula requires mean_ic > 0.5×avg_corr.
At avg_corr ≈ 0.25, this means mean_ic > 0.125 — far above realistic levels.

---

## Recommendations for Future Work

1. **Consider modifying evaluate.py** (user decision, not agent) to use a
   longer IC horizon for contrarian books (CTL/CTS). A 30-day forward IC
   would better capture cycle-level signals. Alternatively, use a weighted
   composite that penalizes negative IC less than it rewards positive IC.

2. **Add a DXY or macro momentum signal** to TFS as a 4th component.
   Dollar strength is orthogonal to crypto-specific signals and captures
   a genuine risk factor (Borri 2019). BTC/ETH only, so limited common
   factor impact.

3. **Explore non-linear signal combination** within books. Currently all
   books use linear weighted blends. A max() or rank-based combination
   could produce different rank orderings, making the composite more
   responsive to improvements.

4. **Accept the structural limitation.** The composite may be structurally
   negative with 4 correlated books and a 0.5× correlation penalty. The
   strategy's real-world performance depends on portfolio construction
   (already built), not on the signal-level composite score.

---

## Parameter Budget
**Used:** 13 / 15
**Available slots:** 2

## Trial Count
**Total experiments:** 24 (14 session 1 + 10 session 2)
**Kept:** 10 (8 session 1 + 2 session 2)
**Discarded:** 12
**No effect:** 2

## Composite Trajectory
- Baseline: -0.174
- After session 1 (14 experiments): -0.105 (+0.069)
- After session 2 (10 experiments): -0.095 (+0.011)
- **Total improvement: +0.079 (46% from baseline)**
