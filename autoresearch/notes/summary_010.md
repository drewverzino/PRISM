# Autoresearch Summary — Experiments 1–10
**Date:** 2026-04-03
**Branch:** autoresearch/20260403-1854
**Baseline composite:** -0.173769
**Current composite:** -0.126065
**Net improvement:** +0.047704 (+27%)

---

## Results Table

| # | Track | Status | composite | Description |
|---|-------|--------|-----------|-------------|
| 1 | 2 | DISCARD | -0.212443 | CTL-4 DVOL → Fear&Greed extreme |
| 2 | 1 | DISCARD | -0.175005 | TFL-3 sign→z-score |
| 3 | 2 | **KEEP** | -0.169693 | TFL-5 funding rate carry (+0.004) |
| 4 | 1 | DISCARD | -0.172321 | TFS-2 diff 7→14 days |
| 5 | 2 | DISCARD | -0.251419 | CTL-4 negative TSMOM reversal |
| 6 | 1 | **KEEP** | -0.168562 | CTL-3 net long liquidation (+0.001) |
| 7 | 2 | DISCARD | -0.185462 | CTS-3 L/S ratio momentum |
| 8 | 1 | **KEEP** | -0.153225 | TFL-2 OI-growth weighting (+0.015) |
| 9 | 1 | **KEEP** | -0.142855 | TFL-4 volume-trend replaces breadth (+0.010) |
| 10 | 1 | **KEEP** | -0.126065 | TFS-3 asset-specific price-vs-63d MA (+0.017) |

---

## Key Findings

### Pattern 1: Market-wide signals are the enemy of diversity (avg_corr)

**The dominant structural problem:** avg_corr = 0.357 at baseline; now 0.289.
The composite formula `mean_ic - 0.5 * avg_corr` has a 0.5 penalty on correlation.
At baseline, the penalty (0.178) overwhelmed mean_ic (0.005) by 35×.

**Market-wide signals** (same value for all N assets on a given day) create an artificial
common factor shared across books. The pairwise book correlation is computed per-asset.
When TFL-4 (breadth) and TFS-3 (breadth) both use the same market-wide signal,
|r(TFL, TFS)| is inflated because they share a common component.

**The fix:** Replace market-wide signals with asset-specific equivalents.
Experiments 8, 9, 10 all used this approach and all were KEPT:
- TFL-2: mcap-inverse weighting → OI-growth weighting (daily-varying, per-asset)
- TFL-4: % above 50d MA (same for all) → volume × trend direction (per-asset)
- TFS-3: % above 20d MA (same for all) → price vs 63d MA deviation (per-asset)

### Pattern 2: Anti-correlation is as harmful as positive correlation

**The `abs(r)` trap (experiment 5):** avg_pairwise_corr uses `abs(r)`.
Adding a signal that is ANTI-correlated with another book (r = -0.8) is EQUALLY
penalized as adding a positively correlated signal (r = +0.8).
The target is r ≈ 0 (orthogonality), not r < 0.

This invalidated the naive hypothesis "opposite signals reduce correlation."
CTL-4 negative TSMOM reversal made avg_corr explode 0.346→0.483.

### Pattern 3: Asset-specific signals dramatically improve IC

TFS-3 was the clearest demonstration:
- Market-wide breadth: IC = -0.009 (consistently wrong in bull IS period)
- Asset-specific MA deviation: IC = +0.048 (correctly identifies per-asset downtrends)

The market-wide breadth was often "deteriorating" even when specific assets (BTC, ETH)
were above their individual MAs. The asset-specific signal fires only when THAT asset
is genuinely in a downtrend, removing the false positives.

### Pattern 4: Small IC improvements can be outweighed by avg_corr changes

Experiment 2 (TFL-3 sign→z-score): TFL IC improved +0.004 but avg_corr increased +0.005.
Net composite change: -0.001 (discard). This shows that increasing redundancy within
TFL (making it more purely momentum-based) hurts more than improving IC helps.

The optimization target is COMPOSITE, not IC alone.

---

## Current Signal Architecture (after 10 experiments)

### TFL (Trend-Follow Long)
- TFL-1: Multi-speed TSMOM 7/14/28d blend (0.35 weight) — unchanged
- TFL-2: XSMOM with OI-growth weighting (0.25) — **changed iter 8**
- TFL-3: OI delta × price direction (0.15) — unchanged
- TFL-4: Volume × trend direction per-asset (0.10) — **changed iter 9** (was breadth)
- TFL-5: Funding rate carry per-asset (0.15) — **added iter 3**

### TFS (Trend-Follow Short, BTC/ETH only)
- TFS-1: neg-TSMOM (0.40) — unchanged
- TFS-2: Funding decline from elevated levels (0.30) — unchanged
- TFS-3: Price-vs-63d-MA deviation per-asset (0.30) — **changed iter 10** (was breadth)

### CTL (Contrarian Long)
- CTL-1: MVRV frac-diff undervaluation (0.35) — unchanged
- CTL-2: Extreme negative funding (0.30) — unchanged
- CTL-3: Net long liquidation cascade (0.20) — **changed iter 6** (now uses liq_long - liq_short)
- CTL-4: DVOL VRP fear spike (0.15) — unchanged

### CTS (Contrarian Short, BTC/ETH only)
- CTS-1: MVRV frac-diff overvaluation (0.30) — unchanged
- CTS-2: Sustained high funding (0.30) — unchanged
- CTS-3: Leverage crowding index L/S (0.25) — unchanged
- CTS-4: Google Trends FOMO × trend gate (0.15) — unchanged

---

## Remaining Problems

### Problem 1: CTS IC = -0.063 (dominant drag on mean_ic)
CTS predicts short. In the 2022-2025 IS period (mostly bull 2023-2025), CTS fires
frequently but the market continues up. Fixing CTS IC from -0.063 → 0 would raise
mean_ic from 0.018 → 0.034 and composite from -0.126 → -0.109.

Root cause: the ≥2/4 activation gate may not be restrictive enough during persistent
bull markets. MVRV can stay elevated for years (institutional dampening post-ETF),
causing CTS-1 to fire persistently in error.

### Problem 2: avg_corr = 0.289 (penalty = 0.145 vs mean_ic = 0.018)
The correlation penalty still dominates. Key remaining market-wide signals:
- CTS-4 Google Trends: same signal for both BTC and ETH (minor)
- TFL-TFS pairwise: TFL-1 (TSMOM) and TFS-1 (neg-TSMOM) are anti-correlated by construction.
  This is the hardest pair to decouple.

### Problem 3: avg_corr theoretical floor
TFL-TFS anti-correlation (from TSMOM vs neg-TSMOM) provides a structural floor on
avg_corr that's hard to overcome without changing the fundamental architecture.
Estimated TFL-TFS |r| contribution: ~0.05-0.10 out of the 0.289 total.

---

## Next Phase Priorities (Experiments 11-20)

1. **CTS improvement** (high priority, high impact): Make CTS more selective.
   Options: tighten activation gate, add uptrend requirement to CTS-2, replace CTS-3.

2. **Further avg_corr reduction** (medium priority):
   - CTS-4 asset-specific trend gate (ETH uses ETH trend, not BTC)
   - TFL-1 TSMOM weight reduction with non-momentum replacement

3. **CTL-4 broader fear signal** (medium priority):
   - Replace DVOL (BTC/ETH only) with ATR-based fear (all assets)
   - Would activate CTL's 4th component for alts (SOL/AVAX/LINK)

4. **TFS activation threshold** (low priority):
   - TFS multi-confirm gate change: require TFS-3 to show a minimum severity threshold
     before counting as "active" toward the 3/3 gate.

---

## Parameter Budget
**Used:** 13 / 15
**Available slots:** 2 (can add 2 new parameters if experiments warrant)

## Track Distribution
- Track 1 (Signal Improvement): 7 experiments (2 discarded, 5 kept)
- Track 2 (Signal Expansion): 3 experiments (3 discarded, 0 kept)
- Note: track rotation rule (max 3 consecutive) has not been triggered.
