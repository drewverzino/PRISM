# PRISM Research Agenda — Alpha Squeeze

**Date:** 2026-04-04
**Baseline:** Full pipeline Sharpe 0.96, CAGR 15.8%, MaxDD -14.0%, PBO 0.250, CPCV 100%.
**Parameter budget:** 13/25 used, 12 free. Zero added across 66 experiments.
**Discipline:** Every question below must be evaluated through the Tier 1→2→3 pipeline.
PBO < 0.30 is the hard veto. No question is worth pursuing if it breaks OOS robustness.

---

## Category 1: Unused Data Sources

We fetch and store data that no signal book currently uses. Each of these is a
potential orthogonal alpha source with zero integration cost.

### 1.1 Fear & Greed Index as asymmetric regime gate
F&G index (1,461 rows, full coverage). Extreme fear (< 20) historically precedes
recoveries; extreme greed (> 80) precedes corrections. Can F&G extremes gate
CTL/CTS activation — boosting CTL in fear, boosting CTS in greed — without
adding a parameter? Test: binary gate (F&G < 20 → CTL activation threshold
relaxed from 2/4 to 1/4).

### 1.2 DVOL Volatility Risk Premium (VRP)
DVOL data exists (2,924 rows, BTC/ETH). Currently unused — replaced by VIX in
CTL-4. But VRP (implied vol - realized vol) is a crypto-native fear signal that
captures options market positioning. When VRP is high (IV >> RV), hedging demand
is extreme. Can DVOL VRP replace or complement VIX in CTL-4? How does it compare
to VIX at the 7d IC horizon?

### 1.3 TIPS 10Y real yield as macro headwind
TIPS 10Y (1,060 rows, weekday). Rising real rates compress crypto carry (risk-free
rate rises → opportunity cost of holding crypto increases). Is TIPS momentum (14d
or 30d change) predictive of crypto returns at any horizon? Could it complement
or replace recession probability in CTS-4?

### 1.4 Long/Short ratio as positioning signal
L/S ratio data (4,070 rows, starts Oct 2023). Session 5 exp 72 showed CTL-4
replacement improved IS but degraded CPCV by -13.3pp due to coverage gap. Two
questions: (a) Can we backfill to 2022 via CoinGlass? (b) If coverage is extended,
does L/S ratio extreme (> 2.0 = crowded longs, < 0.5 = capitulated) work as a
CTL/CTS activation gate?

### 1.5 Google Trends SVI as FOMO detector
Google Trends (209 rows, sparse weekly). The original CTS-4 spec called for
`-z(svi.pct_change(4), 52)` but it was replaced with recession probability.
4-week SVI momentum captures retail FOMO at cycle peaks. With weekly
interpolation and proper z-scoring, does SVI FOMO improve CTS IC at 28d? Can
it coexist with recession probability as CTS-5 (if budget allows)?

### 1.6 Breadth as trend health confirmation
`fs.breadth(ma_window=50)` exists in FeatureStore but is never called from any
signal book. Fraction of universe above 50d MA. High breadth = healthy trend
(TFL amplifier), low breadth = narrow market (TFL suppressor). Does breadth-
weighted TFL scoring improve IC vs. the current equal-weight approach?

### 1.7 Leverage ratio (requires CoinGlass activation)
Leverage ratio table exists but is empty (CoinGlass stub). Aggregate market
leverage captures margin health. Extreme leverage (>90th percentile) = short
squeeze risk (suppress CTS). Low leverage (<10th percentile) = dry powder
(amplify TFL). Is activating CoinGlass Hobbyist ($29/mo) worth the signal?

---

## Category 2: Signal Construction Improvements

### 2.1 TFS multi-confirm gate → IC-weighted blend
TFS uses a hard 4/4 gate (full strength) / 3/4 (50%) / ≤2 (zero). But TFS-1
(TSMOM) has the strongest 3d IC (0.067). Would replacing the gate with an IC-
weighted blend (0.50/0.30/0.20/0.15 weights) improve TFS contribution? The
concern: losing the false-positive protection of the multi-confirm gate.

### 2.2 CTS activation gate relaxation (3/4 → 2/4) with modulation
Session 5 exp 52 tested this and discarded it. But signal-agreement modulation
wasn't in place then. Now that CTS is suppressed to 40% when opposing other
books, the false-positive cost is lower. Does 2/4 activation pass PBO with
modulation active?

### 2.3 TFS autocorrelation scaling (already on TFL and CTS)
TFL uses autocorrelation scaling (amplify when trending). CTS uses inverse
autocorrelation (amplify when mean-reverting). TFS has neither. Since TFS is a
trend-reversal signal, does negative autocorrelation amplification (same pattern
as CTS) improve TFS IC at 3d?

### 2.4 Intra-book component horizon optimization
Each book blends components at fixed weights. But components have different IC
peaks: TFS-1 peaks at 3d, TFS-3 peaks at 14d. Would a multi-horizon blend
(compute separate 3d and 14d forecasts, then combine) capture more edge than
a single-horizon blend? Zero parameters if the horizons are fixed from IC
decay analysis.

### 2.5 Vol term structure as stress signal
We compute 7d, 14d, 21d, 30d Parkinson vol but never use the term structure
slope. `vol_7d / vol_30d > 1.5` = inverted vol curve = stress onset. Could this
replace or supplement the vol_ratio(30d/90d) in the rule-based regime classifier?

### 2.6 Liquidation cascade velocity
CTL-3 uses net long liquidation magnitude (with 2-day lag). But the *speed* of
the cascade matters — $50M liquidated in 1 hour vs. 1 day has different mean-
reversion dynamics. Can `dLiq/dt` (liquidation acceleration) improve CTL-3 timing?

### 2.7 Cross-asset contagion detection
BTC lead-lag works for TFL but fails for contrarian books. What about *contagion
detection*: when BTC drops >5% in 1 day, do alts follow within 1-3 days? If so,
CTL for alts could be gated on "BTC has already dropped and started recovering."

### 2.8 ETH/BTC ratio as relative value signal
ETH/BTC ratio trends and mean-reverts on different cycles than either asset
alone. Could ETH/BTC momentum or mean-reversion be a 5th signal component
for TFL or CTL, applied only to ETH?

---

## Category 3: Portfolio Construction

### 3.1 Conviction scoring v2 — meta-labeling
Current conviction is just `vol_stability^0.2` (~constant 0.92). The bet sizing
module (`src/portfolio/bet_sizing.py`) exists but the logistic regression model
couldn't predict above base rate with +12%/-6% barriers. Would different barrier
parameters (symmetric ±5%, or ±8%) produce a discriminative model? If P(success)
varies from 0.4 to 0.8 across regimes, conviction scaling could add +0.03-0.05
Sharpe.

### 3.2 Cost-aware position sizing
TFL turnover is 8.7x annually (~1% NAV/year in costs). Signal dampening failed
(small changes are informative). Alternative: in `constructor.py`, when
`|new_weight - old_weight| < threshold`, reduce the rebalance by a cost-
proportional factor. Not turnover dampening — cost acknowledgment. Does this
reduce round-trip costs without losing IC?

### 3.3 Regime-dependent leverage cap
Current cap: 2.0x gross leverage in all regimes. In Trending (Sharpe 2.4
within regime), could raising to 2.5x safely increase returns? In Stress
(exposure scalar already 0.40), could lowering to 1.5x reduce tail risk?
Test: regime-dependent cap with the same PBO/CPCV gates.

### 3.4 Marchenko-Pastur denoised correlation
Current diversification divisor uses raw rolling 30d correlation. For N=5
assets and T=30 observations, the correlation matrix is noisy. MP eigenvalue
cleaning shrinks noise eigenvalues toward zero, keeping only signal. Does
this improve the correlation-adjusted divisor's stability? 1 new parameter
(MP threshold, default 0.95 from literature).

### 3.5 Dynamic granularity filter
$50 minimum position at $20K NAV = 0.25% per position. At $10K NAV, this
becomes 0.50% — aggressive. At $50K, it's 0.10% — conservative. Should the
filter scale linearly with NAV? No new parameters if the formula is
`max($25, NAV * 0.0025)`.

### 3.6 Drawdown scaling sensitivity
Current: linear 1.0→0.0 over 0%→-30% DD. The -30% exit point has never been
hit (MaxDD is -14%). Is this the right range? Would -20% full exit (faster
recovery engagement) improve Calmar? Or would -40% (looser, more patience)
capture recoveries that -30% misses?

### 3.7 Asymmetric book sizing by regime
Signal-agreement modulation already suppresses shorts when they oppose longs.
But the opposite direction isn't explored: when CTS/TFS *agree* with TFL
(all bearish), should the short books get amplified beyond their template
weight? This would increase short conviction in confirmed downtrends.

---

## Category 4: Regime Classification

### 4.1 ADX threshold exploration
Current ADX > 28 for Trending classification. Crypto's baseline ADX may have
shifted post-2022. Does ADX 25 or 26 capture more legitimate trending days
without increasing false positives? This is exploratory, not parameter
optimization — document the finding in FROZEN_CONFIG.

### 4.2 HMM feature engineering
Current HMM features: [daily return, 30d vol, 20d autocorr]. The autocorrelation
feature is noisy at 20d. Would 30d autocorr be more stable? Would adding a 4th
feature (e.g., funding rate mean) help the HMM distinguish stress from choppy?

### 4.3 Regime persistence filter tuning
Current: 2-period persistence filter (regime must hold for 2 consecutive periods
before switching). Does 3-period persistence reduce regime whipsaw without
missing genuine transitions?

### 4.4 Stress regime expansion
Stress is only ~3% of observation days. Is this too rare to be useful? Would
relaxing the stress trigger (vol_ratio > 1.2 instead of 1.3) capture more
genuine stress periods and give the stress template weights (CTL 55%) more
opportunity to work?

### 4.5 Sub-regime granularity within Choppy
Choppy is 75% of days — the catch-all bucket. Within Choppy, are there sub-
regimes (range-bound vs. slowly drifting vs. volatile-flat) that would benefit
from different book weights? This is the biggest regime classification
opportunity by sample size.

---

## Category 5: Execution & Microstructure

### 5.1 Optimal rebalance timing within the weekly window
Current: Friday 16:00-18:00 ET. Is there intra-week seasonality in crypto that
would favor a different rebalance day? Monday (post-weekend accumulation)?
Wednesday (mid-week mean reversion)? This is data analysis, not backtesting.

### 5.2 Mid-week micro-rebalance for high-conviction signals
TFS IC peaks at 3d but we rebalance at 7d. If TFS 4/4 agreement fires on
Tuesday, the signal decays before Friday rebalance. Would a conditional
mid-week rebalance (only when TFS conviction > threshold) capture the 3d edge?
Cost: additional transaction costs. Benefit: capturing short-lived signals.

### 5.3 Slippage modeling by asset and time of day
Current: 12bps flat cost assumption. But SOL/LINK perps may have wider
spreads than BTC/ETH. Does asset-specific cost modeling (BTC: 5bps, ETH:
8bps, SOL: 15bps, LINK: 20bps) change optimal position sizing?

### 5.4 Funding rate as carry cost in position sizing
Short positions on perps pay/receive funding. In sustained positive funding
(longs pay shorts), the short leg earns carry. Should funding rate be included
in the position sizing formula as a cost/benefit adjustment?

---

## Category 6: Validation & Robustness

### 6.1 Walk-forward out-of-sample test
CPCV and PBO provide cross-validated OOS estimates, but they use randomized
splits. A true walk-forward test (train on 2022-2023, test on 2024; then
train on 2022-2024, test on 2025) would provide temporal OOS evidence. Do
results hold in chronological OOS?

### 6.2 Regime-conditional Sharpe decomposition
Current regime stability test: Sharpe in 4 quadrants (vol × trend). But which
regime drives the headline Sharpe? If >60% of P&L comes from one regime
(likely Trending, 21% of days), the strategy is regime-concentrated. How much
alpha comes from Choppy-regime positioning?

### 6.3 Bootstrap confidence intervals on Sharpe
194 weekly observations gives wide confidence intervals. What is the 95% CI on
Sharpe 0.96? If the lower bound is below 0.5, the result is statistically
indistinguishable from noise. Report this alongside the point estimate.

### 6.4 Sensitivity to universe changes
What happens if SOL is replaced by another alt (e.g., DOGE, MATIC, DOT)?
Does the strategy's edge depend on the specific 5 assets chosen, or is it
robust to universe composition?

### 6.5 Holdout readiness assessment
All validation gates pass. Paper trading hasn't started. Is now the right
time to touch the holdout? If not, what specific conditions must be met
first? Document the holdout protocol decision.

---

## Category 7: New Signal Families (Higher Risk)

### 7.1 On-chain flow signals (requires new data source)
Exchange inflows/outflows (Glassnode, $29/mo). Large exchange inflows =
selling pressure. Large outflows = accumulation. These are fundamentally
different from price/vol/funding signals. Orthogonal alpha potential is high
but requires paid subscription.

### 7.2 Options skew as sentiment signal (requires Laevitas)
Put/call ratio and 25-delta skew capture risk-aversion. Currently no options
data beyond DVOL. Laevitas ($99+/mo) provides skew and P/C for BTC/ETH.
Is the alpha worth the cost?

### 7.3 Stablecoin flow / supply as liquidity proxy
USDT/USDC supply changes track capital entering/leaving crypto. Rising
stablecoin supply = fresh capital = bullish for trend. Falling = liquidity
withdrawal = bearish. Available via DeFi Llama or Coin Metrics.

### 7.4 Whale wallet clustering
On-chain whale movements (large transfers, exchange deposits). Requires
specialized data (Nansen, Arkham). High cost, uncertain IC, but theoretically
orthogonal to everything else.

---

## Priority Ranking

**Tier A — Low effort, high confidence, test first:**
1. Fear & Greed asymmetric gating (1.1)
2. DVOL VRP signal (1.2)
3. Breadth as TFL confirmation (1.6)
4. TFS autocorrelation scaling (2.3)
5. Cost-aware position sizing (3.2)

**Tier B — Medium effort, good theoretical basis:**
6. CTS activation gate relaxation with modulation (2.2)
7. Vol term structure as stress signal (2.5)
8. Regime-dependent leverage cap (3.3)
9. Walk-forward OOS test (6.1)
10. Bootstrap confidence intervals (6.3)

**Tier C — Higher effort, uncertain payoff:**
11. Meta-labeling conviction v2 (3.1)
12. TIPS 10Y macro signal (1.3)
13. L/S ratio backfill and integration (1.4)
14. Drawdown scaling sensitivity (3.6)
15. Sub-regime granularity within Choppy (4.5)

**Tier D — Requires new data/infrastructure:**
16. Google Trends SVI (1.5, sparse data challenge)
17. Leverage ratio via CoinGlass (1.7)
18. On-chain flows via Glassnode (7.1)
19. Mid-week micro-rebalance (5.2)
20. Options skew via Laevitas (7.2)
