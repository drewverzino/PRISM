# PRISM Deep Research Prompt — Improving Performance Post-Decay Diagnosis

## Context for the Researcher

PRISM is a systematic crypto long-short strategy running a 4-book architecture
(Trend-Follow Long, Trend-Follow Short, Contrarian Long, Contrarian Short) with
regime conditioning (Trending/Choppy/Stress) on a 5-asset universe (BTC, ETH, SOL,
AVAX, LINK). Weekly rebalance, 15% vol target, $20K NAV.

**The core problem we need solved:** Performance decay. The strategy's Sharpe ratio
has declined from ~3.0 in 2020-2021 to ~0.69 in the most recent quarter (Q4 2024-
Q1 2026). The decay is anatomically precise:

- TFL-1 (Time-Series Momentum, 7/14/28d blend): IC decayed from +0.159 to +0.059
  (p=0.006). The 28d window has crossed zero. **Momentum crowding.**
- TFL-2 (Cross-Sectional Momentum): IC decayed from +0.056 to **-0.072**. Now
  actively harmful. The alt/BTC rotation trade is broken.
- TFS (Trend-Follow Short): IC is IMPROVING (+0.030/yr)
- CTL (Contrarian Long): STABLE
- CTS (Contrarian Short): ROCK SOLID (IC +0.275, no decay)

We implemented adaptive IC-weighted component gating (Carver 2015 forecast
combination) which improved PBO from 0.250 to 0.125 (best ever) and reduced the
decay slope from -0.475 to -0.372 SR/yr, but the decay is still significant.

Template weight redistribution from TFL to CTS was attempted and FAILED — PBO
degraded from 0.250 to 0.500 (reverted). The template weights are load-bearing
infrastructure that cannot be optimized.

**Key constraints:**
- $20K-25K retail capital on Coinbase (spot longs) + Coinbase CFM nano perps (shorts)
- US-based (Binance/Bybit/OKX futures geo-blocked; Gate.io public API is accessible)
- Weekly rebalance frequency (Friday 16:00-18:00 ET)
- Parameter budget: 13/25 used (12 remaining)
- No CoinGlass paid tier (no leverage ratio data)
- Free data sources only: yfinance, Gate.io, CoinMetrics Community, Deribit public,
  Alternative.me, FRED, pytrends
- CPCV/PBO validation required for any change (PBO must stay <= 0.30)

---

## SECTION 1: Momentum Decay Remedies

The academic literature on momentum factor decay is substantial. I need specific,
implementable answers:

1. **What does the post-2020 academic literature say about cryptocurrency momentum
   decay specifically?** Has TSMOM alpha in crypto been documented as declining?
   Are there papers post-Dobrynskaya (2021) that quantify the decay rate? What
   horizon shifts are recommended?

2. **Momentum timing / dynamic momentum.** Barroso & Santa-Clara (2015) show that
   scaling momentum by its recent volatility improves performance in equities. Does
   this translate to crypto? Our autocorrelation scaling on TSMOM is a partial
   implementation — are there better scaling approaches documented in the literature?

3. **Idiosyncratic momentum.** Blitz, Huij & Martens (2011) decompose momentum into
   systematic and idiosyncratic components and show idiosyncratic momentum is more
   persistent. Is there a crypto analog? Could we decompose each asset's return into
   BTC-beta and idiosyncratic components, then apply TSMOM only to the residual?

4. **Momentum on alternative features (not price).** Instead of price momentum, what
   about momentum on:
   - Funding rate momentum (momentum of the funding rate itself)
   - Open interest momentum (rate of change of OI)
   - On-chain transaction volume momentum
   - Exchange inflow/outflow momentum
   Are there academic papers or practitioner reports documenting momentum on non-price
   crypto features?

5. **Adaptive momentum horizon selection.** Our TSMOM blends 7d/14d/28d with fixed
   weights (0.25/0.35/0.40). The 28d window IC has crossed zero. Rather than our
   current adaptive IC gating (which zeros the whole component), is there literature
   on dynamically selecting the optimal TSMOM horizon based on recent market
   microstructure? E.g., shorter horizons in high-vol regimes, longer in low-vol?

6. **Cross-sectional momentum alternatives.** XSMOM (our TFL-2) is broken. What
   cross-sectional signals in crypto are documented as persistent post-2022? Are
   there cross-sectional signals based on non-price features (e.g., rank assets by
   funding rate level, or by on-chain activity growth)?

---

## SECTION 2: Signal Diversification Beyond Momentum

7. **What FREE alternative data sources exist for crypto that have documented
   predictive power at weekly frequency?** Specifically:
   - On-chain metrics beyond MVRV/NUPL (which we already use)
   - Exchange flow data (is there a free source for exchange inflows/outflows?)
   - Stablecoin supply/flow data (USDT/USDC mint/burn events)
   - Whale transaction monitoring (free APIs?)
   - NFT market activity as a risk appetite proxy
   - DeFi TVL changes as a flow indicator

8. **Volatility risk premium (VRP) in crypto.** Our autoresearch tested DVOL-realized
   as a CTL scaler and it returned zero IC. But the implementation may have been too
   simple. Is there a better construction for crypto VRP? E.g., using options skew
   instead of ATM IV? What horizons are documented?

9. **Sentiment signals beyond Fear & Greed.** We use Alternative.me's F&G index.
   Are there more granular sentiment indicators available for free? E.g.:
   - Reddit/Twitter sentiment (free APIs with history?)
   - Crypto-specific sentiment indices
   - Stablecoin premium/discount (USDT-USD spread)
   - Kimchi premium (KRW BTC premium as a retail sentiment proxy)

10. **Order book imbalance / microstructure signals.** At weekly frequency, are there
    any documented predictive microstructure features in crypto? E.g., average
    bid-ask spread changes, order book depth asymmetry, trade flow imbalance?
    Are these available from free APIs?

---

## SECTION 3: Regime Detection Improvements

11. **What is the state of the art for crypto regime detection as of 2025-2026?**
    We use a 3-state HMM (Trend/Chop/Stress) on [return, 30d vol, 20d autocorr] +
    a rule-based classifier (ADX, vol ratio, breadth, funding). Are there better
    approaches documented? Specifically:
    - Jump-diffusion regime models (Bates 1996 adapted to crypto)
    - Online changepoint detection (Adams & MacKay 2007)
    - Clustering-based regime detection (k-means on feature windows)
    - Are neural network regime classifiers viable with n=2300 daily observations?

12. **Regime-adaptive position sizing.** Our exposure scalar is 1.0/0.80/0.40 for
    Trending/Choppy/Stress. The decay diagnosis showed Choppy SR=1.19 and Trending
    SR=2.66. Should the Choppy scalar be LOWER (saving risk budget for Trending)?
    Or is the current 0.80 already optimal? What does the literature say about
    optimal regime-conditional leverage?

13. **Transition probability exploitation.** Our HMM produces transition
    probabilities (P(Trending->Choppy), etc.). Are we using these optimally? The
    blender uses the posterior probabilities but not the transition matrix directly.
    Could we anticipate regime changes by monitoring transition probabilities?

---

## SECTION 4: Portfolio Construction Improvements

14. **Correlation-adjusted sizing in crypto.** We use Ledoit-Wolf on a 30-day
    rolling window with sqrt(N/(1+(N-1)*rho)) divisor. In crypto, correlations
    spike during crashes (correlation breakdown). Are there better estimators?
    - DCC-GARCH for time-varying correlations?
    - Shrinkage toward a factor model (BTC as the single factor)?
    - Minimum variance vs risk parity vs current vol-targeting?

15. **Dynamic vol targeting.** We target 15% always (with regime exposure scaling).
    What if the vol target itself adapted to the opportunity set? E.g., higher vol
    target when recent IC is high (more conviction), lower when IC is low. Is this
    documented in the systematic trading literature?

16. **Transaction cost optimization.** We rebalance weekly with no trade buffer
    beyond a 2% threshold. At tiered costs (BTC 10bps, LINK 40bps), is weekly
    rebalance optimal? Would biweekly or adaptive rebalance (only when signals
    change materially) reduce cost drag without losing alpha?

17. **Kelly criterion refinement.** We use a simplified Kelly sizing formula. The
    full Kelly with estimation error adjustment (fractional Kelly) is documented in
    the literature. What fraction is optimal for crypto with heavy tails (our GPD
    shape xi=0.709)?

---

## SECTION 5: Structural Architecture Questions

18. **Is 4 books still the right architecture?** The original design chose 4 books
    (TFL/TFS/CTL/CTS) based on 2x2 direction/style matrix. Given that TFL momentum
    is decaying while CTS contrarian is strong, should the architecture shift toward
    more contrarian books? E.g., a 5th book for "Momentum Regime Change" (detect
    when momentum breaks and position accordingly)?

19. **Signal combination methods beyond weighted average.** Our books use weighted
    averages (except CTS which uses min-of-components). Are there better combination
    methods documented for quant strategies? E.g.:
    - Bayesian model averaging
    - Stacking / meta-learning (use recent performance to weight models)
    - Copula-based combination
    - Our adaptive IC gating is a step in this direction — what's the next step?

20. **Rebalance frequency.** We're locked at weekly. But some signals (TFS at 3d
    horizon, funding rates at 8-hour frequency) are faster. Is there documented
    evidence that a split-frequency approach works in crypto? E.g., weekly for
    TFL/CTL, daily for TFS/CTS? What are the cost implications?

---

## SECTION 6: Execution and Practical Improvements

21. **Coinbase CFM nano perps — what is the actual liquidity and slippage?** The
    product launched mid-2025. Are there practitioner reports on fill quality?
    How does the spread compare to Binance/OKX perps? At what notional size
    does slippage become material?

22. **Funding rate carry optimization.** Our short positions on CFM perps earn
    (or pay) funding. Is there a way to optimize WHICH assets we short based on
    funding rate levels? E.g., preferentially shorting the asset with the highest
    funding rate (earning the most carry) when multiple assets have similar short
    signals?

23. **Tax-loss harvesting in crypto.** For a US retail account, crypto wash sale
    rules changed in 2025. Are there systematic approaches to tax-loss harvesting
    that can be integrated into a weekly rebalance system? What's the estimated
    annual benefit at $20K NAV?

---

## SECTION 7: Specific Implementation Questions

24. **What specific new signal components would you recommend adding to each book,
    given the constraint that they must use FREE data sources and pass IC > 0.02
    at their book's natural horizon?** Provide concrete formulas, not just concepts.

25. **Our adaptive IC gating uses 63-day Spearman IC with monthly refit. Is this
    optimal?** What does the literature say about:
    - Optimal IC estimation window length for n=2300 daily observations
    - Pearson vs Spearman vs Kendall for IC estimation in heavy-tailed distributions
    - Refit frequency (our 21d monthly vs weekly vs quarterly)
    - Should we use a shrinkage estimator for IC (e.g., James-Stein)?

26. **The performance decay slope is -0.372 SR/yr. If we do NOTHING, the strategy
    reaches Sharpe 0 in approximately 1.8 years (by mid-2028).** Is this a
    reasonable extrapolation, or does alpha decay follow a different functional
    form? (E.g., exponential decay to a floor rather than linear to zero?)
    What does the empirical literature on factor decay rates show?

---

## SECTION 8: What Would a Top Quant Firm Do?

27. **If Citadel/Two Sigma/AHL were running this exact strategy with the same
    signal set, what improvements would they prioritize?** Based on public
    information about their systematic trading infrastructure, what capabilities
    do they have that we don't? Specifically:
    - Alternative data (satellite, social media, blockchain analytics)
    - Execution (smart order routing, dark pools for crypto?)
    - Risk management (real-time factor exposure monitoring)
    - Signal research (ML-based feature engineering at scale)

28. **At what AUM does this strategy become viable as a standalone product vs. a
    portfolio component?** At $20K NAV with Sharpe 0.69 (v2 Q4), the dollar
    returns are ~$2,200/year. At what NAV level do the risk-adjusted returns
    justify the operational complexity? Consider: execution costs scale
    sub-linearly, data costs are fixed, time cost is fixed.

---

## What I Want from This Research

For each question, I need:
1. **Specific papers/sources** (author, year, journal) — not vague references
2. **Quantitative estimates** where possible (e.g., "momentum decay documented at
   -X% per year in crypto" or "VRP in crypto has Sharpe ~Y at Z horizon")
3. **Implementation feasibility assessment** — can this be done with our free data
   sources, $20K capital, and weekly rebalance constraint?
4. **Priority ranking** — which improvements have the highest expected Sharpe
   improvement per unit of implementation effort?
5. **Risks** — what could go wrong with each approach?

The goal is to identify the 3-5 highest-impact improvements that can be implemented
and validated (CPCV/PBO) within a single weekend research session.
