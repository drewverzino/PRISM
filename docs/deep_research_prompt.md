# Deep Research Prompt — PRISM Strategy

## Context

I'm building PRISM, a systematic crypto long-short strategy for a $10-25K retail account.
It trades BTC, ETH, SOL, AVAX, LINK weekly on Coinbase Advanced (spot longs) and
Coinbase CFM nano perpetual futures (shorts). The strategy uses 4 signal books
(trend-follow long, trend-follow short, contrarian long, contrarian short) conditioned
on a 3-state regime classifier (trending/choppy/stress). Current in-sample backtest:
Sharpe 0.96, CAGR 15.8%, MaxDD -14.0% over 2022-2025.

I need deep research on the following questions. For each, provide:
- The current academic consensus (with specific paper citations and years)
- Empirical evidence for/against
- Practical implementation considerations for a small crypto account
- Any recent developments (2024-2026) that change the conventional wisdom

---

## 1. Crypto Momentum Signal Design

### 1.1 Optimal TSMOM lookback windows for crypto
My strategy uses 7/14/28-day time-series momentum blended at 0.25/0.35/0.40 weights
(favoring longer lookbacks). This is based on Han, Kang & Ryu (2024).

- What do the latest studies say about optimal TSMOM lookback windows specifically
  for crypto? Has the optimal window shortened as the market matured?
- Is there evidence that the optimal window differs between BTC and altcoins?
- How does TSMOM performance vary across market regimes (trending vs. choppy)?
- Are there studies on multi-speed momentum (blending different lookbacks) vs.
  single-speed in crypto specifically?

### 1.2 Cross-sectional momentum in crypto
I use 21-day cross-sectional momentum (Liu, Tsyvinski & Wu 2022) weighted by
OI growth. Cross-sectional momentum in crypto is less studied than time-series.

- What is the latest evidence on cross-sectional momentum in crypto markets?
- Does cross-sectional momentum work with a universe as small as 5 assets?
- How does the factor structure of crypto (BTC dominance, alt beta) affect XSMOM?
- Are there better cross-sectional factors for crypto (e.g., size, volume, on-chain activity)?

### 1.3 Short-side momentum in crypto
Short-side crypto momentum earns significantly less than long-side (Dobrynskaya 2021).
My TFS book captures downtrends via negative TSMOM, funding rate decline, and DXY momentum.

- Has the short-side momentum anomaly changed with the introduction of regulated
  futures products (CME, CFM nano perps)?
- What does the academic literature say about the optimal holding period for crypto
  shorts (my TFS peaks at 3-day IC, not 7-day)?
- Is there evidence that DXY (dollar strength) is a genuine predictive factor for
  crypto returns, or is this a spurious correlation?
- How do funding rates interact with momentum signals? Does elevated funding predict
  reversals?

---

## 2. On-Chain Valuation Metrics

### 2.1 MVRV as a cycle indicator
I use fractionally-differenced MVRV (d=0.4) as the primary on-chain signal in
contrarian books. MVRV captures the ratio of market cap to realized value (cost basis).

- What are the latest studies on MVRV as a cycle timing tool?
- Does MVRV work for altcoins (SOL, AVAX, LINK), or is it BTC/ETH specific?
  My data only covers BTC/ETH via Coin Metrics.
- Is there a free or low-cost source for alt MVRV or equivalent on-chain metrics?
- How does fractional differentiation of MVRV compare to z-scoring or simple
  normalization? Are there studies on frac-diff applied to on-chain metrics?

### 2.2 NUPL and alternative on-chain metrics
I dropped NUPL (r=0.997 with MVRV after frac-diff). Are there on-chain metrics
that are genuinely orthogonal to MVRV?

- What on-chain metrics have predictive power for crypto returns beyond MVRV?
  (e.g., exchange flows, active addresses, hash rate, stablecoin supply)
- Which free data sources provide these metrics for BTC and ETH?
- Is the Coin Metrics Community tier sufficient, or is Glassnode ($29/mo) worth it
  for the additional metrics?

---

## 3. Regime Classification in Crypto

### 3.1 HMM for crypto regime detection
I use a 3-state diagonal Gaussian HMM on [daily return, 30d vol, 20d autocorr].
Monthly refit on 2-year rolling window.

- What does the literature say about optimal HMM specifications for crypto?
  (number of states, features, covariance type, refit frequency)
- Are there alternatives to HMM for crypto regime detection that work better?
  (e.g., change-point detection, online Bayesian methods, clustering)
- How does regime classification interact with the known non-stationarity of
  crypto markets?

### 3.2 Regime-conditional portfolio allocation
I use fixed template weights per regime (e.g., Trending: 55% TFL, 20% TFS, etc.).
These are locked from first principles.

- Is there academic support for fixed regime-conditional allocation vs.
  time-varying (adaptive) allocation?
- How sensitive are crypto strategy returns to regime classification accuracy?
- Are there papers on the "regime conditioning" approach specifically applied to
  crypto multi-strategy portfolios?

---

## 4. Portfolio Construction for Small Crypto Accounts

### 4.1 Position sizing with few assets
My portfolio has 5 assets with 15% vol target, using Carver-style position sizing
with a correlation-adjusted diversification multiplier.

- What does the literature say about optimal position sizing for concentrated
  crypto portfolios (N < 10)?
- Is the sqrt(N/(1+(N-1)*rho)) diversification formula appropriate for crypto's
  high and time-varying correlations?
- How should position sizing account for the asymmetric return distribution of
  crypto (positive skew, fat tails)?

### 4.2 Transaction cost modeling for crypto perps
I use 12bps round-trip as a flat cost assumption. CFM nano perps are relatively new.

- What are the actual expected execution costs for CFM nano perpetuals?
  (spread, slippage, funding rate carry)
- How do perp funding rates affect the total cost of carry for a long-short strategy?
- Is there academic work on optimal rebalance frequency for crypto strategies
  given realistic cost structures?
- How do transaction costs differ between BTC/ETH perps and altcoin perps
  (SOL, LINK)?

### 4.3 Drawdown management for crypto
I use linear drawdown scaling (1.0 at 0% DD → 0.0 at -30% DD). Crypto is known
for sharp drawdowns followed by V-shaped recoveries.

- What does the literature say about optimal drawdown management for crypto strategies?
- Is linear scaling optimal, or would convex/concave scaling better capture crypto's
  recovery dynamics?
- How do CPPI-style approaches compare to fixed drawdown scaling for crypto?

---

## 5. Validation and Overfitting Prevention

### 5.1 PBO and CPCV in crypto
I use Probability of Backtest Overfitting (PBO < 0.30) and Combinatorial Purged
Cross-Validation (CPCV N=6, k=2) as primary overfitting checks.

- Are PBO and CPCV well-suited for crypto's non-stationary, regime-switching
  return distributions?
- What purge/embargo periods are appropriate for weekly-rebalanced crypto strategies?
  I use 1 week each — is this sufficient?
- Are there newer validation techniques (post-2023) that improve on PBO/CPCV?

### 5.2 Statistical power with limited history
I have ~200 weekly observations (2022-2025). Minimum detectable Sharpe at 80% power
is ~1.0.

- What methods can increase statistical power with limited crypto history?
  (e.g., bootstrap, block bootstrap, stationary bootstrap)
- Is there academic work on how much crypto history is needed to make reliable
  Sharpe ratio inferences?
- How should I interpret a Sharpe of 0.96 with 200 observations — is this
  statistically meaningful?

---

## 6. Market Microstructure

### 6.1 Coinbase CFM nano perpetuals
CFM nano perps are relatively new (launched mid-2025). BTC nano = 1/100 BTC.

- What is the current state of CFM nano perpetual liquidity and market structure?
- How do CFM funding rates compare to Binance/OKX/Bybit perp funding rates?
- Are there any regulatory changes (CFTC) that could affect CFM perp availability
  for US retail traders?
- What is the expected longevity of this product? Is Coinbase committed to it?

### 6.2 Crypto market microstructure changes 2024-2026
- How has the approval of spot BTC and ETH ETFs changed crypto market microstructure?
- Has the growth of institutional crypto trading changed momentum/mean-reversion
  dynamics?
- Are there studies on how crypto market efficiency has evolved over time?

---

## 7. Specific Data Source Questions

### 7.1 Free alternatives for alt-coin on-chain data
MVRV is only available for BTC/ETH via Coin Metrics. I need equivalent metrics
for SOL, AVAX, LINK.

- What free APIs provide on-chain valuation data for Solana, Avalanche, Chainlink?
- Is there a standardized "MVRV equivalent" for proof-of-stake chains?
- Are there open-source tools or community projects that compute these metrics?

### 7.2 CoinGlass data quality and alternatives
CoinGlass Hobbyist ($29/mo) provides aggregate OI, liquidations, leverage ratio.
I'm considering activating this.

- What is CoinGlass's data quality reputation in the quant crypto community?
- Are there free alternatives that provide similar derivatives data?
- How far back does CoinGlass historical data go for SOL/AVAX/LINK?

### 7.3 Fear & Greed Index as a signal
Alternative.me's Fear & Greed Index is a composite of volatility, momentum,
social media, surveys, and BTC dominance.

- Is there academic evidence that the Fear & Greed Index predicts crypto returns?
- How is the index constructed, and which components drive it?
- Are the component weights known and stable over time?
- Is it truly orthogonal to price-based signals, or does it mostly capture
  the same information as volatility and momentum?

---

## 8. Strategy-Specific Academic Questions

### 8.1 Signal-agreement modulation
My key portfolio innovation: suppress short books to 40% when they oppose the
net direction of other books. This preserves OOS robustness (PBO unchanged)
while reducing long-short cancellation.

- Is there academic precedent for this type of directional agreement filter
  in multi-strategy portfolios?
- How does this relate to the "signal orthogonality" vs "signal confirmation"
  debate in factor investing?
- Are there papers on optimal suppression ratios (I use 40% — is there theory
  for what the right number is)?

### 8.2 CUSUM event gating for contrarian signals
I use a symmetric CUSUM filter on BTC daily returns (threshold 5%) to gate
contrarian signals. Only fire contrarian positions near CUSUM events (major
price dislocations).

- What does the literature say about CUSUM filters for trade timing in
  financial markets?
- Is the 5% threshold appropriate for crypto, given higher baseline volatility?
- Are there alternatives to CUSUM for identifying structural breaks in crypto
  (e.g., Bai-Perron, PELT)?

---

## Output Format

For each question, provide:
1. **Direct answer** with nuance (not a simple yes/no)
2. **Key citations** (author, year, journal/source, key finding)
3. **Practical recommendation** for my specific context ($10-25K crypto L/S)
4. **Confidence level** (high/medium/low) based on evidence quality
5. **Recency** — flag if the evidence is pre-2024 and may be outdated

Prioritize recent work (2024-2026) over older studies where available.
Flag any areas where the conventional wisdom may have shifted due to
crypto ETF approvals, regulatory changes, or market structure evolution.
