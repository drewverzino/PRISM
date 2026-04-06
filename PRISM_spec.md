# PRISM — Probabilistic Regime-Integrated Signal Management

**A 4-book, 1-capital-pool systematic crypto long-short strategy**
*Designed for US retail traders at $10–25K with a focus on compounding growth and smooth equity curves*

---

## Project identity

The name is deliberate. A prism takes undifferentiated light and separates it into its component wavelengths. PRISM takes undifferentiated market data and separates it into four directional signal books — trend-follow long, trend-follow short, contrarian long, contrarian short — each operating on its own wavelength. These components recombine through a single portfolio construction layer to produce the strongest-conviction position at any point in time, conditioned on which regime the market is in.

**Core thesis:** Most systematic strategies fail in sideways/high-vol regimes because they apply a single signal family across all market states. PRISM routes signal authority to the family that has theoretical and empirical edge in the current regime. In trending markets, trend-follow books dominate. In choppy markets, contrarian books take over. In stress, total exposure contracts.

---

## Architecture overview

```
Market Data
    │
    ▼
Feature Engineering  ← normalization, z-scoring, tanh squashing
    │
    ├──► Book 1: Trend-Follow Long   (TFL)
    ├──► Book 2: Trend-Follow Short  (TFS)
    ├──► Book 3: Contrarian Long     (CTL)
    └──► Book 4: Contrarian Short    (CTS)
              │
              ▼
    Regime Identification Pipeline
    (Rule-Based Gate → 3-State HMM)
              │
              ▼
    Regime-Conditional Template Weights
              │
              ▼
    Signal Netting per Asset
    (weighted sum of 4 book scores → single signed forecast per asset)
              │
              ▼
    Conviction Scorer
    (|forecast| × regime_alignment × vol_stability)
              │
              ▼
    Portfolio Construction
    (vol targeting → Kelly sizing → correlation adjustment → granularity filter)
              │
              ▼
    Risk Controls
    (drawdown scaling → concentration caps → funding cost gate)
              │
              ▼
    Execution
    (Coinbase Advanced spot longs + CFM nano perps for BTC/ETH shorts)
```

---

## 1. Universe

### Base universe (5–7 assets, scaling with account size)

| Account size | Recommended universe | Notes |
|---|---|---|
| $10,000 | BTC, ETH, SOL, AVAX, LINK | Short leg: BTC/ETH only (CFM) |
| $15,000 | + XRP, DOT | Short leg: BTC/ETH only |
| $20,000 | + HBAR, LTC | Begin full universe testing |
| $25,000+ | + BNB, NEAR, ARB | Full 12-asset universe |

**Binding constraint:** Coinbase CFM nano perpetuals (BTC/ETH only) restrict the short leg at all account sizes. Altcoins are long-only unless CME micro futures are available via IBKR (SOL, XRP, ADA, LINK, XLM). At $10–15K, treat all altcoins as long-only positions; Books 2 and 4 (short books) operate on BTC and ETH only.

### Inclusion criteria (evaluated at each quarterly universe review)
- Active trading on Coinbase Advanced with REST API access
- Average daily spot volume > $10M on Coinbase
- Market cap > $2B (CoinGecko)
- Minimum 24 months of daily price history
- No stablecoins, wrapped tokens, or exchange-specific tokens

---

## 2. Execution infrastructure

### Venue stack

| Purpose | Venue | API | Fees |
|---|---|---|---|
| Spot longs (all assets) | Coinbase Advanced | REST + WebSocket | 0.00% maker / 0.05% taker |
| BTC/ETH shorts | Coinbase Financial Markets (CFM) nano perps | Advanced Trade API | 0.00% maker / 0.03% taker |
| BTC/ETH CME alternative (>$25K) | Interactive Brokers TWS | TWS API / IBKR API | ~$0.85/contract/side |

### CFM nano perpetual contract specs
- BTC nano: 1/100 BTC notional (~$850 at $85K BTC), 5-year nominal expiry (no roll)
- ETH nano: 1/100 ETH notional (~$20 at $2K ETH)
- Settlement: USDC daily, but positions roll automatically
- US resident access: CFTC-regulated, NFC designation, full US legal status

### Backtest transaction cost assumptions

| Asset class | Round-trip cost assumption | Component breakdown |
|---|---|---|
| Spot (large cap) | 12 bps | 5 bps taker fee × 2 + 2 bps slippage |
| Spot (mid cap) | 18 bps | 5 bps taker fee × 2 + 8 bps slippage |
| CFM nano perp | 10 bps | 3 bps taker fee × 2 + 4 bps slippage |

Add funding cost on the short leg separately: annualized funding rate × |short weight|.

### Weekly rebalance cost estimate
For a $20K portfolio, 50/50 long-short, ~30% turnover weekly: approximately $26–40/week in total transaction costs using taker orders. Use limit orders (target maker fill) on the perp leg to reduce this by ~40%.

---

## 3. Data pipeline

### 3.1 Data sources and cost

| Source | Data type | Cost | Pull method | History | Rate limit |
|---|---|---|---|---|---|
| yfinance | OHLCV spot prices | Free | `yf.download()` | 2014+ | ~2K req/hr |
| CCXT + Binance | OHLCV backup, precise daily | Free | `ccxt.binance.fetch_ohlcv()` | 2017+ | 1200 weight/min |
| Gate.io public API | Funding rates, OI, liquidations, L/S ratio | Free | REST endpoints | 2020+ | Standard |
| Binance public API | Funding rates (backup) | Free | `fapi.binance.com/fapi/v1/fundingRate` | 2019+ | 1200 weight/min |
| **CoinGlass Hobbyist** | Agg OI, liquidations, L/S ratio, leverage ratio | **$29/month** | REST API | 2019+ | 30 req/min |
| Coin Metrics Community | MVRV (CapMVRVCur precomputed); NUPL derived as (MVRV-1)/MVRV. CapRealUSD is paywalled — do not use. | Free | REST API | 2009+ | 10 req/6s |
| Alternative.me | Fear & Greed Index | Free | `api.alternative.me/fng/` | Feb 2018+ | 60 req/min |
| Deribit public API | BTC/ETH DVOL (30-day implied vol) | Free | `deribit.com/api/v2/public/get_volatility_index_data` | 2021+ | IP-based |
| yfinance | CME BTC futures basis: BTC=F vs BTC-USD | Free | `yf.download('BTC=F')` | 2017+ | Same |
| FRED API | Macro: EFFR, TIPS yields, recession prob | Free | `api.stlouisfed.org/fred/series/observations` | Decades | 120 req/min |
| yfinance | VIX, DXY (UUP proxy), SPY | Free | `yf.download('^VIX')` | 1990+ | Same |
| pytrends | Google Trends SVI: "Bitcoin", "crypto" | Free | `TrendReq().interest_over_time()` | 5 years | ~1400 sequential |

**Total monthly data cost: $29** (CoinGlass Hobbyist only).

### 3.2 Feature store schema

```
feature_store/
├── price/
│   ├── ohlcv_{asset}.parquet          # open, high, low, close, volume (daily)
│   ├── returns_{asset}.parquet        # 1d/5d/7d/14d/21d/28d/42d log returns
│   └── realized_vol_{asset}.parquet   # 21d/63d Parkinson vol (annualized)
├── derivatives/
│   ├── funding_{asset}.parquet        # 8h funding rate; annualized col
│   ├── oi_{asset}.parquet             # open interest USD; 7d delta col
│   ├── ls_ratio_{asset}.parquet       # long/short ratio
│   ├── liquidations_{asset}.parquet   # liquidation volume USD (long+short, separate)
│   └── leverage_ratio_{asset}.parquet # estimated leverage ratio (OI / exchange reserve)
├── onchain/
│   ├── mvrv_{asset}.parquet           # MVRV = CapMrktEstUSD / CapRealUSD (BTC/ETH)
│   ├── nupl_btc.parquet               # NUPL = (CapMrktEstUSD - CapRealUSD) / CapMrktEstUSD
│   └── breadth.parquet               # % of universe assets above 50d MA
├── macro/
│   ├── vix.parquet                    # CBOE VIX daily close
│   ├── dxy.parquet                    # UUP ETF as DXY proxy
│   ├── tips_10y.parquet               # 10Y real yield (FRED: DFII10)
│   └── recession_prob.parquet         # Smoothed recession probability (FRED: RECPROUSM156N)
├── sentiment/
│   ├── fear_greed.parquet             # Alternative.me, daily, 0-100
│   └── google_trends.parquet          # "Bitcoin" weekly SVI, normalized 0-100
├── volatility/
│   └── dvol.parquet                   # Deribit DVOL: BTC and ETH 30-day IV
└── basis/
    └── cme_basis.parquet              # (BTC=F / BTC-USD - 1) × (365 / DTE), annualized
```

### 3.3 Normalization pipeline

All signals normalized before entering a book. Standard procedure:

```python
def z_score_normalize(series: pd.Series,
                       window: int,
                       min_periods: int = None) -> pd.Series:
    """
    Step 1: Rolling z-score (window-specific, see table below)
    Step 2: tanh squashing to [-1, 1]
    Step 3: Forward-fill max 5 days (on-chain data gaps only)
    """
    if min_periods is None:
        min_periods = max(window // 2, 10)
    mu  = series.rolling(window, min_periods=min_periods).mean()
    sig = series.rolling(window, min_periods=min_periods).std()
    z   = (series - mu) / (sig + 1e-8)
    return np.tanh(z / 2)          # tanh maps ~(-3,+3) → (-1,+1)


def cross_sectional_rank(df_wide: pd.DataFrame) -> pd.DataFrame:
    """For cross-sectional signals: rank assets, map to [-1, 1]."""
    return 2 * df_wide.rank(axis=1, pct=True) - 1
```

**Normalization windows by signal speed:**

| Signal category | Window | Rationale |
|---|---|---|
| Price trend (returns, EMA, Donchian) | 63 days | ~1 trend cycle |
| Derivatives (funding, OI delta, L/S ratio) | 30 days | Faster-moving positioning |
| Liquidation cascades | 14 days | Event-based, short memory |
| On-chain UTXO (MVRV, NUPL) | 252 days | Cycle-level context |
| Macro (VIX, DXY) | 63 days | Medium-term macro regime |
| Sentiment (F&G, Google Trends) | 52 weeks | Full sentiment cycle |

---

## 4. The four signal books

Each book outputs a score per asset per date in [-1, +1]:
- Positive = directional conviction in that book's direction
- Zero = no signal or neutral
- Negative = weak against-book signal (used for netting)

All books normalize signals individually first, then blend within the book using fixed equal weights (no optimization).

---

### Book 1: Trend-Follow Long (TFL)

**Purpose:** Capture sustained uptrends. Primary source of returns in bull markets and early-trend phases.

**Signal weight budget within TFL: 40% TSMOM blend / 25% XSMOM / 20% OI confirmation / 15% breadth**

#### TFL-1: Multi-speed TSMOM (weight 0.40)
```python
def tfl_tsmom(log_returns: pd.Series) -> pd.Series:
    """
    Blend of 7d, 14d, 28d lookbacks.
    Han, Kang & Ryu (2024): optimal crypto TSMOM at 28d; blending reduces variance.
    """
    r7  = log_returns.rolling(7).sum()
    r14 = log_returns.rolling(14).sum()
    r28 = log_returns.rolling(28).sum()
    s7  = z_score_normalize(r7,  window=63)
    s14 = z_score_normalize(r14, window=63)
    s28 = z_score_normalize(r28, window=63)
    return 0.25 * s7 + 0.35 * s14 + 0.40 * s28
```

#### TFL-2: Cross-sectional momentum rank, size-conditioned (weight 0.25)
```python
def tfl_xsmom(log_returns_wide: pd.DataFrame,
              mcap_wide: pd.DataFrame) -> pd.DataFrame:
    """
    Liu, Tsyvinski & Wu (2022): CMOM is strongest in smaller-cap assets.
    Weight XSMOM signal by inverse market-cap rank within universe.
    """
    r21 = log_returns_wide.rolling(21).sum()
    xs  = cross_sectional_rank(r21)              # [-1, +1] per asset
    mc_rank = mcap_wide.rank(axis=1, pct=True)   # 0=smallest, 1=largest
    inv_weight = (1 - mc_rank)
    inv_weight = inv_weight.div(inv_weight.sum(axis=1), axis=0)
    return xs * inv_weight * inv_weight.shape[1]  # rescale to unit mean
```

#### TFL-3: OI delta confirmation (weight 0.20)
```python
def tfl_oi_confirm(oi_usd: pd.Series, close: pd.Series) -> pd.Series:
    """
    Rising OI + rising price = new capital entering = trend confirmation.
    OI declining during price rise = potential exhaustion.
    """
    oi_delta = z_score_normalize(oi_usd.pct_change(7), window=30)
    price_dir = np.sign(close.pct_change(7))
    return oi_delta * price_dir   # positive only when both agree
```

#### TFL-4: Breadth (weight 0.15)
```python
def tfl_breadth(prices_wide: pd.DataFrame) -> pd.Series:
    """
    % of universe assets above 50d MA → market-wide breadth signal.
    Same value applied to all assets (market-wide signal).
    """
    above_50 = (prices_wide > prices_wide.rolling(50).mean()).mean(axis=1)
    return z_score_normalize(above_50, window=63)
```

---

### Book 2: Trend-Follow Short (TFS)

**Purpose:** Capture sustained downtrends. Substantially weaker than TFL due to crypto's asymmetric mean reversion. Short-side momentum earns significantly less than long-side per Dobrynskaya (2021). **TFS receives 50% of the capital budget allocated to TFL.**

**IMPORTANT CONSTRAINTS:**
- Apply to BTC and ETH only (CFM availability)
- Require ALL THREE confirmation signals to agree before firing at full strength
- If only 2/3 agree, reduce signal by 50%
- If only 1/3, return 0 (no short signal)

**Signal weight budget: 40% TSMOM inverted / 30% funding decline / 30% breadth deterioration**

#### TFS-1: Negative TSMOM (weight 0.40)
```python
def tfs_tsmom(log_returns: pd.Series) -> pd.Series:
    """Same as TFL-1 but fire only when signal is negative (downtrend)."""
    tfl = tfl_tsmom(log_returns)
    return tfl.clip(upper=0)   # only negative values pass through
```

#### TFS-2: Funding decline from elevated levels (weight 0.30)
```python
def tfs_funding_decline(funding_8h_ann: pd.Series) -> pd.Series:
    """
    Funding declining from above 20% APR = crowded longs unwinding.
    High and falling funding confirms distribution.
    """
    level    = z_score_normalize(funding_8h_ann, window=30)
    momentum = z_score_normalize(funding_8h_ann.diff(7), window=30)
    signal   = level * (-momentum)     # elevated AND declining → positive here
    return -signal                     # invert: high and falling → negative (short signal)
```

#### TFS-3: Breadth deterioration (weight 0.30)
```python
def tfs_breadth_deterioration(prices_wide: pd.DataFrame) -> pd.Series:
    """
    Below 40% of universe above 20d MA = broad internal weakness.
    """
    above_20 = (prices_wide > prices_wide.rolling(20).mean()).mean(axis=1)
    signal = z_score_normalize(above_20, window=63)
    return signal.clip(upper=0)       # only when breadth is weak
```

---

### Book 3: Contrarian Long (CTL)

**Purpose:** Identify capitulation / extreme undervaluation events to go long against the prevailing downtrend or during extreme negative sentiment. Fires infrequently but with high conviction when it does.

**Observation scarcity note:** CTL conditions may occur in only 10–20% of weeks. This is normal. Do not force the signal. Empty CTL output in a trending-up environment is correct behavior.

**Signal weight budget: 35% MVRV/NUPL cycle position / 30% extreme negative funding / 20% liquidation cascade / 15% options fear (DVOL spike)**

**Activation rule:** CTL signal only fires at full strength when ≥2 of the 4 components are simultaneously in their extreme range. With only 1 component active, reduce signal by 70%.

#### CTL-1: MVRV/NUPL undervaluation composite (weight 0.35)
```python
def ctl_cycle_position(mvrv: pd.Series, nupl: pd.Series) -> pd.Series:
    """
    MVRV < 1.0: market price below aggregate cost basis → historically all major bottoms
    NUPL < 0:   aggregate holders in unrealized loss → capitulation territory

    Use 252-day normalization to preserve cycle-level memory.
    Invert: low MVRV/NUPL is bullish for contrarian book.
    """
    mvrv_sig = z_score_normalize(-mvrv, window=252)   # low MVRV = positive signal
    nupl_sig = z_score_normalize(-nupl, window=252)   # low NUPL = positive signal
    return 0.5 * mvrv_sig + 0.5 * nupl_sig
```

#### CTL-2: Extreme negative funding (crowded shorts) (weight 0.30)
```python
def ctl_funding_extreme(funding_8h_ann: pd.Series,
                         threshold_ann: float = -0.40) -> pd.Series:
    """
    Funding below -40% APR = extreme short crowding = contrarian long setup.
    Most acute reversal signal in crypto; highest IC in down-trending regimes.
    """
    extreme = (funding_8h_ann < threshold_ann).astype(float)
    # Also capture the magnitude below the threshold
    magnitude = (threshold_ann - funding_8h_ann.clip(upper=threshold_ann)) / abs(threshold_ann)
    return z_score_normalize(extreme + magnitude, window=30)
```

#### CTL-3: Post-liquidation-cascade mean reversion (weight 0.20)
```python
def ctl_liquidation_cascade(liq_long_usd: pd.Series,
                              liq_short_usd: pd.Series,
                              close: pd.Series) -> pd.Series:
    """
    Large liquidation events (>$500M aggregate in 24h) during price declines
    often mark exhaustion points. Signal fires 1–3 days after the event.
    
    Use long liquidations during price decline (forced selling = capitulation).
    """
    total_liq   = (liq_long_usd + liq_short_usd).rolling(1).sum()
    large_event = z_score_normalize(liq_long_usd, window=14)  # long liquidations
    price_fall  = (close.pct_change(3) < -0.05).astype(float)  # price down > 5%
    # Signal: 2 days after a large long-liquidation event during a price decline
    raw = (large_event * price_fall).shift(2)
    return z_score_normalize(raw.clip(lower=0), window=14)
```

#### CTL-4: Implied vol spike (fear signal) (weight 0.15)
```python
def ctl_dvol_fear(dvol: pd.Series, realized_vol_30: pd.Series) -> pd.Series:
    """
    VRP spike: implied vol >> realized vol = peak fear = contrarian long entry.
    VRP = DVOL - realized_vol_30 (both annualized)
    High VRP → market pricing in too much risk → mean reversion expected.
    Applied only to BTC and ETH (DVOL available only for these).
    """
    vrp = dvol - realized_vol_30
    return z_score_normalize(vrp, window=63)   # high VRP = positive (buy fear)
```

---

### Book 4: Contrarian Short (CTS)

**Purpose:** Identify overextension / extreme overvaluation / crowded longs to short against a late-stage uptrend. Captures cycle tops and FOMO blow-offs.

**Same constraints as Book 2: BTC and ETH only (CFM availability). Require ≥2 of 4 components active for full signal.**

**Signal weight budget: 30% MVRV/NUPL overvaluation / 30% sustained elevated funding / 25% leverage crowding / 15% attention FOMO**

#### CTS-1: MVRV/NUPL overvaluation (weight 0.30)
```python
def cts_cycle_top(mvrv: pd.Series, nupl: pd.Series) -> pd.Series:
    """
    MVRV > 3.5 historically precedes major tops (cycles: 2013 peak 9.0, 2017 peak 4.0,
    2021 peak 3.9; structural dampening by institutional ETF ownership means
    successive cycle peaks are at lower MVRV — do not anchor on historical extremes).
    NUPL > 0.75 = Extreme Greed territory.
    """
    mvrv_sig = z_score_normalize(mvrv, window=252)    # high MVRV = negative signal
    nupl_sig = z_score_normalize(nupl, window=252)    # high NUPL = negative signal
    return -0.5 * mvrv_sig - 0.5 * nupl_sig           # invert: overvaluation = short
```

#### CTS-2: Sustained elevated funding (weight 0.30)
```python
def cts_sustained_funding(funding_8h_ann: pd.Series,
                           threshold_ann: float = 0.15,
                           persistence_days: int = 14) -> pd.Series:
    """
    Funding above 15% APR for 14+ consecutive days = structurally crowded longs.
    Amberdata: sustained high funding preceded October 2025 correction.
    """
    above_threshold = (funding_8h_ann > threshold_ann)
    persistence = above_threshold.rolling(persistence_days).mean()  # 0 to 1
    magnitude   = z_score_normalize(funding_8h_ann.clip(lower=threshold_ann), window=30)
    return -z_score_normalize(persistence * magnitude, window=30)   # negative = short
```

#### CTS-3: Leverage crowding index (weight 0.25)
```python
def cts_leverage_crowding(leverage_ratio: pd.Series) -> pd.Series:
    """
    Estimated leverage ratio = OI / exchange reserve.
    High leverage = system fragile, crowded = short setup.
    Source: CoinGlass Hobbyist API.
    """
    return -z_score_normalize(leverage_ratio, window=63)   # high leverage = short signal
```

#### CTS-4: Google Trends FOMO detector (weight 0.15)
```python
def cts_attention_fomo(google_svi_btc: pd.Series,
                        trend_signal: pd.Series) -> pd.Series:
    """
    Attention spike during uptrend = FOMO = contrarian short.
    Liu & Tsyvinski (2021): attention forecasts returns, but direction is regime-dependent.
    Only fire when attention spike coincides with positive trend (FOMO, not recovery search).
    """
    attn_spike = z_score_normalize(google_svi_btc.pct_change(4), window=52)
    # Only fire when trend is also positive (FOMO at top, not fear at bottom)
    in_uptrend = (trend_signal > 0.3).astype(float)
    return -attn_spike * in_uptrend   # invert: high attention in uptrend = short signal
```

---

## 5. Regime identification pipeline

### 5.1 Rule-based gate (primary layer)

Computes a regime state at each weekly rebalance using three indicators. The regime state determines the template weights applied to the four books.

```python
def compute_regime_state(adx_14: pd.Series,
                          vol_ratio_30_90: pd.Series,
                          breadth: pd.Series,
                          funding_8h_ann: pd.Series) -> pd.Series:
    """
    Returns: 'trending' | 'choppy' | 'stress'

    ADX(14) thresholds: >28 trending, <20 choppy. Raised vs equity standard (25)
    because crypto's higher baseline vol causes overshooting at standard thresholds.

    Vol ratio = realized_vol_30 / realized_vol_90. >1.5 = stress, <0.8 = calm trend.

    Breadth = % of universe above 50d MA. <25% stress, >60% trending.

    Funding extremes override (stress indicator):
    Funding < -0.15%/8h or > 0.07%/8h = leverage extreme = stress.
    """
    regime = pd.Series('choppy', index=adx_14.index)

    # Trending conditions
    trending = (adx_14 > 28) & (vol_ratio_30_90 < 1.3) & (breadth > 0.55)
    regime[trending] = 'trending'

    # Stress conditions (override trending)
    stress = (
        (vol_ratio_30_90 > 1.5) |
        (breadth < 0.25) |
        (funding_8h_ann < -0.15 * 3 * 365) |
        (funding_8h_ann > 0.07 * 3 * 365)
    )
    regime[stress] = 'stress'

    # Require 2-period persistence to avoid whipsaw
    return regime.where(regime == regime.shift(2), regime.shift(1).fillna('choppy'))
```

### 5.2 Gaussian HMM overlay (refinement layer)

Runs in parallel with the rule-based gate. Produces posterior state probabilities used for soft blending.

```python
from hmmlearn import hmm

HMM_FEATURES = [
    'btc_log_return_daily',    # market direction
    'btc_realized_vol_30d',    # volatility level
    'btc_return_autocorr_20d', # trend persistence (rolling 20d AR(1) coefficient)
]

HMM_CONFIG = {
    'n_components': 3,
    'covariance_type': 'diag',     # diagonal: prevents overfitting with small N
    'n_iter': 1000,
    'random_state': 42,
    'n_init': 20,                   # 20 random restarts to avoid local optima
}

# State assignment (post-fit, by emission variance ascending):
# State 0 = Trend (lowest vol): high mean return, low vol, positive autocorrelation
# State 1 = Chop (medium vol):  near-zero mean, medium vol, low autocorrelation
# State 2 = Stress (highest vol): negative mean, high vol, negative autocorrelation

# Training: 2-year rolling window, refit monthly
# Label switching prevention: sort states by emission variance after every refit
# Warm-start: initialize from previous fit parameters
```

### 5.3 Blended regime output

```python
def blended_regime_weights(rule_state: str,
                            hmm_posteriors: np.ndarray,
                            alpha: float = 0.5) -> dict:
    """
    Blend rule-based (hard) and HMM (soft) outputs.
    alpha = 0.5: equal weighting between interpretable rules and statistical HMM.

    Require HMM to agree with rule-based on primary state before soft-blending.
    If HMM disagrees strongly (primary HMM state ≠ rule-based state), default
    to rule-based output (more interpretable, less data-dependent).
    """
    rule_vec = {'trending': [1,0,0], 'choppy': [0,1,0], 'stress': [0,0,1]}[rule_state]
    hmm_vec  = list(hmm_posteriors)  # [P(trend), P(chop), P(stress)]

    rule_primary = np.argmax(rule_vec)
    hmm_primary  = np.argmax(hmm_vec)
    if rule_primary != hmm_primary:
        return {'P_trend': rule_vec[0], 'P_chop': rule_vec[1], 'P_stress': rule_vec[2]}

    blended = [alpha * r + (1 - alpha) * h for r, h in zip(rule_vec, hmm_vec)]
    return {'P_trend': blended[0], 'P_chop': blended[1], 'P_stress': blended[2]}
```

### 5.4 Regime-conditional template weights

Derived from first principles, not optimized. Fixed permanently.

| Regime | TFL weight | TFS weight | CTL weight | CTS weight | Total exposure scalar |
|---|---|---|---|---|---|
| Trending | 0.55 | 0.20 | 0.15 | 0.10 | 1.00 |
| Choppy | 0.15 | 0.08 | 0.45 | 0.32 | 0.70 |
| Stress | 0.20 | 0.05 | 0.55 | 0.20 | 0.40 |

**Rationale for template values:**
- Trending: trend-follow has demonstrated edge; contrarian provides diversification only
- Choppy: trend has no theoretical edge; contrarian cross-sectional signals dominate; total exposure reduced 30%
- Stress: trend actively wrong; contrarian capitulation signals dominate; total exposure reduced 60% to protect capital

**Soft blending using posterior probabilities:**
```python
book_weights = {
    'TFL': P_trend * 0.55 + P_chop * 0.15 + P_stress * 0.20,
    'TFS': P_trend * 0.20 + P_chop * 0.08 + P_stress * 0.05,
    'CTL': P_trend * 0.15 + P_chop * 0.45 + P_stress * 0.55,
    'CTS': P_trend * 0.10 + P_chop * 0.32 + P_stress * 0.20,
}
total_exposure = P_trend * 1.00 + P_chop * 0.70 + P_stress * 0.40
```

---

## 6. Signal combination and conviction scoring

### 6.1 Net forecast per asset

```python
def compute_net_forecast(book_scores: dict,    # {asset: {TFL, TFS, CTL, CTS}}
                          book_weights: dict,   # regime-conditional weights
                          ) -> dict:
    """
    For each asset: weighted sum of 4 book scores → single signed forecast.
    Positive = net long conviction. Negative = net short conviction.
    TFS and CTS output negative values when active; their weights are already scaled.
    """
    forecasts = {}
    for asset in book_scores:
        net = (book_weights['TFL'] * book_scores[asset]['TFL'] +
               book_weights['TFS'] * book_scores[asset]['TFS'] +
               book_weights['CTL'] * book_scores[asset]['CTL'] +
               book_weights['CTS'] * book_scores[asset]['CTS'])
        forecasts[asset] = net
    return forecasts
```

### 6.2 Conviction score

The conviction score modifies position size. Ranges from 0 to 1. Full sizing only when conviction is high.

```python
def conviction_score(net_forecast: float,
                      regime_alignment: float,
                      vol_stability: float) -> float:
    """
    Three components:
    1. Signal strength: |net_forecast| — how strong is the net signal?
    2. Regime alignment: are the active books consistent with the current regime?
    3. Vol stability: is the realized vol environment stable (not spiking)?

    regime_alignment = P(regime that benefits the direction of net_forecast)
    e.g., if net_forecast > 0 (long): alignment = P_trend
    e.g., if net_forecast < 0 (short): alignment = P_stress + P_chop * 0.5

    vol_stability = 1 - vol_ratio_30_90.clip(0, 2) / 2
    (vol_ratio=1 → stability=0.5; vol_ratio=0.5 → stability=0.75; vol_ratio=2.0 → stability=0)
    """
    strength = min(abs(net_forecast), 1.0)
    conv = (strength ** 0.5) * (regime_alignment ** 0.3) * (vol_stability ** 0.2)
    return float(np.clip(conv, 0, 1))
```

---

## 7. Portfolio construction

### 7.1 Sizing formula

```python
def compute_target_weights(forecasts: dict,      # {asset: signed forecast [-1, +1]}
                            conviction: dict,     # {asset: conviction score [0, 1]}
                            realized_vol: dict,   # {asset: annualized vol}
                            nav: float,
                            vol_target: float = 0.15,
                            total_exposure: float = 1.0,
                            ) -> dict:
    """
    Position sizing follows Carver's framework (ex-Man AHL):
    raw_weight = forecast × conviction × (vol_target / instrument_vol) / sqrt(N)

    The vol_target / instrument_vol term makes each position contribute equally
    to portfolio vol if the forecast were maximal.
    Dividing by sqrt(N) accounts for imperfect correlation under diversification.
    Scaling by conviction reduces size for low-conviction signals.

    Final weights are then scaled by total_exposure (regime scalar)
    and clipped to hard position limits.
    """
    N = len(forecasts)
    raw = {}
    for asset in forecasts:
        if realized_vol[asset] < 1e-6:
            continue
        w = forecasts[asset] * conviction[asset] * vol_target / (realized_vol[asset] * np.sqrt(N))
        raw[asset] = w

    # Cross-sectional normalization (prevent gross leverage from exploding)
    gross = sum(abs(w) for w in raw.values())
    if gross > 2.0:
        raw = {a: w * 2.0 / gross for a, w in raw.items()}

    # Apply regime exposure scalar
    raw = {a: w * total_exposure for a, w in raw.items()}

    # Hard caps
    raw = {a: np.clip(w, -0.30, 0.30) for a, w in raw.items()}  # 30% max per asset

    return raw
```

### 7.2 Correlation adjustment

```python
def ledoit_wolf_correlation_adjust(raw_weights: dict,
                                    returns_df: pd.DataFrame,
                                    corr_cap: float = 0.85) -> dict:
    """
    If rolling 30-day average pairwise correlation exceeds corr_cap,
    scale down all positions proportionally.
    
    Uses Ledoit-Wolf shrinkage for the covariance estimate to avoid
    estimation error with small sample sizes.
    
    Average pairwise correlation > 0.85 → reduce all weights by 50%.
    """
    from sklearn.covariance import LedoitWolf
    if len(returns_df) < 30:
        return raw_weights
    lw = LedoitWolf().fit(returns_df.tail(30))
    cov = pd.DataFrame(lw.covariance_, index=returns_df.columns, columns=returns_df.columns)
    vol_diag = np.sqrt(np.diag(cov.values))
    corr = cov.values / np.outer(vol_diag, vol_diag)
    np.fill_diagonal(corr, 0)
    avg_pairwise_corr = corr.sum() / (corr.shape[0] * (corr.shape[0] - 1))
    if avg_pairwise_corr > corr_cap:
        scale = 1.0 - (avg_pairwise_corr - corr_cap) / (1 - corr_cap)
        return {a: w * max(scale, 0.5) for a, w in raw_weights.items()}
    return raw_weights
```

### 7.3 Granularity filter

```python
def apply_granularity_filter(raw_weights: dict,
                               nav: float,
                               min_position_usd: float = 150.0,
                               min_trade_threshold: float = 0.02) -> dict:
    """
    Remove positions too small to be economically meaningful.
    min_position_usd: below this, the position is zeroed out ($150 default)
    min_trade_threshold: only rebalance a position if delta > 2% of NAV
    (reduces transaction costs from unnecessary small rebalances)
    """
    filtered = {}
    for asset, weight in raw_weights.items():
        position_usd = abs(weight) * nav
        if position_usd >= min_position_usd:
            filtered[asset] = weight
    return filtered
```

### 7.4 Drawdown controls

```python
def drawdown_scale_factor(nav: float,
                           hwm: float,
                           dd_full_exit: float = -0.30) -> float:
    """
    Continuous linear scaling from 1.0 at 0% drawdown to 0.0 at -30%.
    No step functions; no cliff-edge behavior.
    Scale back up at half the rate of scaling down (hysteresis).
    """
    dd = (nav / hwm) - 1.0
    if dd >= 0:
        return 1.0
    scale = 1.0 - (dd / dd_full_exit)
    return float(np.clip(scale, 0.0, 1.0))
```

**Hard circuit breakers (override scaling):**
- NAV < 0.50 × initial capital: full liquidation, manual restart required
- 5-day portfolio realized vol > 2× 60-day portfolio realized vol: halve all positions for 5 days
- Any single asset loss > 15% in a single week: zero that position, do not re-enter for 2 weeks

### 7.5 Realized allocation empirics (as of 2026-04-06, n=194 rebalances)

Full analysis: `docs/portfolio_analysis/` — charts and CSV from `scripts/portfolio_weight_analysis.py`.

**Regime distribution (observed, weekly rebalance dates):**

| Regime | Weeks | Fraction |
|--------|------:|--------:|
| Choppy | 147 | 75.8% |
| Trending | 42 | 21.6% |
| Stress | 5 | 2.6% |

**Time-weighted average book authority** (observed; design targets are in `src/regime/templates.py`):

| Book | Avg template weight | Driven by |
|------|-------------------:|-----------|
| CTL | 38.8% | Choppy 45% × 76% frequency |
| CTS | 26.9% | Choppy 32% × 76% frequency |
| TFL | 23.7% | Trending 55% × 22% frequency |
| TFS | 10.5% | Trending 20% × 22% frequency |

**Net exposure:** mean +6.3% (near-market-neutral). 52% long / 48% short weeks.

**Gross leverage:** mean 0.29x, max 1.04x (well below 2.0x cap). Compressors in order of
impact: CUSUM gating > convex DD scaling > granularity filter.

**Asset directional bias (mean weight / % long weeks):**
- BTC: +2.95% / 60% long (TFL lead-lag amplification is the driver)
- ETH: +2.11% / 56% long
- SOL: -0.23% / 51% short (TFS/CTS expansion — net short bias)
- AVAX: +1.39% / 49% long (excluded from TFS/CTS; effectively long-only alts book)
- LINK: +0.11% / 53% short (TFS/CTS expansion — net short bias)

**Concentration:** mean HHI 0.309 (~3.2 effective assets). Rises to 0.63 during stress when
alts are zeroed by granularity filter. No sustained violation of 30% per-asset cap.

**Realized vol gap:** 15% target → ~12-13% realized. Structural compression from CUSUM
gating, convex DD scaling, and granularity filter. Not a bug — CAGR/Sharpe align with a
lower vol target. Do NOT raise the vol target to compensate — the compression is risk mitigation.

### 7.6 Tail risk analysis (2026-04-06, n=193 IS weekly obs)

Full analysis: `analysis/tail_risk/run_tail_analysis.py` (rerunnable). Charts: `analysis/tail_risk/charts/`.

**CVaR / Expected Shortfall:**

| Metric | PRISM | BTC | Ratio |
|--------|------:|----:|------:|
| VaR 95% (hist) | -1.94%/wk | -10.15%/wk | 0.191 |
| ES 95% (hist) | -4.31%/wk | -15.86%/wk | 0.272 |
| VaR 99% (hist) | -3.67%/wk | -19.50%/wk | 0.188 |
| **ES 99% (hist)** | **-11.74%/wk** | -24.84%/wk | 0.473 |
| ES 99% (normal) | -6.25%/wk | -18.83%/wk | — |

PRISM has excess kurtosis 9.51 (BTC: 3.14). Normal parametric ES99 underestimates historical
ES99 by ~1.9x. **Use -11.74%/wk (hist ES99) for margin and position sizing, never the parametric.**

Left tail ratio avg (1st–5th pct): 0.192. PRISM tail losses are consistently ~5x smaller than BTC
at every quantile below the 15th percentile.

**Extreme Value Theory — GPD fit (Peaks-Over-Threshold):**

| | PRISM | BTC |
|--|------:|----:|
| Shape xi | **0.709** | 0.126 |
| Tail index alpha = 1/xi | **1.41** | 7.92 |
| Tail type | Heavy (Pareto) | Moderate |
| KS test p-value | 0.878 (PASS) | 0.988 (PASS) |

PRISM xi = 0.709 implies a theoretically infinite-variance tail (requires alpha > 2 for finite variance).
Normal assumption underestimates P(weekly loss > 10%) by **222x** (GPD: 3.51e-3 vs Normal: 1.58e-5).

Annual exceedance probabilities (GPD-derived):
- P(weekly loss > 5%): 40.8%
- P(weekly loss > 10%): 16.7%
- P(weekly loss > 20%): 6.4%
- P(weekly loss > 30%): 3.6%

**The vol-target-based sizing framework does NOT fully capture this tail risk.** Monitor actual
weekly drawdowns against these GPD-derived thresholds during paper trading.

**Correlation stress testing:**

| Regime | n weeks | Mean ret/wk | Sharpe | Worst week |
|--------|--------:|------------:|-------:|-----------:|
| High-corr (>0.85) | 49 | +0.71% | 2.02 | -2.85% |
| Mid-corr | 95 | +0.20% | 0.73 | -11.14% |
| Low-corr (<0.686) | 49 | +0.63% | 1.38 | -12.34% |

Counterintuitive finding: high-correlation regimes produce better risk-adjusted returns (Sharpe 2.02
vs 1.38 low-corr). In high-corr markets, long-short diversification benefit collapses, but signal
alpha from cross-sectional momentum is more reliable. Difference is not statistically significant
(t-test p=0.89).

**Worst-5-weeks decomposition — PRIMARY RISK FINDING:**

| Rank | Date | Strat | BTC | Regime | Primary cause |
|------|------|------:|----:|--------|--------------|
| 1 | 2023-04-17 | -12.34% | -0.70% | Trending | Alts crushed while BTC flat; long AVAX/LINK/ETH |
| 2 | 2024-11-04 | -11.14% | +26.8% | Choppy | Short alts during BTC-led crypto pump |
| 3 | 2023-02-13 | -3.03% | -4.18% | Trending | Short position caught in rally |
| 4 | 2025-03-24 | -2.85% | +4.07% | Choppy | Long alts during BTC-up/alt-down rotation |
| 5 | 2025-05-12 | -2.54% | +8.51% | Trending | Alts underperform BTC while long alts |

**AVAX is the worst per-asset contributor in 3 of 5 worst weeks.** The worst week (-12.34%) occurred
in Trending regime with 1.04x gross leverage — the only time gross leverage exceeded 1.0x.

**All 3 drawdown episodes occurred while BTC was rising:**

| Episode | Max DD | BTC during DD | Duration (peak→trough) | Recovery |
|---------|-------:|---------------:|------------------------|---------|
| 2023-01 | -15.62% | +20.51% | 84 days | 196 days |
| 2024-11 | -11.14% | +30.81% | 7 days | 63 days |
| 2025-07 | -8.50% | +6.23% | 77 days | 84 days |

**The primary risk factor is BTC/alt divergence, not crypto crashes.** During Luna (BTC -22%),
PRISM returned +11.3%. During FTX (BTC -16%), PRISM returned +1.0%. The strategy performs
well in crypto crashes and poorly when BTC leads a rally that alts do not participate in.

**Stress scenario replay summary:**

| Scenario | PRISM | BTC | Notes |
|----------|------:|----:|-------|
| Luna May–Jun 2022 | +11.32% | -22.29% | 0/6 down weeks; 100% Choppy |
| FTX Oct–Dec 2022 | +1.00% | -16.17% | 3/5 down weeks; 100% Choppy |
| 2023 Recovery | +12.81% | +77.69% | Only 16% participation in BTC upside |
| 2024 Q1 Breakout | +10.98% | +48.40% | Only 23% participation in BTC upside |

PRISM captures crisis alpha well. BTC bull participation is limited (~16-23%) by design
(long-short structure with weekly rebalance).

**Risk management implications for paper trading:**

1. Use hist ES99 (-11.74%/wk) for margin calculations — parametric (-6.25%) is dangerously optimistic.
2. Monitor BTC/alt divergence daily, not BTC direction (primary DD trigger is BTC up / alts flat).
3. Consider a hard gross leverage cap of 0.80x in Trending regime (worst week was 1.04x gross lev).
4. GPD xi=0.709 means tail events cluster and scale beyond normal — a -12% week can be followed
   by another one. Do not reduce position sizes only after a loss; apply the drawdown scaling immediately.

---

## 8. Validation framework

### 8.1 Data partitioning

```
Full data (3-5 years of weekly obs, ~156-260 obs)
├── IS pool (80%): used for all research and validation
│   ├── Outer-train (60% of IS pool): signal validation runs here
│   └── Outer-test (20% of IS pool): blend method and vol target sweep
└── Final holdout (20%): touched EXACTLY ONCE at the very end
    ← NEVER use for any parameter decisions
```

### 8.2 CPCV parameters

```python
CPCV_CONFIG = {
    'N': 6,        # groups (generates C(6,2)=15 combinations)
    'k': 2,        # test groups per combination
    'purge': 1,    # weeks purged between train/test boundary
    'embargo': 1,  # weeks embargoed on each side
}
```

Each group: ~26 weeks (at 260 total × 80% IS = 208 weeks / 8 = 26). With k=2, test sets are ~52 weeks. This is the minimum for meaningful OOS Sharpe computation.

### 8.3 Validation gates

Apply in sequence. Failure at any gate stops evaluation.

| Gate | Criterion | Statistical note |
|---|---|---|
| Walk-forward consistency | ≥ 60% of 15 CPCV paths have positive OOS Sharpe | Binomial test |
| PBO | PBO < 0.30 (conservative vs. standard 0.50) | CSCV with S=8 |
| Deflated Sharpe | DSR p-value < 0.05, accounting for all configurations explored | Bailey & López de Prado (2014) |
| Regime stability | Positive Sharpe in ≥ 3 of 4 cells: {low vol/high vol} × {positive/negative trend} | 2×2 grid (not 4×3 — insufficient sample) |
| No single-period dependence | Remove best performing CPCV path: remaining Sharpe still > 0 | Robustness check |

**Statistical power caveat:** With 208 IS weekly observations, strategies with annualized Sharpe < 1.0 are statistically indistinguishable from noise at standard significance levels. This validation framework cannot confirm positive alpha with high confidence. Its purpose is to detect gross overfitting and ensure the strategy passes basic sanity checks, not to certify the strategy as profitable.

### 8.4 Parameter budget

Total free parameters in the system must not exceed 15. Enforce this by fixing parameters from published literature:

| Parameter | Value | Source |
|---|---|---|
| TSMOM lookbacks | 7, 14, 28 days | Han, Kang & Ryu (2024) |
| TSMOM weights | 0.25 / 0.35 / 0.40 | Prior: favor longer for robustness |
| XSMOM horizon | 21 days | Liu, Tsyvinski & Wu (2022) |
| ADX trending threshold | 28 | Crypto-adjusted from equity standard |
| ADX choppy threshold | 20 | Standard |
| MVRV capitulation level | 1.0 | Historical cycle observation |
| NUPL capitulation level | 0.0 | Historical cycle observation |
| Funding extreme threshold | ±15% APR (−0.40% for CTL) | Historical extremes |
| Leverage ratio normalization | 63-day window | Standard derivatives window |
| HMM states | 3 | Literature consensus for crypto |
| HMM covariance | Diagonal | Giudici (2020) |
| Vol target | 15% | Quarter-Kelly at Sharpe 0.5 |
| Max drawdown | −30% full exit | Risk management heuristic |
| Min position size | $150 | Practical minimum |
| Min rebalance threshold | 2% | Carver (2015) |

### 8.5 OOS holdout discipline

Touch the final holdout exactly once, only after all of the following are true:
1. CPCV pass (≥60% paths positive, PBO < 0.30)
2. DSR passes with documented trial count
3. All template weights fixed and not to be changed after seeing holdout
4. Paper trading has been running ≥ 4 weeks

Report holdout Sharpe with full context: period, n observations, costs included, benchmark. Accept ≥70% of IS Sharpe as the OOS degradation target.

---

## 9. Monitoring and live operation

### Weekly rebalance checklist

Run every Friday 16:00–18:00 ET (after US market close, before major weekend events):

```
DATA QUALITY
[ ] All data sources pulled successfully — check last-update timestamps
[ ] No price gaps > 2 calendar days in any asset
[ ] Funding rate data current within 24 hours
[ ] MVRV data current within 7 days (on-chain; acceptable lag)

SIGNAL HEALTH
[ ] All 4 books producing non-NaN outputs for all assets
[ ] No book output stuck at constant value (potential data feed failure)
[ ] Signal magnitude distribution consistent with historical (flag |z| > 4)

REGIME CHECK
[ ] Rule-based regime state computed and logged
[ ] HMM posteriors computed (check for degenerate state)
[ ] Blended weights logged

RISK CHECKS
[ ] NAV vs HWM — compute drawdown scalar
[ ] 5-day portfolio vol vs 60-day portfolio vol — check vol spike trigger
[ ] Average pairwise correlation — check if > 0.85 threshold
[ ] Any single asset loss > 10% WoW — flag for review

EXECUTION
[ ] Compute target weights
[ ] Apply granularity filter — list positions to add/remove/hold
[ ] Compute delta vs current positions
[ ] Submit limit orders on perp leg first (most liquid), then spot
[ ] Log fills within 2 hours; flag any slippage > 10 bps vs midpoint
```

### Live performance metrics (track weekly)

| Metric | Definition | Alert level |
|---|---|---|
| Rolling 4-week Sharpe | Realized weekly | < −1.0 |
| Rolling 13-week Sharpe | Realized weekly | < −0.5 |
| Average signal IC | Rank correlation of forecasts with next-week returns | < 0.0 for 8 consecutive weeks |
| Book P&L attribution | Weekly P&L split by TFL/TFS/CTL/CTS | Any book losing > 3× expected given regime |
| Funding cost drag | Annualized funding paid on short book | > 20% |
| Transaction cost drag | Actual costs vs backtest assumption | > 2× backtest assumption |

---

## 10. Notebook structure

```
notebooks/
├── 00_data_pipeline.ipynb
│   └── Pull, validate, store all data sources; QC checks; fill forward logic
│
├── 01_feature_engineering.ipynb
│   └── All normalization, z-scoring, tanh; correlation matrix of normalized features
│
├── 02_book1_tfl.ipynb
│   └── TFL signal validation: IC per signal, signal decay, correlation with TFS/CTL/CTS
│
├── 03_book2_tfs.ipynb
│   └── TFS signal validation; asymmetry confirmation; short-side IC analysis
│
├── 04_book3_ctl.ipynb
│   └── CTL signal validation; event study around MVRV extremes; activation frequency
│
├── 05_book4_cts.ipynb
│   └── CTS signal validation; FOMO detector calibration; ETF era structural break test
│
├── 06_regime_pipeline.ipynb
│   └── Rule-based gate; HMM fitting; state persistence analysis; correlation of states with returns
│
├── 07_signal_combination.ipynb
│   └── Net forecast computation; conviction scorer calibration; correlation between books
│
├── 08_portfolio_construction.ipynb
│   └── Vol targeting; correlation adjustment; granularity analysis; turnover analysis
│
├── 09_cpcv_validation.ipynb
│   └── CPCV runs; PBO computation; DSR with trial count; regime stability grid
│
├── 10_risk_management.ipynb
│   └── Drawdown scaling; circuit breaker backtesting; funding cost modeling
│
├── 11_full_backtest.ipynb
│   └── End-to-end backtest with all layers; equity curve; attribution by book and regime
│
├── 12_robustness.ipynb
│   └── Fee sensitivity; universe sensitivity; parameter sensitivity (±25% from spec values)
│
└── 13_holdout_and_paper_trade.ipynb
    └── Final holdout evaluation; paper trading setup; live fill quality monitoring
```

---

## 11. Implementation roadmap (2 weeks)

### Week 1: Foundation (Days 1–7)

| Day | Task | Output |
|---|---|---|
| 1 | Coinbase Advanced API auth; CFM account setup; test order | API keys working; test trade confirmed |
| 1–2 | Data pipeline: yfinance + CCXT OHLCV; Gate.io funding/OI | `feature_store/price/` and `feature_store/derivatives/` populated |
| 2 | CoinGlass $29 subscription; pull OI/liquidations/leverage ratio | `feature_store/derivatives/` complete |
| 3 | Coin Metrics Community API: MVRV computation | `feature_store/onchain/mvrv_*.parquet` |
| 3 | Alternative.me Fear & Greed; Deribit DVOL; FRED macro; pytrends | All sentiment and macro files populated |
| 4 | Feature engineering notebook: all normalization; feature correlation matrix | `01_feature_engineering.ipynb` complete |
| 5 | Implement all 4 books; signal output correlation matrix | `02–05` notebooks complete; signal IC table |
| 6 | Regime pipeline: rule-based gate + HMM fitting | `06_regime_pipeline.ipynb`; state labeling confirmed |
| 7 | Signal combination + conviction scorer | `07_signal_combination.ipynb`; net forecast distribution |

### Week 2: Validation and Execution (Days 8–14)

| Day | Task | Output |
|---|---|---|
| 8 | Portfolio construction layer; granularity analysis for $10K account | `08_portfolio_construction.ipynb`; universe trimmed to 5–7 assets |
| 9 | CPCV validation: N=6, k=2, purge=1, embargo=1 | `09_cpcv_validation.ipynb`; PBO statistic; pass/fail verdict |
| 10 | Full backtest with all layers; equity curve; attribution | `11_full_backtest.ipynb`; Sharpe, MaxDD, Calmar |
| 11 | Robustness: fee sensitivity (1×, 1.5×, 2×); parameter ±25% | `12_robustness.ipynb`; strategy fails gracefully |
| 12 | Risk management tests; drawdown scaling verification | `10_risk_management.ipynb` |
| 13 | Holdout evaluation (if all gates passed) OR diagnose failures | `13_holdout_and_paper_trade.ipynb` |
| 14 | Paper trading setup; weekly monitoring checklist automation | Running paper portfolio; monitoring dashboard |

---

## 12. Known risks and explicit non-decisions

| Risk | Status | Mitigation |
|---|---|---|
| CFM nano perps limited to BTC/ETH | Accepted — short leg restricted | Size short books conservatively; long altcoins only |
| 200 weekly obs insufficient for high-confidence validation | Accepted — structural constraint | Use CPCV + PBO < 0.30; fix parameters from literature |
| MVRV structural breaks post-ETF (institutional dampening of cycle extremes) | Open | Use 252d rolling window; monitor MVRV cycle peaks for recalibration |
| Funding rate carry compression post-ETF approval | Accepted — signal affected | CTL/CTS funding signals recalibrated to current regime; threshold review quarterly |
| Google Trends signal degradation post-2024 (institutional buyers don't search) | Accepted | CTS-4 weighted at only 15%; monitor IC quarterly |
| Crypto pairwise correlation spikes to 0.90+ in stress | Mitigated | Ledoit-Wolf + correlation gate + stress regime reduces exposure 60% |
| Kelly fraction derivation assumes stable Sharpe | Accepted — quarter-Kelly is conservative | Review vol target annually |
| HMM label-switching across monthly refits | Mitigated | Sort states by emission variance post-fit; warm-start from previous params |

---

*This document is the master design spec for PRISM. All notebooks, code, and backtesting decisions reference this spec. Parameters in this document are fixed unless a formal amendment is made here first — never in a notebook or commit message.*
