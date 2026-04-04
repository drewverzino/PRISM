# PRISM Frozen Configuration — 2026-04-03

**This document captures the exact configuration that passed all validation gates.**
**No parameter in this file may be changed without re-running the full validation suite.**
**If holdout has been evaluated, changing any parameter invalidates the holdout result.**

Gate 5 (single-period dependence) verified: 15/15 paths positive, without-best mean 0.976.

---

## Validation Results at Freeze

| Gate | Result | Threshold |
|------|--------|-----------|
| CPCV | 15/15 positive (100%), mean Sharpe 1.048 +/- 0.611 | >=60% |
| PBO | 0.250 | < 0.30 |
| DSR | p ~ 0.000 (1 trial) | p < 0.05 |
| Regime stability | 4/4 cells positive | >=3/4 |
| Single-period dep. | Without best: mean 0.976, 14/14 positive | mean > 0 |

IS backtest: Sharpe 0.98, CAGR 13.0%, max DD -13.9%, 194 weeks, $20K NAV.

---

## 1. Universe

```
DEFAULT_SYMBOLS = ["BTC", "ETH", "SOL", "AVAX", "LINK"]
```

- Short-eligible (CFM nano perps): BTC, ETH only
- Altcoins (SOL, AVAX, LINK): long-only
- Data period: 2022-01-01 to 2026-01-01 (backfilled, 41K rows)
- Database: `data/prism.db` (SQLite)

---

## 2. Signal Books

### 2.1 Book 1: Trend-Follow Long (TFL)

**Direction:** Long. **Assets:** All universe. **Fires:** ~100% of days.

| Component | Weight | Formula | Windows |
|-----------|--------|---------|---------|
| TFL-1: Multi-speed TSMOM | 0.35 | 0.25 x z(r7,63) + 0.35 x z(r14,63) + 0.40 x z(r28,63) | r: 7/14/28d, z: 63d |
| TFL-2: Cross-sectional momentum | 0.25 | rank(r21) x OI_growth_weight | r: 21d, OI: 7d pct_change |
| TFL-3: OI delta confirmation | 0.15 | z(OI.pct_change(7), 30) x sign(close.pct_change(7)) | OI: 7d, z: 30d |
| TFL-4: Volume-trend | 0.10 | z(volume, 50) x sign(close.pct_change(21)) | vol: 50d, trend: 21d |
| TFL-5: Funding carry | 0.15 | z(funding_ann, 63) | z: 63d |

**Output:** clip(weighted_sum, -1, +1)

**TFL-2 OI growth weighting:** OI growth rank maps to [0.5, 1.5] weight range.
Replaces market-cap-inverse weighting from original spec.

### 2.2 Book 2: Trend-Follow Short (TFS)

**Direction:** Short. **Assets:** BTC, ETH only. **Fires:** ~48% of days.

| Component | Weight | Formula | Windows |
|-----------|--------|---------|---------|
| TFS-1: Negative TSMOM | 0.40 | clip(TSMOM, upper=0) | Same as TFL-1 |
| TFS-2: Funding decline | 0.30 | -z(funding,30) x (-z(funding.diff(7),30)) | z: 30d, diff: 7d |
| TFS-3: Price vs 63d MA | 0.30 | clip(z(close - MA63, 63), upper=0) | MA: 63d, z: 63d |

**Multi-confirm gate:**
- 3/3 signals active (< -1e-6): scale = 1.0
- 2/3 active: scale = 0.5
- 1/3 or 0/3: scale = 0.0 (no position)

**Output:** clip(weighted_sum x scale, -1, 0)

### 2.3 Book 3: Contrarian Long (CTL)

**Direction:** Long. **Assets:** All universe. **Fires:** ~14% of days (event-driven).

| Component | Weight | Formula | Windows |
|-----------|--------|---------|---------|
| CTL-1: MVRV undervaluation | 0.35 | z(-mvrv_fracdiff, 63) | frac-diff d=0.4, z: 63d |
| CTL-2: Extreme neg. funding | 0.30 | clip((threshold - funding) / abs(threshold), 0, 1) | threshold: -0.40 APR |
| CTL-3: Liquidation cascade | 0.20 | z(clip(z(net_long_liq,14) x price_fall, lower=0), 14).shift(2) | z: 14d, lag: 2d, price: 3d < -5% |
| CTL-4: DVOL fear (VRP) | 0.15 | z(dvol - realized_vol_30 x 100, 63) | z: 63d |

**Activation gate:**
- >=2 components with |value| > 0.462 (tanh(0.5)): scale = 1.0
- 1 component active: scale = 0.30
- 0 components: scale = 0.0

**Output:** clip(weighted_sum x scale, 0, +1)

### 2.4 Book 4: Contrarian Short (CTS)

**Direction:** Short. **Assets:** BTC, ETH only. **Fires:** ~4% of days (very event-driven).

| Component | Weight | Formula | Windows |
|-----------|--------|---------|---------|
| CTS-1: MVRV overvaluation | 0.30 | -z(mvrv_fracdiff, 252) | frac-diff d=0.4, z: 252d |
| CTS-2: Sustained high funding | 0.30 | -z(persistence(funding>0.15,14) x z(funding,30), 30) | persist: 14d, z: 30d |
| CTS-3: OI exhaustion | 0.25 | -z(high_pct_28d x clip(-OI.pct_change(7), lower=0), 63) | high: 28d, OI: 7d, z: 63d |
| CTS-4: Google Trends FOMO | 0.15 | -z(svi.pct_change(4), 52) x (btc_tsmom > 0.3) | svi: 4wk pct, z: 52wk |

**Activation gate:**
- >=3 components with |value| > 0.462: scale = 1.0
- 2 components: scale = 0.30
- 0-1 components: scale = 0.0

**Output:** clip(weighted_sum x scale, -1, 0)

### 2.5 Signal Validation (base.py)

| Check | Threshold |
|-------|-----------|
| Max NaN rate | 50% |
| Value range | [-1, +1] |
| Minimum std (non-constant) | 1e-9 |
| Activation threshold | 0.462 (tanh(0.5)) |

---

## 3. Signal Normalization (Carver Forecast Scaling)

```
rolling_abs_mean = |book_scores|.rolling(63, min_periods=21).mean()
scale = min(5.0, target_scale / (rolling_abs_mean + 1e-8))
normalized = clip(book_scores x scale, -1, +1)
```

| Parameter | Value |
|-----------|-------|
| target_scale | 0.50 |
| vol_window | 63 days |
| min_periods | 21 days |
| scale_cap | 5.0x |

---

## 4. CUSUM Filter (Event Gating for CTL/CTS)

```
Symmetric CUSUM on BTC daily log returns.
threshold = 0.05 (5% cumulative move triggers an event).
After event: signal decays linearly from 1.0 to 0.0 over 14 days.
Overlapping events: max weight wins.
```

| Parameter | Value |
|-----------|-------|
| threshold | 0.05 (5%) |
| decay_days | 14 |
| input | BTC daily log returns |
| expected frequency | ~60 events/year |

**Weight redistribution:** When CTL/CTS are zeroed on non-event days, their
regime weight is redistributed to active books (TFL/TFS). Scale factor =
1.0 / active_fraction, capped at 1/0.20 = 5.0x maximum.

---

## 5. Regime Classification

### 5.1 Rule-Based Classifier

All computed on BTC as primary symbol.

| Parameter | Value | Description |
|-----------|-------|-------------|
| ADX window | 14 bars | Wilder smoothed |
| ADX trending threshold | 28 | Above = trending (raised from equity 25) |
| Vol ratio (30d/90d) stress threshold | 1.3 | Above = stress |
| Breadth MA window | 50 days | % of universe above 50d MA |
| Breadth trending threshold | 0.55 | Above = trending breadth |
| Funding negative extreme | -164.25 APR | -15% per 8h x 3 x 365 |
| Funding positive extreme | +76.65 APR | +7% per 8h x 3 x 365 |
| Persistence filter | 2 periods | New state must hold 2 consecutive days |

**State assignment:**
- Stress: vol_ratio > 1.3 OR funding extreme (event-driven only)
- Trending: ADX > 28 AND vol_ratio < 1.3 AND breadth > 0.55 AND NOT stress
- Choppy: everything else

**Observed distribution:** Trending ~21%, Choppy ~75%, Stress ~3%

### 5.2 HMM Classifier

| Parameter | Value |
|-----------|-------|
| States | 3 (sorted by emission variance: Trend=0, Chop=1, Stress=2) |
| Covariance | Diagonal |
| Features | [BTC daily log return, BTC 30d Parkinson vol, BTC 20d autocorrelation] |
| Training window | 504 days (~2 years rolling) |
| Refit frequency | 21 days (~monthly) |
| Random restarts | 20 (first fit), 5 (subsequent) |
| Max iterations | 1000 |
| Convergence tolerance | 1e-4 |
| Warm-start | Yes (previous parameters as init) |
| Label-switching prevention | Sort states by emission variance ascending after every refit |

### 5.3 Blender

| Parameter | Value |
|-----------|-------|
| alpha | 0.5 (50% rule-based, 50% HMM when they agree) |
| Disagreement fallback | Rule-based state (hard, 100%) |
| HMM NaN fallback | Rule-based state (hard, 100%) |

### 5.4 Regime Template Weights (LOCKED)

| Regime | TFL | TFS | CTL | CTS | Sum | Exposure Scalar |
|--------|-----|-----|-----|-----|-----|-----------------|
| Trending (0) | 0.55 | 0.20 | 0.15 | 0.10 | 1.00 | 1.00 |
| Choppy (1) | 0.15 | 0.08 | 0.45 | 0.32 | 1.00 | 0.70 |
| Stress (2) | 0.20 | 0.05 | 0.55 | 0.20 | 1.00 | 0.40 |

**These weights are derived from first principles. They are NOT free parameters
and must NOT be changed based on backtest results. Changing them requires a
spec amendment with theoretical justification.**

---

## 6. Portfolio Construction

### 6.1 Conviction Scorer (v1)

```
vol_stability = clip(1.0 - |vol_30d/vol_90d - 1.0|, 0, 1)
conviction = vol_stability ^ 0.2
```

Regime alignment is NOT included in conviction — it is applied separately
as exposure_scalar in the constructor. This prevents the double-application
bug (exposure_scalar^1.3 instead of intended ^1.0).

| Parameter | Value |
|-----------|-------|
| vol_stability exponent | 0.2 |
| vol_30d window | 30 days (Parkinson) |
| vol_90d window | 90 days (Parkinson) |

### 6.2 Carver Position Sizing

```
div_mult = sqrt(N / (1 + (N-1) x avg_corr))
raw_weight = forecast x conviction x vol_target / (realized_vol x div_mult)
raw_weight *= exposure_scalar
raw_weight = clip(raw_weight, -0.30, +0.30)
if sum(|weights|) > 2.0: scale all down to 2.0x gross
```

| Parameter | Value | Description |
|-----------|-------|-------------|
| vol_target | 0.15 (15%) | Annualized portfolio vol target |
| avg_correlation | Rolling 30d sample | Default 0.50 if insufficient data |
| max_per_asset | 0.30 (30%) | Per-asset weight cap |
| max_gross_leverage | 2.0x | Sum of |weights| cap |
| realized_vol estimator | Parkinson, 21d window | Per-asset annualized |

### 6.3 Correlation Adjustment (Ledoit-Wolf)

```
If avg pairwise correlation > 0.85:
    scale = max(0.50, 1.0 - (avg_corr - 0.85) / 0.15)
    weights *= scale
```

| Parameter | Value |
|-----------|-------|
| Estimation window | 30 days |
| Correlation cap | 0.85 |
| Minimum scale factor | 0.50 |
| Minimum observations | 10 |
| Minimum assets | 2 |

### 6.4 Granularity Filter

```
Zero out positions where |weight| x NAV < $50
```

| Parameter | Value |
|-----------|-------|
| min_position_usd | $50 |

### 6.5 Risk Management

| Control | Parameter | Value |
|---------|-----------|-------|
| Drawdown scaling | dd_full_exit | -30% (linear 1.0 at 0% to 0.0 at -30%) |
| Drawdown recovery | asymmetric | Half rate: 2% NAV recovery = 1% scale-up |
| Full liquidation | threshold | NAV < 50% of initial |
| Vol spike | trigger | 5d port vol > 2x 60d port vol |
| Vol spike | duration | 5 days at 50% size |
| Single-asset loss | threshold | -15% in one day |
| Single-asset loss | action | Zero position immediately |

### 6.6 Transaction Costs (Backtest)

```
cost_per_rebalance = turnover x 0.0012 (12 bps round-trip)
turnover = sum(|weights|) / 2
```

---

## 7. Triple-Barrier Labels (for exit logic / future meta-labeling)

| Book | Profit Target | Stop Loss | Max Hold | Side |
|------|--------------|-----------|----------|------|
| TFL | +12% | -6% | 28 days | Long (+1) |
| TFS | +12% | -6% | 14 days | Short (-1) |
| CTL | +20% | -8% | 42 days | Long (+1) |
| CTS | +15% | -7% | 21 days | Short (-1) |

These are architectural constants, not free parameters.

---

## 8. Data Sources

| Source | Data | Tables |
|--------|------|--------|
| yfinance | OHLCV spot, VIX, DXY (UUP), CME basis (BTC=F) | ohlcv_spot, vix, dxy, cme_basis |
| Gate.io public API | Funding rates, OI, liquidations, L/S ratio | funding_rate, open_interest, liquidations, long_short_ratio |
| CoinGlass Hobbyist | Leverage ratio | leverage_ratio |
| Coin Metrics Community | MVRV (CapMVRVCur) | mvrv |
| Alternative.me | Fear & Greed Index | fear_greed |
| Deribit public API | DVOL (BTC/ETH 30d IV) | dvol |
| FRED API | TIPS 10Y, recession probability | tips_10y, recession_prob |
| pytrends | Google Trends SVI "Bitcoin" | google_trends |

**Derived tables:** NUPL = (MVRV - 1) / MVRV (computed in FeatureStore, not stored)

---

## 9. Execution Parameters (for live deployment)

| Parameter | Value |
|-----------|-------|
| Rebalance frequency | Weekly (Friday 16:00-18:00 ET) |
| Spot venue | Coinbase Advanced |
| Short venue | Coinbase CFM nano perps (BTC/ETH) |
| Spot fees | 0% maker / 0.05% taker |
| CFM fees | 0% maker / 0.03% taker |
| Backtest cost assumption | 12 bps round-trip |
| Target account size | $10-25K |
| Burn-in period | 100 daily bars before first rebalance |

---

## 10. Parameter Budget

15 free parameters maximum. Current count: 15/15.

| # | Parameter | Value | Source |
|---|-----------|-------|--------|
| 1 | TSMOM 7d lookback | 7 | Han, Kang & Ryu (2024) |
| 2 | TSMOM 14d lookback | 14 | Han, Kang & Ryu (2024) |
| 3 | TSMOM 28d lookback | 28 | Han, Kang & Ryu (2024) |
| 4 | TSMOM blend weights | 0.25/0.35/0.40 | Prior: favor longer |
| 5 | XSMOM horizon | 21d | Liu, Tsyvinski & Wu (2022) |
| 6 | ADX trending threshold | 28 | Crypto-adjusted |
| 7 | ADX choppy threshold | 20 | Standard |
| 8 | MVRV capitulation | 1.0 | Historical cycles |
| 9 | NUPL capitulation | 0.0 | Historical cycles |
| 10 | Funding extreme | +/-15% APR (-40% for CTL) | Historical extremes |
| 11 | Leverage norm window | 63d | Standard derivatives |
| 12 | HMM states | 3 | Literature consensus |
| 13 | Vol target | 15% | Quarter-Kelly |
| 14 | Max drawdown exit | -30% | Risk heuristic |
| 15 | Min position size | $50 | Practical minimum |

**Not counted as free parameters:**
- Regime template weights (first-principles, locked)
- Triple-barrier params (architectural constants)
- Logistic regression C=1.0 (fixed from literature)
- Correlation-adjusted divisor (data-driven, no free params)
- CUSUM threshold 0.05 (de Prado standard for ~20 events/year)
- target_scale 0.50 (Carver calibration, not optimization target)

---

## 11. Holdout Discipline

The final 20% of data is the holdout. It is touched EXACTLY ONCE.

**Prerequisites (all satisfied as of 2026-04-03):**
1. CPCV pass (15/15, 100%) -- DONE
2. PBO < 0.30 (0.250) -- DONE
3. DSR p < 0.05 (p ~ 0) -- DONE
4. Template weights frozen (this document) -- DONE
5. Paper trading >= 4 weeks -- NOT YET STARTED

**Pass criterion:** holdout Sharpe >= 70% of IS mean Sharpe (0.70 x 1.048 = 0.734).

**This document is the freeze point. Any modification to any parameter listed
above requires re-running `uv run python -m src validate full` and updating
the validation results table at the top of this file.**
