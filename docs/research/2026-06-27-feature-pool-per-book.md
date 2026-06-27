# PRISM Feature Pool — per book (ML candidate library)

**Date:** 2026-06-27 · **Status:** comprehensive candidate-feature pool for per-book ML (Spec #1)

**Scale:** 87 existing features cataloged from code + **291 expanded candidate features** across TF / CT / FC / cross-book. Built by reading the real signal modules + the Spec-#2 data tables.


## Purpose & how to use

This is a **broad pool to select from**, not a curated signal set. Feature preprocessing/selection happens downstream (you). Failed-standalone signals are intentionally INCLUDED — they may carry nonlinear/interaction value, and the data is deeper/cleaner now. Standalone adversarial verdicts for the 16 originally-screened candidates live in `docs/research/2026-06-27-new-data-feature-library.md`.

**Binding rules (do not violate when building these):**
- Causal only: `.shift(1)`; rolling/expanding with `min_periods`; **fit all scalers/encoders per train fold**, never full-sample.
- Many momentum/funding families are deliberately **near-collinear** (breadth is the goal) — handle via regularization (L1/L2) / per-fold selection; collinearity can mislead per-fold feature importance, so prefer regularized models.
- The legacy `|r|>0.70` orthogonality gate is for hand-built linear signals; it does NOT gate an ML pool.
- Validation: the **nested walk-forward OOS** is the trust anchor (per-fold retrain, purge+embargo). **DSR and PBO are not used.**
- **Coverage masks:** full-18 (price/order_flow/spread/RV/funding/OI/LSR); BTC-ETH-only (exchange_flow, DVOL/VRP, options); 11-12/18 (mvrv/nupl/addr, DOT frozen 2022-06); 2023-06+ (book_depth); market-wide broadcast (stablecoins/dominance/macro — TS info only, no cross-sectional). Do NOT impute across gaps.
- New tables are in `schema.py` but NOT yet wired into FeatureStore — reach via `fs._store.query(table,...)`; add accessors as part of the ML feature build.


---

## TF — Trend-Following  (19 existing · 71 candidates)

Cataloged 13 existing TF features from src/signals/books/tf.py (5 active: tsmom_7d, tsmom_21d, oi_momentum, btc_leadlag, breadth, vol_dispersion; the rest ablated/stub/macro) plus 5 multiplicative scalers (all currently no-op'd after 10-asset retests) — all grounded in real code, not guessed. Then expanded to a 64-feature causal pool: existing features, the 5 TF-relevant prior new-data candidates (cvd_trend_divergence, vol_of_vol_regime, stablecoin_supply_liquidity_regime, btc_dominance_momentum, eth_btc_relative_strength — all 'rejected standalone' but valid as ML features per docs/research/2026-06-27-new-data-feature-library.md), and many new-derived families: multi-horizon TSMOM (7/14/28…


### Existing / previously-tested features

| Feature | Inputs | Transform | Status |
|---|---|---|---|
| `tsmom_7d` | ohlcv_spot.close | z = ts_standardize(fs.log_returns(sym, horizon=7)); span=252 EWMA z (shift(1) i… | active (prior weight 2.0, long-side asymmetry) |
| `tsmom_21d` | ohlcv_spot.close | ret=log_returns(sym,21); EWM-smoothed span=5 (S18-61) THEN z=ts_standardize(ret… | active (prior weight 2.0) |
| `tsmom_63d` | ohlcv_spot.close | z=ts_standardize(log_returns(sym,63)). | ABLATED (weight 0.0; overlaps CT cycle, dilutes 7d/21d… |
| `oi_momentum` | open_interest.oi | oi_smooth=oi.ewm(span=3).mean(); roc=oi_smooth.pct_change(14).clip(-5,5); roc=r… | active (weight 2.0; re-enabled S17-1) |
| `xsmom_21d` | ohlcv_spot.close (panel) | xs_standardize(log_returns_panel(21)). Cross-sectional: outperforming peers = l… | ABLATED (weight 0.0; adds cross-book corr at 14d, S16-… |
| `btc_leadlag` | ohlcv_spot.close (BTC + all) | btc_7d=ret_7d_panel['BTC'].ewm(span=3).mean(); assign to every non-BTC asset (B… | active (weight 1.0) |
| `breadth` | ohlcv_spot.close (panel) | positive_14d=(ret_14d_panel>0); mkt_breadth=positive_14d.mean(axis=1); breadth_… | active (weight 1.0) |
| `vol_dispersion` | ohlcv_spot.high/low (Parkinson) | park_panel=parkinson_vol(sym,14); mean_vol=park_panel.mean(axis=1); rel_vol=par… | active (weight 1.0) |
| `gex` | options_chain.gamma/open_interest/option_type/underlying_pr… | gex from compute_gex per date; feature = -ts_standardize(gex). Negative GEX (de… | active weight 1.0 BTC/ETH only (NaN for alts) |
| `options_call_put_volume` | options_chain.volume/option_type (BTC/ETH only) | 5d-rolling (call-put)/total vol; z=ts_standardize. Call flow = long. | active weight 1.0 BTC/ETH only |
| `garch_std_residual` | ohlcv_spot.close | Monthly-refit GARCH(1,1) on 504d window, carry terminal (eps,sigma2) across bou… | STUB (weight 0.0; activate by weight=1.0) |
| `copper_gold` | commodity_prices.copper/gold (market-wide) | ratio=copper/gold; weekly W-FRI last; 12-week pct_change; z_score_normalize(win… | active (weight 0.05; ablation neutral) |
| `credit_spread` | credit_spread.oas (HY OAS, market-wide) | weekly W-FRI; composite=-0.5*pctile(520w)-0.5*z(diff(4),104w); z_score_normaliz… | active (weight 0.05; ablation neutral) |
| `adx_scaler` | ohlcv_spot.high/low/close | Wilder ADX(14); multiplicative scaler on composite. Currently set to 1.0 (no-op… | ABLATED (S20; attenuates IC, net negative). Implementa… |
| `skewness_scaler` | ohlcv_spot.close | 63d return skewness multiplicative scaler; set to 1.0 (no-op). | ABLATED (S20) |
| `convexity_scaler` | ohlcv_spot.close | compute_quadratic_convexity(log_px,21)=2nd-order coeff of degree-2 polyfit; ts_… | ABLATED (kept on 5-asset S20, reverted on 10-asset S21… |
| `autocorr_scaler` | ohlcv_spot.close | 20d rolling lag-1 autocorr of daily returns; scaler=(1+0.5*ac).clip(0.5,1.5). _… | ABLATED (S20; overlaps tsmom_7d/btc_leadlag) |
| `hurst_scaler` | ohlcv_spot.close | DFA1 Hurst on 126d window (scales 4..32); scaler=(1+0.4*2*(H-0.5)).clip(0.5,1.5… | ABLATED (S21; net negative). Implementation retained. |
| `hw52_position` | ohlcv_spot.close/high/low | 252d high/low position; ABLATED S20 Step 4 (too slow for 14d; |r(tsmom63)|=0.68… | ABLATED (removed from compute; documented only) |

### Expanded candidate pool (71)


**basis**  (3)
- ● `perp_basis_trend_lean_z` [TS daily (…] — in: perp_basis.basis
    - (perp_close-spot_close)/spot_close, EWM(span3) smooth; ts_standardize span=252. Positive basis = leveraged longs leaning bullish = trend confirm.
    - coverage: 18 assets, 2020+ but ENDS 2026-05-31; needs fs.perp_basis() (NOT wired)
- ● `perp_basis_momentum_14d` [TS 14d] — in: perp_basis.basis
    - 14d change in perp-spot basis; ts_standardize span=252. Rising basis = building bullish lean.
    - coverage: 18 assets, 2020->2026-05; needs accessor
- ● `perp_basis_xs_rank` [XS daily] — in: perp_basis.basis (panel)
    - Cross-sectional rank of perp basis across 18; assets with richest basis = most bullish lean. Per-date rank [-1,1].
    - coverage: 18 assets, 2020->2026-05; needs accessor

**book_depth**  (2)
- ● `depth_imbalance_trend_7d` [TS 7d] — in: book_depth.depth_imbalance
    - (bid-ask)/(bid+ask) within +-5%, EWM(span3), 7d mean; ts_standardize span=252. Persistent bid-heavy book = buy-side support = trend confirm.
    - coverage: 18 assets but 2023-06+ ONLY (thin 2022 bear); needs fs.book_depth() (NOT wired)
- ● `depth_imbalance_x_price` [TS 7d] — in: book_depth.depth_imbalance; ohlcv_spot.close
    - Interaction of order-book imbalance with 7d price direction; ts_standardize span=252. Bid support + uptrend = confirmed.
    - coverage: 18 assets, 2023-06+; needs accessor

**breadth**  (4)
- ○ `breadth_14d` [XS 14d] — in: ohlcv_spot.close (panel)
    - Fraction of universe with positive 14d return, sign-matched to own direction; xs_standardize.
    - coverage: 18 assets, full window
- ● `breadth_ma50` [TS 50d MA] — in: ohlcv_spot.close (panel)
    - Fraction of universe above 50d MA (features.py breadth); z_score_normalize(window=104). Market-wide breadth level (no XS info — same per date). Optionally sign by own_50d trend.
    - coverage: 18 assets, full window
- ● `breadth_ma20` [TS 20d MA] — in: ohlcv_spot.close (panel)
    - Fraction above 20d MA; z_score_normalize. Faster breadth.
    - coverage: 18 assets, full window
- ● `breadth_change_7d` [TS 7d chan…] — in: ohlcv_spot.close (panel)
    - 7d change in market breadth; z_score_normalize(window=104). Breadth deterioration/improvement (momentum of breadth).
    - coverage: 18 assets, full window

**leadlag**  (4)
- ○ `btc_leadlag_7d` [XS 7d] — in: ohlcv_spot.close (BTC + all)
    - BTC 7d return (EWM span3), broadcast to non-BTC assets (BTC=0), then xs_standardize per date.
    - coverage: 18 assets, full window
- ● `btc_leadlag_3d` [XS 3d] — in: ohlcv_spot.close
    - BTC 3d return broadcast to alts; xs_standardize. Faster lead.
    - coverage: 18 assets, full window
- ● `eth_leadlag_7d` [XS 7d] — in: ohlcv_spot.close (ETH + alts)
    - ETH 7d return broadcast to DeFi/alt complex (LINK/UNI/AAVE/etc), BTC&ETH=0; xs_standardize. ETH leads alt season.
    - coverage: 18 assets, full window
- ● `btc_beta_residual_mom_21d` [TS 21d] — in: ohlcv_spot.close (sym + BTC)
    - Rolling 63d OLS beta of daily return on BTC daily return (min_periods, shift(1) the beta); residual cum-return over 21d = own_ret - beta*btc_ret; ts_standardize span=252. Idiosyncratic momentum net of BTC.
    - coverage: 18 assets, full window

**liquidity**  (1)
- ● `amihud_change_z_21d` [TS 21d] — in: ohlcv_spot.close, volume
    - Amihud illiquidity = |log_return|/usd_volume; 21d mean; log-transform (mandatory, right-skewed); ts_standardize span=252. Rising illiquidity = stress/trend-fragility (TF sizing down).
    - coverage: 18 assets, full window

**macro_liquidity**  (2)
- ◑ `stablecoin_liquidity_growth_28d` [TS 28d] — in: stablecoin_supply.total (or usdt+usdc)
    - 4-week log growth of total stablecoin supply on LAGGED series; ts_standardize span=252; same value all assets (NO cross-sectional info). Rising supply = dry powder = trend tailwind.
    - coverage: market-wide, 2018+; needs fs.stablecoin_supply() (NOT wired)
- ◑ `stablecoin_liquidity_growth_84d` [TS 84d] — in: stablecoin_supply.total
    - 12-week log growth of stablecoin supply, lagged; ts_standardize span=252; broadcast.
    - coverage: market-wide, 2018+; needs accessor

**macro_riskon**  (5)
- ○ `copper_gold_momentum` [TS 12-week] — in: commodity_prices.copper, commodity_prices.gold
    - copper/gold ratio, W-FRI last, 12-week momentum, 104w z-score, tanh-squashed (do NOT re-standardize). Broadcast to all assets.
    - coverage: market-wide, full window
- ○ `credit_spread_riskon` [TS weekly] — in: credit_spread.oas
    - HY OAS weekly; -0.5*pctile(520w)-0.5*z(diff4,104w); z_score_normalize(104), tanh. Tight=risk-on=long. Broadcast.
    - coverage: market-wide, full window
- ● `dxy_momentum_z` [TS 21d] — in: macro dxy.close (UUP)
    - 21d DXY momentum, NEGATED (strong dollar = crypto headwind), shift(1) (weekday series, ffill to daily); ts_standardize span=252; broadcast all assets.
    - coverage: market-wide weekdays, full window
- ● `vix_change_z` [TS 5d] — in: macro vix.close
    - 5d change in VIX, NEGATED (rising VIX = risk-off), shift(1), ffill weekdays->daily; ts_standardize span=252; broadcast.
    - coverage: market-wide weekdays, full window
- ● `tips_10y_change_z` [TS 21d] — in: macro tips_10y.yield_value
    - 21d change in 10Y real yield, NEGATED (rising real yields = headwind for risk assets), shift(1), ffill; ts_standardize span=252; broadcast.
    - coverage: market-wide weekdays, full window

**momentum_accel**  (3)
- ● `mom_acceleration_7v21` [TS 7d vs 2…] — in: ohlcv_spot.close
    - Per-day-rate diff: short-rate (7d/7) minus long-rate (21d/21); ts_standardize span=252. Positive=accelerating up.
    - coverage: 18 assets, full window
- ● `mom_acceleration_21v63` [TS 21d vs …] — in: ohlcv_spot.close
    - 21d-rate minus 63d-rate; ts_standardize span=252.
    - coverage: 18 assets, full window
- ● `mom_2nd_diff_14d` [TS 14d] — in: ohlcv_spot.close
    - Second difference of momentum: change in 7d return over 7d; ts_standardize. Proxy for d2(price)/dt2.
    - coverage: 18 assets, full window

**oi_confirm**  (4)
- ○ `oi_momentum_14d` [TS 14d] — in: open_interest.oi
    - EWM(span3) OI -> pct_change(14) clip +-5 -> EWM(span10) -> ts_standardize span=252.
    - coverage: 18 assets, 2020-09+
- ● `oi_momentum_7d` [TS 7d] — in: open_interest.oi
    - 7d OI ROC, smoothed/clipped, ts_standardize span=252.
    - coverage: 18 assets, 2020-09+
- ● `oi_price_confirm_interaction` [TS 7d] — in: open_interest.oi; ohlcv_spot.close
    - Interaction: 7d price direction times 7d OI ROC (clip+-5). Rising OI + rising price = healthy trend (+); rising OI + falling price = building shorts. ts_standardize span=252.
    - coverage: 18 assets, 2020-09+
- ● `oi_price_divergence` [TS 14d] — in: open_interest.oi; ohlcv_spot.close
    - Difference of standardized OI ROC and standardized price return (14d); positive=OI growing faster than price (positioning ahead of price). Each leg ts_standardize span=252 then diff then ts_standardize.
    - coverage: 18 assets, 2020-09+

**order_flow**  (5)
- ◑ `cvd_trend_confirm_7d` [TS 7d] — in: order_flow.net_taker_base, order_flow.quote_volume; ohlcv_spot.close
    - cvd_t=cumsum(net_taker_base) (optionally USD-normalize by quote_volume); cvd_slope=cvd.diff(7); price_slope=log(close).diff(7); raw=sign(price_slope)*ts_standardize(cvd_slope); ts_standardize. All on data <=t. Aligns aggressive-flow slope with price direction.
    - coverage: 18 assets, 2017-08+ (BTC/ETH), 2020+ alts; needs fs.order_flow() (NOT wired)
- ◑ `cvd_trend_divergence_14d` [TS 14d] — in: order_flow.net_taker_base; ohlcv_spot.close
    - cvd=cumsum(net_taker_base); divergence = standardized cvd-slope minus standardized price-slope (14d). Negative when price makes new high unconfirmed by flow (absorption). ts_standardize span=252.
    - coverage: 18 assets, 2017+/2020+; needs accessor
- ● `taker_buy_ratio_trend_7d` [TS 7d] — in: order_flow.taker_buy_ratio
    - Center taker_buy_ratio at 0.5, EWM(span3) smooth, 7d rolling mean, ts_standardize span=252. Persistent aggressive buying = trend confirmation (TF sign: + for buying).
    - coverage: 18 assets, 2017+/2020+; needs accessor
- ● `net_taker_flow_norm_7d` [TS 7d] — in: order_flow.net_taker_base, order_flow.quote_volume
    - 7d sum of net taker base, normalized by 7d gross volume (quote_volume as scale); ts_standardize span=252. Net aggressor pressure intensity.
    - coverage: 18 assets, 2017+/2020+; needs accessor
- ● `taker_flow_x_price_interaction` [TS 7d] — in: order_flow.taker_buy_ratio; ohlcv_spot.close
    - Interaction of aggressor balance with 7d price direction; positive when buyers aggressive AND price up (confirmed trend). ts_standardize span=252.
    - coverage: 18 assets; needs accessor

**price_tsmom**  (8)
- ○ `tsmom_7d` [TS 7d] — in: ohlcv_spot.close
    - log(close/close.shift(7)); ts_standardize span=252 (internal shift(1)). Per-asset.
    - coverage: 18 assets, 2017+ (BTC/ETH), 2020+ alts; full window
- ● `tsmom_14d` [TS 14d] — in: ohlcv_spot.close
    - log(close/close.shift(14)); ts_standardize span=252. Per-asset.
    - coverage: 18 assets, full window
- ○ `tsmom_21d` [TS 21d] — in: ohlcv_spot.close
    - 21d log-return, EWM span=5 smooth (causal), ts_standardize span=252.
    - coverage: 18 assets, full window
- ● `tsmom_21d_raw` [TS 21d] — in: ohlcv_spot.close
    - 21d log-return, ts_standardize span=252, no pre-smoothing.
    - coverage: 18 assets, full window
- ● `tsmom_28d` [TS 28d] — in: ohlcv_spot.close
    - 28d log-return; ts_standardize span=252.
    - coverage: 18 assets, full window
- ○ `tsmom_63d` [TS 63d] — in: ohlcv_spot.close
    - 63d log-return; ts_standardize span=252.
    - coverage: 18 assets, full window
- ● `tsmom_126d` [TS 126d] — in: ohlcv_spot.close
    - 126d log-return; ts_standardize span=252.
    - coverage: 18 assets, full window (warmup 126d+252d z)
- ● `tsmom_7d_skip7` [TS 7d lagg…] — in: ohlcv_spot.close
    - Return over t-14..t-7 (skip most-recent week to avoid short-term reversal contamination); ts_standardize.
    - coverage: 18 assets, full window

**rotation**  (3)
- ◑ `btc_dominance_momentum_28d` [XS 28d] — in: crypto_macro.btc_dominance_proxy
    - Use CHANGE not level (level has within-universe composition lookahead). 4-week momentum of lagged dominance; ts_standardize span=252; assign +z to BTC, -z to alts; xs_standardize the (dates x 18) panel.
    - coverage: market-wide, 2019-06+; needs fs accessor (NOT wired)
- ◑ `eth_btc_relative_strength_21d` [XS 21d] — in: crypto_macro.eth_btc
    - 21d log-momentum of LAGGED ETH/BTC ratio (pure 2-asset, no composition lookahead); ts_standardize span=252; zero-sum ETH-vs-BTC tilt + optional +rs_z for {LINK,UNI,AAVE}; xs_standardize.
    - coverage: BTC/ETH direct + alt spillover, 2019-06+; needs accessor
- ● `eth_btc_ratio_trend_63d` [XS 63d] — in: crypto_macro.eth_btc
    - 63d ETH/BTC momentum; longer-horizon alt-season indicator; assign tilt as in 21d version; xs_standardize.
    - coverage: market-wide, 2019-06+; needs accessor

**sentiment**  (1)
- ● `fear_greed_extremes` [TS daily e…] — in: macro fear_greed.value
    - Fear&Greed index extremes gate (FGI is 50% price-derived; continuous version has no Granger edge per S7 research). shift(1); broadcast all assets.
    - coverage: market-wide, full window

**trend_curvature**  (2)
- ○ `convexity_21d` [TS 21d] — in: ohlcv_spot.close
    - Degree-2 polyfit 2nd-coeff over trailing 21 log-prices (min_periods=21, raw rolling); ts_standardize span=252. Positive=concave-up=accelerating.
    - coverage: 18 assets, full window
- ● `convexity_63d` [TS 63d] — in: ohlcv_spot.close
    - Same as convexity_21d at window=63.
    - coverage: 18 assets, full window

**trend_strength**  (7)
- ● `adx_14d` [TS 14d] — in: ohlcv_spot.high/low/close
    - Wilder ADX(14) via _compute_adx (tf.py); causal (uses shift(1) in TR). Use raw/25 or ts_standardize span=252. Trend strength magnitude (unsigned).
    - coverage: 18 assets, full window
- ● `plus_minus_di_diff_14d` [TS 14d] — in: ohlcv_spot.high/low/close
    - Wilder +DI minus -DI (14d), the DIRECTIONAL component of ADX; ts_standardize span=252. Signed trend direction strength.
    - coverage: 18 assets, full window
- ● `hurst_dfa_126d` [TS 126d] — in: ohlcv_spot.close
    - Rolling DFA1 Hurst on 126d daily returns (tf.py helper); H-0.5 in [-0.5,0.5]. H>0.5=persistent/trending. Causal rolling.
    - coverage: 18 assets, full window (126d warmup)
- ● `return_autocorr_20d` [TS 20d] — in: ohlcv_spot.close
    - 20d rolling lag-1 autocorrelation of daily returns; ts_standardize span=252 optional. Positive=trending/persistent.
    - coverage: 18 assets, full window
- ● `ma_crossover_20_50` [TS 20/50d] — in: ohlcv_spot.close
    - (20d MA - 50d MA)/50d MA, all rolling means on data<=t; ts_standardize span=252. Classic MA-cross trend.
    - coverage: 18 assets, full window
- ● `price_vs_ma50` [TS 50d] — in: ohlcv_spot.close
    - Close relative to 50d MA; ts_standardize span=252. Distance-above-MA trend.
    - coverage: 18 assets, full window
- ● `hw_position_63d` [TS 63d] — in: ohlcv_spot.close/high/low
    - 63d high/low channel position (Donchian); rolling min/max on data<=t; ts_standardize span=252.
    - coverage: 18 assets, full window

**vol_regime**  (6)
- ○ `vol_dispersion_14d` [XS 14d] — in: ohlcv_spot.high/low (Parkinson)
    - Asset 14d Parkinson vol / cross-sectional mean vol, signed by tsmom_7d; xs_standardize.
    - coverage: 18 assets, full window
- ● `rv_trend_regime_5v21` [TS 5d vs 2…] — in: realized_vol.rv_5m (+n_bars)
    - 5d/21d ratio of 5m realized vol (drop n_bars<200); ts_standardize span=252. Vol term-structure: low ratio (compression) precedes breakouts.
    - coverage: 18 assets, 2017-09+; needs fs.realized_vol()
- ◑ `vol_of_vol_regime_21d` [TS 21d] — in: realized_vol.rv_5m (+n_bars)
    - Vol-of-vol = 21d std of daily rv_5m pct-change (drop n_bars<200); ts_standardize span=252. Low vov = stable regime where trends persist.
    - coverage: 18 assets, 2017-09+; needs fs.realized_vol()
- ◑ `vol_of_vol_cv_21d` [TS 21d] — in: realized_vol.rv_5m
    - Coefficient of variation of vol over 21d; ts_standardize span=252. Alternative vov construction.
    - coverage: 18 assets, 2017-09+; needs accessor
- ● `parkinson_vol_z_21d` [TS 21d] — in: ohlcv_spot.high/low
    - 21d annualized Parkinson vol; ts_standardize span=252. Vol level regime (own-history).
    - coverage: 18 assets, full window
- ● `vol_xs_rank_21d` [XS 21d] — in: ohlcv_spot.high/low (panel)
    - Cross-sectional percentile rank of 21d Parkinson vol across 18 assets; rescaled [-1,1]. Relative riskiness.
    - coverage: 18 assets, full window

**vol_scaled_momentum**  (4)
- ● `vol_scaled_mom_14d` [TS 14d] — in: ohlcv_spot.close,high,low
    - 14d return divided by 14d Parkinson vol (annualized, clip lower 1e-8); ts_standardize span=252. Risk-adjusted momentum.
    - coverage: 18 assets, full window
- ● `vol_scaled_mom_28d` [TS 28d] — in: ohlcv_spot.close,high,low
    - 28d return / 28d Parkinson vol; ts_standardize span=252.
    - coverage: 18 assets, full window
- ● `vol_scaled_mom_rv5m_14d` [TS 14d] — in: ohlcv_spot.close; realized_vol.rv_5m (+n_bars gate)
    - 14d return / rv_5m (drop days n_bars<200 -> NaN); both lagged to <=t; ts_standardize span=252. Uses superior 5m RV vol estimator.
    - coverage: 18 assets, 2017-09+; needs fs.realized_vol() accessor (NOT wired)
- ○ `garch_vol_norm_mom_14d` [TS 14d] — in: ohlcv_spot.close
    - Monthly-refit GARCH(1,1), 504d window, carry terminal state, forward-filter; 14d rolling sum of std residuals; ts_standardize span=252. Vol-normalized momentum (model-based).
    - coverage: 18 assets, full window (504d+ warmup)

**volume_turnover**  (3)
- ● `volume_trend_z_14d` [TS 14d] — in: ohlcv_spot.volume; ohlcv_spot.close
    - usd_volume=volume*close; 7d-smoothed log USD volume, 14d change; ts_standardize span=252. Rising volume confirms trend conviction.
    - coverage: 18 assets, full window
- ● `turnover_x_mom_interaction` [TS 7d] — in: ohlcv_spot.volume,close
    - Standardized volume times 7d price direction; high-volume directional moves = high conviction. ts_standardize span=252.
    - coverage: 18 assets, full window
- ● `obv_trend_z_14d` [TS 14d] — in: ohlcv_spot.close, volume
    - On-balance-volume = cumsum(sign(daily close change)*volume); 14d OBV change; ts_standardize span=252. Volume-confirmed price direction.
    - coverage: 18 assets, full window

**xs_momentum**  (4)
- ● `xsmom_7d` [XS 7d] — in: ohlcv_spot.close (panel)
    - 7d log-return panel; per-date cross-sectional z (mean/std across 18). Top performers = +.
    - coverage: 18 assets, full window
- ○ `xsmom_21d` [XS 21d] — in: ohlcv_spot.close (panel)
    - 21d log-return panel; per-date xs_standardize.
    - coverage: 18 assets, full window
- ● `xsmom_63d` [XS 63d] — in: ohlcv_spot.close (panel)
    - 63d log-return panel; per-date xs_standardize.
    - coverage: 18 assets, full window
- ● `xsmom_rank_21d` [XS 21d] — in: ohlcv_spot.close (panel)
    - 21d return panel; per-row percentile rank rescaled to [-1,1] (cross_sectional_rank in features.py). Rank is robust to outliers vs z.
    - coverage: 18 assets, full window

---

## CT — Contrarian / Mean-Reversion  (23 existing · 82 candidates)

Cataloged 23 existing/tested CT features from src/signals/books/ct.py (the 10-feature live book plus 5 ablated v2-addendum/autoresearch features, plus FeatureStore-derived inputs). The legacy ctl.py/cts.py modules no longer exist (CT replaced them); their signal ideas survive inside ct.py and are noted. Key code facts grounding the pool: (1) ts_standardize is causal EWMA with .shift(1) (signal_processing.py:19); xs_standardize is cross-sectional z (line 43); both clip to [-3,3]. (2) The CT book currently restricts mvrv/dvol/iv-skew to BTC/ETH only, but the prompt states MVRV/NUPL are now available for 12 assets (not sol/avax/near/rune/fil/inj; DOT frozen 2022-06) — a major expansion axis. (…


### Existing / previously-tested features

| Feature | Inputs | Transform | Status |
|---|---|---|---|
| `mvrv_zscore` | mvrv.mvrv (BTC/ETH only in code), ohlcv_spot.close | 84d rolling pctile rank of MVRV -> -(rank-0.5)*2 -> ts_standardize; transition-… | active |
| `funding_extreme` | funding_rate.rate | funding 14d mean -> -ts_standardize(span=504); transition-gated by sign(raw * (… | active |
| `dvol_fear` | dvol.dvol (BTC/ETH only) | ts_standardize(dvol, span=504). High implied vol = fear = contrarian long. Prio… | active |
| `liquidation_cascade` | liquidations.liq_long, liquidations.liq_short | liq_net = liq_long - liq_short; 7d rolling sum -> ts_standardize. Forced long-l… | active |
| `funding_divergence` | funding_rate.rate (panel) | 14d mean funding panel -> ewm(span=3) smooth -> xs_standardize(-f). Most-negati… | active |
| `recession_momentum` | vix.close, dxy.close | mean(ts_standardize(ewm10(vix)), ts_standardize(21d log-mom of ewm7(dxy))) -> t… | active |
| `iv_skew_25d` | options_chain (currency, delta, mid_iv, open_interest, opti… | put_IV_25d - call_IV_25d at nearest liquid expiry -> -ts_standardize. High put … | active-but-NaN (no options data) |
| `pc_oi_ratio` | options_chain (currency, open_interest, option_type, dte) —… | put_OI/call_OI (>=7 DTE) -> -ts_standardize. High P/C = bearish positioning = c… | active-but-NaN (no options data) |
| `oi_exhaustion` | open_interest.oi (panel) | 90d rolling pctile rank of OI -> (0.5-pct)*2 -> xs_standardize. Extreme-high OI… | ablated (weight 0.0; persistently fires SHORT in bull … |
| `fear_greed` | fear_greed.value (market-wide) | -ts_standardize(fg). Extreme fear = long. Broadcast to all assets. | ablated (weight 0.0; linear IC -0.109 at 21d, dvol_fea… |
| `return_skewness_extreme` | ohlcv_spot.close | 63d rolling skew of daily returns -> -ts_standardize. High positive skew (parab… | ablated (weight 0.0; SUSPICIOUS_IC 0.122 triggered ove… |
| `drawdown_convexity_extreme` | ohlcv_spot.close | 21d quadratic fit 2nd-deriv of log-price (compute_quadratic_convexity) -> -ts_s… | ablated (weight 0.0; composite -0.005 net negative lin… |
| `variance_ratio` | ohlcv_spot.close | Lo-MacKinlay (1988) VR = var(10d sum)/(10*var(1d)) over 252d -> -ts_standardize… | ablated (weight 0.0; IC 0.109 > overfit gate; microstr… |
| `xs_reversal_7d` | ohlcv_spot.close (panel), funding_rate.rate | -xs_standardize(7d panel log-return) * funding_gate(f14d>0). 7d crypto losers i… | ablated (weight 0.0; funding gate insufficient; overla… |
| `kalman_trend_deviation_scaler` | ohlcv_spot.close | Monthly-refit local-level Kalman; deviation=(log_px - level)/sqrt(P); /63d roll… | inactive stub (coeff 0; the standardized |deviation| i… |
| `mvrv_fd (frac-diff MVRV)` | mvrv.mvrv | frac_diff(mvrv, d=0.4) — stationary, preserves long-run cycle memory; ~150 NaN … | legacy/available (FeatureStore accessor; was core to e… |
| `nupl / nupl_fd` | nupl.nupl | NUPL = (MVRV-1)/MVRV cycle indicator; frac-diff d=0.4 variant. Accessor exists,… | legacy/available (unused by current CT book; prompt sa… |
| `copper_gold_ratio` | commodity_prices.copper, commodity_prices.gold | weekly ratio 12wk momentum -> 104wk z_score_normalize (tanh). Macro growth-vs-h… | legacy/available (TF-wired, not CT; candidate macro CT… |
| `credit_spread` | credit_spread.oas | 0.5*520wk pctile + 0.5*z(4wk diff), inverted, 104wk z. Wide spreads = risk-off;… | legacy/available (TF-wired; strong CT stress-regime ca… |
| `parkinson_vol` | ohlcv_spot.high, ohlcv_spot.low | sqrt(mean((1/(4ln2))(ln(H/L))^2, 21d)*252). Annualized vol; used for sizing. In… | active (infra; used for vol-scaling derived CT feature… |
| `breadth` | ohlcv_spot.close (panel) | fraction of universe > ma_window MA. Used by TF; low breadth extremes = washout… | active (TF infra; CT-candidate at extremes) |
| `long_short_ratio (accessor)` | long_short_ratio.ratio | daily long/short account ratio accessor. NOT consumed by ct.py currently. | available-unused (per S7: dense only from 2023-10; cro… |
| `weighted_composite + tanh` | all CT feature panels | NaN-aware weight-renormalized average -> tanh(composite/2) -> clip[-1,1]. This … | active (aggregation layer — informs that features are … |

### Expanded candidate pool (82)


**basis**  (4)
- ◑ `perp_basis_z` [TS 7-21d] — in: perp_basis.basis
    - rolling mean past; ts_standardize
    - coverage: 18, 2020->2026-05
- ● `perp_basis_xs_z` [XS 21d] — in: perp_basis.basis (panel)
    - per-asset rolling mean past; xs z at t
    - coverage: 18, 2020->2026-05
- ● `perp_basis_change` [TS 7d] — in: perp_basis.basis
    - diff past; ts_standardize
    - coverage: 18, 2020->2026-05
- ● `cme_basis_z` [TS 21d] — in: cme_basis.basis
    - causal EWMA z; weekday ffill
    - coverage: BTC-only data, market-wide broadcast

**breadth**  (1)
- ● `breadth_washout` [TS 50d] — in: ohlcv_spot.close (panel)
    - rolling MA past; fraction at t; ts_standardize; broadcast
    - coverage: 18, deep

**cross-sectional-reversal**  (3)
- ○ `xs_reversal_7d` [XS 21d] — in: ohlcv_spot.close (panel), funding_rate.rate
    - 7d return past; xs z at t; gate from lagged funding
    - coverage: 18, deep
- ● `xs_reversal_7d_ungated` [XS 7-21d] — in: ohlcv_spot.close (panel)
    - 7d return past; xs z at t
    - coverage: 18, deep
- ● `xs_reversal_28d` [XS 28d] — in: ohlcv_spot.close (panel)
    - 28d return past; xs z at t
    - coverage: 18, deep

**crowding**  (4)
- ◑ `long_short_ratio_z` [TS 21d] — in: long_short_ratio.ratio
    - causal EWMA z
    - coverage: 18, dense ~2023-10+ per S7 (short history)
- ● `long_short_ratio_pctrank` [TS 126-252d] — in: long_short_ratio.ratio
    - rolling rank past
    - coverage: 18, ~2023-10+
- ● `long_short_ratio_change` [TS 7d] — in: long_short_ratio.ratio
    - diff past; ts_standardize
    - coverage: 18, ~2023-10+
- ● `long_short_xs_z` [XS 21d] — in: long_short_ratio.ratio (panel)
    - per-asset ts z causal; xs z at t
    - coverage: 18, ~2023-10+

**dry-powder**  (2)
- ◑ `stablecoin_supply_ratio_change` [TS 21-63d] — in: stablecoin_supply.total, crypto_macro.btc_mcap_usd
    - ratio on lagged values; diff/pct_change past; ts_standardize; market-wide
    - coverage: market-wide, 2018+
- ● `stablecoin_supply_growth` [TS 28d] — in: stablecoin_supply.total
    - log change past; ts_standardize; market-wide
    - coverage: market-wide, 2018+

**exchange-flow**  (2)
- ◑ `exchange_netflow_z` [TS 21d] — in: exchange_flow.flow_in_usd, exchange_flow.flow_out_usd
    - rolling sum past; ts_standardize
    - coverage: BTC/ETH ONLY
- ● `exchange_inflow_spike` [TS 21d] — in: exchange_flow.flow_in_usd
    - rolling median past; ratio; ts_standardize
    - coverage: BTC/ETH ONLY

**extension-reversion**  (7)
- ● `drawdown_from_63d_high` [TS 63d] — in: ohlcv_spot.close
    - rolling max past; ratio; ts_standardize
    - coverage: 18, deep
- ● `price_distance_from_ma_z` [TS 50d] — in: ohlcv_spot.close
    - rolling mean/std past; ts_standardize
    - coverage: 18, deep
- ● `rsi_14` [TS 14d] — in: ohlcv_spot.close
    - rolling avg gains/losses on past; .shift(1)
    - coverage: 18, deep
- ○ `return_skewness_63d` [TS 63d] — in: ohlcv_spot.close
    - rolling skew past; ts_standardize
    - coverage: 18, deep
- ○ `drawdown_convexity_21d` [TS 21d] — in: ohlcv_spot.close
    - rolling polyfit on past window; ts_standardize
    - coverage: 18, deep
- ○ `variance_ratio_10_1` [TS 252d] — in: ohlcv_spot.close
    - rolling var on past sums; ts_standardize
    - coverage: 18, deep
- ○ `kalman_trend_deviation` [TS 21d] — in: ohlcv_spot.close
    - Kalman filtered forward on prediction window from prior-window state (causal, monthly refit); rolling std past
    - coverage: 18, deep

**funding**  (7)
- ○ `funding_extreme_z_504_ungated` [TS 21d] — in: funding_rate.rate
    - rolling mean past; ts_standardize causal
    - coverage: 18 assets, 2019-2020+
- ● `funding_level_z_252` [TS 7-21d] — in: funding_rate.rate
    - rolling mean + causal EWMA z
    - coverage: 18 assets
- ● `funding_change_21d` [TS 21d] — in: funding_rate.rate
    - diff on past; ts_standardize per-fold
    - coverage: 18 assets
- ● `funding_acceleration` [TS 14-21d] — in: funding_rate.rate
    - two diffs on past
    - coverage: 18 assets
- ● `funding_pctrank_252d` [TS 252d] — in: funding_rate.rate
    - rolling rank on past 252d
    - coverage: 18 assets
- ○ `funding_divergence_xs_z` [XS 21d] — in: funding_rate.rate (panel)
    - rolling+ewm on past per asset; xs z at date t
    - coverage: 18 assets
- ● `funding_divergence_xs_rank` [XS 21d] — in: funding_rate.rate (panel)
    - rolling mean past; xs rank at date t
    - coverage: 18 assets

**funding-basis**  (1)
- ● `funding_basis_spread` [TS 21d] — in: funding_rate.rate, perp_basis.basis
    - rolling means past; ts_standardize each; subtract at t
    - coverage: 18 assets where both exist; perp_basis 2020->2026-05

**funding-positioning**  (1)
- ● `funding_x_oi_interaction` [TS 21d] — in: funding_rate.rate, open_interest.oi
    - both legs causal (rolling/diff past + ts_standardize); product at t
    - coverage: 18 assets, OI 2020-09+

**illiquidity**  (2)
- ◑ `cs_spread_spike_z` [TS 7-21d] — in: spread_estimate.cs_spread_bps
    - causal EWMA z (estimator already causal per schema)
    - coverage: 18, 2017+
- ● `ar_spread_change` [TS 63d] — in: spread_estimate.ar_spread_bps
    - rolling median past; subtract; ts_standardize
    - coverage: 18, 2017+

**illiquidity-extension**  (1)
- ● `illiquidity_x_drawdown` [TS 21d] — in: spread_estimate.cs_spread_bps, ohlcv_spot.close
    - both causal; product at t
    - coverage: 18, 2017+

**implied-vol**  (4)
- ○ `dvol_z_504` [TS 21d] — in: dvol.dvol
    - causal EWMA z
    - coverage: BTC/ETH only, 2021+
- ● `dvol_momentum_21d` [TS 21d] — in: dvol.dvol
    - log change past; ts_standardize
    - coverage: BTC/ETH, 2021+
- ◑ `variance_risk_premium` [TS 21d] — in: dvol.dvol, realized_vol.rv_5m
    - rv_5m and dvol both lagged via .shift(1); subtract; ts_standardize per-fold
    - coverage: BTC/ETH (dvol limit), 2021+
- ● `dvol_minus_park_vol` [TS 21d] — in: dvol.dvol, ohlcv_spot.high/low
    - parkinson rolling past; subtract; ts_standardize
    - coverage: BTC/ETH, 2021+

**liquidation**  (5)
- ○ `liq_net_z_7d` [TS 21d] — in: liquidations.liq_long, liquidations.liq_short
    - rolling sum past; ts_standardize causal
    - coverage: 18 aggregated, 2021-09+ (short history — limits early CPCV folds)
- ● `liq_total_spike_z` [TS 7-21d] — in: liquidations.liq_total
    - rolling median past; ratio; ts_standardize
    - coverage: 18, 2021-09+
- ● `liq_long_share` [TS 7-21d] — in: liquidations.liq_long, liquidations.liq_total
    - rolling smooth past; ts_standardize
    - coverage: 18, 2021-09+
- ● `liq_imbalance_change` [TS 7d] — in: liquidations.liq_long, liquidations.liq_short
    - diff on past smoothed series
    - coverage: 18, 2021-09+
- ● `liq_cascade_xs_z` [XS 7-21d] — in: liquidations.liq_long, liquidations.liq_short (panel)
    - per-asset rolling sum past; xs z at t
    - coverage: 18, 2021-09+

**liquidation-extension**  (1)
- ● `liq_spike_x_drawdown` [TS 21d] — in: liquidations.liq_total, ohlcv_spot.close
    - both legs causal; product at t
    - coverage: 18, 2021-09+

**macro-growth**  (1)
- ○ `copper_gold_ratio` [TS weekly] — in: commodity_prices.copper, commodity_prices.gold
    - weekly resample last; pct_change past; rolling z; ffill
    - coverage: market-wide, 2014+

**macro-rates**  (1)
- ● `tips_10y_change` [TS 20d] — in: tips_10y.yield_value
    - diff past; ts_standardize; weekday ffill
    - coverage: market-wide weekday, 2018+

**macro-stress**  (5)
- ○ `recession_momentum` [TS 21d] — in: vix.close, dxy.close
    - ewm/rolling past; ts_standardize; market-wide broadcast
    - coverage: market-wide, weekday (ffill weekends)
- ● `vix_z_alone` [TS 21d] — in: vix.close
    - ewm past; ts_standardize; broadcast
    - coverage: market-wide weekday
- ● `vix_spike_ratio` [TS 63d] — in: vix.close
    - rolling median past; ratio; ts_standardize
    - coverage: market-wide weekday
- ○ `credit_spread_signal` [TS weekly] — in: credit_spread.oas
    - rolling pctile/diff past; causal z; weekly->ffill daily
    - coverage: market-wide, 2018+ (FRED)
- ● `credit_spread_change_z` [TS 20d] — in: credit_spread.oas
    - diff past; ts_standardize
    - coverage: market-wide, 2018+

**microstructure**  (2)
- ◑ `book_depth_imbalance_z` [TS 7-21d] — in: book_depth.depth_imbalance
    - rolling mean past; ts_standardize
    - coverage: 18, 2023-06+ (thin in 2022-bear — very short history)
- ● `book_depth_total_change` [TS 21d] — in: book_depth.bid_notional, book_depth.ask_notional
    - rolling mean past; log ratio; ts_standardize
    - coverage: 18, 2023-06+

**on-chain-activity**  (1)
- ● `addr_active_divergence` [TS 28d] — in: addr_active.active_addresses, ohlcv_spot.close
    - both legs causal (rolling change past); subtract at t
    - coverage: 11-12 assets (alts noisy), deep

**order-flow**  (4)
- ◑ `taker_buy_ratio_z` [TS 7-21d] — in: order_flow.taker_buy_ratio
    - causal EWMA z
    - coverage: 18, 2017+
- ◑ `cvd_momentum_z` [TS 21d] — in: order_flow.net_taker_base
    - cumsum/rolling past; ts_standardize
    - coverage: 18, 2017+
- ● `cvd_price_divergence` [TS 21d] — in: order_flow.net_taker_base, ohlcv_spot.close
    - both causal; subtract at t
    - coverage: 18, 2017+
- ● `taker_capitulation_x_drawdown` [TS 21d] — in: order_flow.taker_buy_ratio, ohlcv_spot.close
    - both legs causal; product at t
    - coverage: 18, 2017+

**positioning**  (5)
- ○ `oi_pctrank_90d` [TS 90d] — in: open_interest.oi
    - rolling rank past; ts_standardize
    - coverage: 18, 2020-09+
- ● `oi_change_21d` [TS 21d] — in: open_interest.oi
    - log change past; ts_standardize
    - coverage: 18, 2020-09+
- ● `oi_price_divergence` [TS 21d] — in: open_interest.oi, ohlcv_spot.close
    - both legs causal; subtract at t
    - coverage: 18, 2020-09+
- ● `oi_per_mcap` [TS 90d] — in: open_interest.oi, crypto_macro.btc_mcap_usd / ohlcv_spot (mcap proxy)
    - rolling rank past on ratio
    - coverage: 18 (mcap proxy via crypto_macro market-wide), 2020-09+
- ○ `oi_exhaustion_xs` [XS 90d] — in: open_interest.oi (panel)
    - per-asset rolling rank past; xs z at t
    - coverage: 18, 2020-09+

**regime-rotation**  (2)
- ● `btc_dominance_change` [TS 21d] — in: crypto_macro.btc_dominance_proxy
    - diff past; ts_standardize; market-wide broadcast
    - coverage: market-wide, 2019+
- ● `eth_btc_extension` [TS 63d] — in: crypto_macro.eth_btc
    - rolling mean past; ratio; ts_standardize
    - coverage: market-wide, 2019+

**sentiment**  (4)
- ○ `fear_greed_z` [TS 21d] — in: fear_greed.value
    - causal EWMA z; market-wide broadcast
    - coverage: market-wide, 2018+
- ◑ `fear_greed_extreme_flag` [TS 21d] — in: fear_greed.value
    - .shift(1); piecewise on past value
    - coverage: market-wide, 2018+
- ● `fear_greed_change_7d` [TS 7d] — in: fear_greed.value
    - diff past; ts_standardize
    - coverage: market-wide, 2018+
- ● `google_trends_spike` [TS weekly] — in: google_trends.svi
    - weekly pct_change past; rolling z; ffill to daily with limit
    - coverage: market-wide weekly, sparse

**valuation**  (10)
- ○ `mvrv_pctrank_84d` [TS 84d] — in: mvrv.mvrv
    - .shift(1) implicit via rolling on past; rolling(84,min30).rank(pct=True); per-fold no scaling needed (bounded 0-1)
    - coverage: 12 assets (NOT sol/avax/near/rune/fil/inj; DOT frozen 2022-06), deep
- ● `mvrv_ts_z_504` [TS 504d ba…] — in: mvrv.mvrv
    - ts_standardize already .shift(1) EWMA; clip[-3,3]
    - coverage: 12 assets
- ○ `mvrv_fracdiff_04` [TS long-me…] — in: mvrv.mvrv
    - frac_diff uses only past lags (causal); ~150 NaN warmup; ts_standardize per-fold
    - coverage: 12 assets
- ● `mvrv_momentum_21d` [TS 21d] — in: mvrv.mvrv
    - pct_change on past; .shift(1) to be safe
    - coverage: 12 assets
- ● `mvrv_acceleration` [TS 21d] — in: mvrv.mvrv
    - two diffs on past data; ts_standardize per-fold
    - coverage: 12 assets
- ● `mvrv_xs_rank` [XS 84d] — in: mvrv.mvrv (panel of 12)
    - each asset's own-history rank computed causally; then xs rank across assets at date t (no future)
    - coverage: 12 assets
- ○ `nupl_ts_z` [TS 504d] — in: nupl.value
    - ts_standardize causal EWMA
    - coverage: 12 assets
- ● `nupl_pctrank_84d` [TS 84d] — in: nupl.value
    - rolling rank on past
    - coverage: 12 assets
- ○ `nupl_fracdiff_04` [TS long-me…] — in: nupl.value
    - causal frac_diff lags; per-fold z
    - coverage: 12 assets
- ● `nupl_xs_z` [XS 84d] — in: nupl.value (panel)
    - own-history rank causal then xs z at date t
    - coverage: 12 assets

**vol-reversion**  (2)
- ◑ `realized_vol_spike_ratio` [TS 63d] — in: realized_vol.rv_5m
    - rolling median past; ratio; ts_standardize
    - coverage: 18, 2017+
- ● `realized_vol_x_drawdown` [TS 21d] — in: realized_vol.rv_5m, ohlcv_spot.close
    - both legs causal; product at t
    - coverage: 18, 2017+

---

## FC — Funding-Carry / Vol-Premium  (16 existing · 73 candidates)

Cataloged the FC book as it actually exists in src/signals/books/fc.py: 10 declared features — 4 active TS/XS (funding_persistence, relative_funding XS, funding_momentum XS, funding_stability) plus vrp and options_term_structure (BTC/ETH only), 4 ablated (funding_carry, oi_carry_pressure, cme_basis, msm_carry_regime stub), and funding_magnitude fully REMOVED in the 2026-04-07 orthogonality check (r=-0.951 with funding_carry). VRP is FC's strongest feature (IC +0.070 at 7d per the docstring); funding_persistence +0.049; funding_stability +0.014. I also pulled the funding/vol-adjacent features from the sibling CT book (funding_extreme gated 21d, funding_divergence XS, dvol_fear raw IV level) …


### Existing / previously-tested features

| Feature | Inputs | Transform | Status |
|---|---|---|---|
| `funding_carry` | funding_rate.rate | -ts_standardize(funding.rolling(14,min_periods=7).mean()); EWMA z span=252 with… | ablated (prior weight 0.0; IC=-0.036 at 7d; r=-0.951 w… |
| `funding_magnitude` | funding_rate.rate | ts_standardize(|funding_14d_avg|); larger absolute premium -> stronger signal. … | legacy/removed (2026-04-07 orthogonality check; r=-0.9… |
| `funding_persistence` | funding_rate.rate | same_sign=(sign(funding)==sign(funding_14d)); persist_frac=same_sign.rolling(21… | active (prior weight 1.0; IC=+0.049 at 7d, one of FC's… |
| `oi_carry_pressure` | open_interest.oi, funding_rate.rate | oi_z=ts_standardize(oi); raw=oi_z*sign(funding_14d); -ts_standardize(raw). High… | ablated (prior weight 0.0; IC=-0.042 at 7d; OIxsign in… |
| `relative_funding` | funding_rate.rate (panel) | funding_14d_panel=panel.rolling(14,min_periods=7).mean(); xs_standardize(-fundi… | active (prior weight 1.0; cross-sectional; mirror of C… |
| `funding_momentum` | funding_rate.rate (panel) | funding_14d_panel.ewm(span=3).mean().diff(28); EWM span=3 on diff; xs_standardi… | active (prior weight 1.0; cross-sectional; 28d change … |
| `cme_basis` | cme_basis.basis (BTC=F via yfinance, BTC only) | ffill to daily; -ts_standardize(basis). Contango=institutional short carry. Hor… | ablated (prior weight 0.0; IC=-0.053 at 7d; BTC-only w… |
| `funding_stability` | funding_rate.rate | funding_std=funding.rolling(28,min_periods=14).std().clip(lower=1e-8); ts_stand… | active (prior weight 1.0; IC=+0.014 at 7d; S18-64/65/6… |
| `vrp` | dvol.dvol (annualized IV %), parkinson_vol(30d, decimal->*1… | vrp_raw=DVOL-Parkinson30*100; vrp_fd=frac_diff(vrp_raw,d=0.4); clip(-5,5); ts_s… | active (prior weight 1.0; IC=+0.070 at 7d, FC's strong… |
| `options_term_structure` | options_chain (currency,dte,delta,mid_iv,open_interest,opti… | near ATM IV(7-14 DTE) minus far ATM IV(60-90 DTE), OI-filtered>=10M USD/bucket;… | active (prior weight 1.0; returns NaN if options_chain… |
| `msm_carry_regime` | funding_rate.rate | 2-state GaussianHMM on funding, monthly refit 504d window, 5 restarts, warm-sta… | ablated/stub (prior weight 0.0, model-based; activate … |
| `CT_funding_extreme` | funding_rate.rate | raw=-ts_standardize(funding_14d,span=504); gate fires only when raw*(funding_14… | active (cross-book reference; FC funding_carry is stru… |
| `CT_funding_divergence` | funding_rate.rate (panel) | funding_14d_panel.ewm(span=3).mean(); xs_standardize(-smoothed). Most-negative … | active (cross-book; identical construction to FC relat… |
| `CT_dvol_fear` | dvol.dvol (BTC/ETH only) | ts_standardize(dvol, span=504). High DVOL=fear=contrarian long. Horizon 21d. | active (cross-book; DVOL LEVEL not VRP; useful separat… |
| `carry_sleeve_overlay` | funding_rate.rate, book forecasts | FC-book dollar-tilt sleeve and XS dollar-neutral funding sleeve, risk-parity co… | ablated (2026-06-25 REJECTED standalone; FC-tilt Sharp… |
| `FeatureStore.parkinson_vol` | ohlcv_spot.high, ohlcv_spot.low | sigma2_daily=(1/(4 ln2))*ln(H/L)^2; ann=sqrt(rolling(window).mean()*252); defau… | active (building block; realized-vol estimator used in… |

### Expanded candidate pool (73)


**VRP**  (4)
- ○ `vrp_btc_eth` [TS 7d] — in: dvol.dvol, parkinson_vol(30)
    - DVOL minus 30d Parkinson (in %); frac_diff d=0.4 for stationarity; clip; EWMA-z. Exactly the active feature.
    - coverage: BTC/ETH only
- ● `vrp_rv5m_btc_eth` [TS 7d] — in: dvol.dvol, realized_vol.rv_5m
    - VRP=DVOL(%) minus rv_5m (annualized 5m RV, in % units); EWMA-z. Read realized_vol via fs.store.query('realized_vol',symbol=...,columns=['rv_5m']); use rv_5m.shift(1) explicitly since it is same-day RV.
    - coverage: BTC/ETH only (DVOL); rv_5m 18 assets 2017+
- ● `vrp_ratio_btc_eth` [TS 7d] — in: dvol.dvol, realized_vol.rv_5m
    - Implied/realized ratio (multiplicative VRP) instead of difference; EWMA-z; rv_5m shifted.
    - coverage: BTC/ETH only
- ● `vrp_momentum_btc_eth` [TS 7d] — in: dvol.dvol, realized_vol.rv_5m
    - 14d change of 14d-avg VRP; EWMA-z; rv_5m shifted.
    - coverage: BTC/ETH only

**book-depth**  (2)
- ● `depth_imbalance_z` [TS 7d] — in: book_depth.depth_imbalance
    - 7d-avg order-book depth imbalance (bid-ask)/(bid+ask); EWMA-z; lagged. fs.store.query('book_depth').
    - coverage: 18 assets, 2023-06+ (thin in 2022 bear)
- ● `book_depth_total_z` [TS 7d] — in: book_depth.bid_notional, book_depth.ask_notional
    - 7d-avg total book depth; EWMA-z; lagged.
    - coverage: 18 assets, 2023-06+

**carry-flow-interaction**  (3)
- ○ `funding_x_oi_interaction` [TS 7d] — in: funding_rate.rate, open_interest.oi
    - OI z-score times funding sign, negated, re-z. Exactly the ablated oi_carry_pressure.
    - coverage: 18 assets; OI 2020-09+
- ● `funding_x_oi_change` [TS 7d] — in: funding_rate.rate, open_interest.oi
    - Funding sign times 7d OI growth; EWMA-z. Rising OI into positive funding = crowding building.
    - coverage: 18 assets; OI 2020-09+
- ● `funding_x_cvd` [TS 7d] — in: funding_rate.rate, order_flow.net_taker_base
    - Funding sign times standardized CVD; EWMA-z; both lagged.
    - coverage: 18 assets

**carry-liq-interaction**  (1)
- ● `funding_x_liq` [TS 7d] — in: funding_rate.rate, liquidations.liq_long, liquidations.liq_short
    - Funding level times net liquidations; EWMA-z; both lagged.
    - coverage: 18; liq 2021-09+

**carry-net**  (2)
- ● `funding_carry_net_of_basis` [TS 7d] — in: funding_rate.rate, perp_basis.basis
    - Net carry to long-perp/short-spot: funding earned minus perp premium paid. Read perp_basis via fs.store.query('perp_basis',symbol=...,columns=['basis']); both legs 14d-avg, EWMA-z.
    - coverage: 18 assets; perp_basis 2020->2026-05 (ENDS 2026-05)
- ● `funding_minus_basis_divergence` [TS 7d] — in: funding_rate.rate, perp_basis.basis
    - Spread between funding and basis (two carry channels that should co-move); EWMA-z.
    - coverage: 18 assets, perp_basis ->2026-05

**carry-positioning-interaction**  (1)
- ● `funding_x_lsr` [TS 7d] — in: funding_rate.rate, long_short_ratio.ratio
    - Funding sign times retail long/short skew; EWMA-z; ratio lagged. fs.store.query('long_short_ratio').
    - coverage: 18 assets; LSR 2020-09+

**carry-vol-interaction**  (2)
- ● `carry_to_vol_ratio` [TS 7d] — in: funding_rate.rate, realized_vol.rv_5m
    - Risk-adjusted carry: carry per unit realized vol; EWMA-z; rv_5m shifted.
    - coverage: 18 assets
- ● `carry_x_vrp_btc_eth` [TS 7d] — in: funding_rate.rate, dvol.dvol, realized_vol.rv_5m
    - Interaction of carry signal and VRP signal (both already shifted/EWMA-z), elementwise product.
    - coverage: BTC/ETH only

**funding-XS**  (6)
- ○ `relative_funding_xs_14d` [XS 7d] — in: funding_rate.rate (panel)
    - Panel of 14d-avg funding, cross-sectional z each date, negated. Exactly the active XS feature.
    - coverage: 18 assets
- ● `relative_funding_xs_7d` [XS 7d] — in: funding_rate.rate (panel)
    - 7d-avg funding panel, XS-z, negate.
    - coverage: 18 assets
- ● `funding_xs_rank_pct` [XS 7d] — in: funding_rate.rate (panel)
    - Percentile rank (not z) of negated 14d funding across 18 assets, rescaled [-1,1]. Robust to outliers vs xs_standardize.
    - coverage: 18 assets
- ○ `funding_momentum_xs_28d` [XS 7d] — in: funding_rate.rate (panel)
    - Exactly the existing XS funding_momentum: double-EWM 28d diff of 14d funding, XS-z.
    - coverage: 18 assets
- ● `funding_momentum_xs_rank` [XS 7d] — in: funding_rate.rate (panel)
    - Percentile rank of 28d funding change across assets, [-1,1].
    - coverage: 18 assets
- ● `funding_stability_xs_rank` [XS 7d] — in: funding_rate.rate (panel)
    - Per-asset inverse-funding-vol, ranked cross-sectionally each date, [-1,1].
    - coverage: 18 assets

**funding-level**  (7)
- ○ `funding_carry_14d` [TS 7d] — in: funding_rate.rate
    - 14d trailing mean of daily funding; ts_standardize applies shift(1) EWMA z internally; negate.
    - coverage: 18 assets, funding deep 2019/2020+
- ● `funding_carry_7d` [TS 7d] — in: funding_rate.rate
    - 7d trailing mean funding, EWMA-z, negate; shift(1) inside ts_standardize.
    - coverage: 18 assets
- ● `funding_carry_28d` [TS 28d] — in: funding_rate.rate
    - 28d trailing mean funding, EWMA-z, negate.
    - coverage: 18 assets
- ● `funding_carry_63d` [TS 63d] — in: funding_rate.rate
    - 63d (quarter) trailing mean funding, EWMA-z, negate.
    - coverage: 18 assets
- ● `funding_raw_level` [TS 1d] — in: funding_rate.rate
    - Daily funding EWMA-z directly; let ML decide sign; shift(1) inside ts_standardize.
    - coverage: 18 assets
- ● `funding_zscore_self_504d` [TS 7d] — in: funding_rate.rate
    - 14d-avg funding, EWMA-z with 504d (2yr) span — long-memory standardization (matches CT funding_extreme span).
    - coverage: 18 assets
- ◑ `funding_extreme_gated` [TS 21d] — in: funding_rate.rate
    - CT funding_extreme construction: extremity AND 21d direction agree before firing; all terms shifted/rolling.
    - coverage: 18 assets

**funding-magnitude**  (1)
- ◑ `funding_magnitude_14d` [TS 7d] — in: funding_rate.rate
    - Absolute value of 14d avg funding, EWMA-z; shift(1) inside.
    - coverage: 18 assets

**funding-momentum**  (3)
- ● `funding_momentum_ts_28d` [TS 7d] — in: funding_rate.rate
    - 14d-avg funding minus its value 28d ago (4-week change), EWMA-z; per-asset TS version of the XS funding_momentum.
    - coverage: 18 assets
- ● `funding_momentum_ts_14d` [TS 7d] — in: funding_rate.rate
    - 7d-avg funding minus value 14d ago, EWMA-z.
    - coverage: 18 assets
- ● `funding_acceleration` [TS 7d] — in: funding_rate.rate
    - Second difference (14d) of 14d-avg funding = acceleration, EWMA-z.
    - coverage: 18 assets

**funding-persistence**  (3)
- ○ `funding_persistence_21d` [TS 7d] — in: funding_rate.rate
    - Fraction of last 21d where daily funding sign matches 14d-avg sign; EWM-smoothed; EWMA-z. Exactly the active feature.
    - coverage: 18 assets
- ● `funding_persistence_63d` [TS 7d] — in: funding_rate.rate
    - Same sign-match fraction over 63d window; EWMA-z.
    - coverage: 18 assets
- ● `funding_sign_run_length` [TS 7d] — in: funding_rate.rate
    - Count consecutive prior days where sign(funding_14d) unchanged (reset on flip), computed on shifted series; EWMA-z. Causal running counter.
    - coverage: 18 assets

**funding-seasonal**  (1)
- ● `funding_seasonality_residual` [TS 7d] — in: funding_rate.rate
    - Deseasonalized funding: subtract 28d trailing mean; EWMA-z. DOW dummies are calendar-derived (lookahead-free).
    - coverage: 18 assets

**funding-stability**  (4)
- ○ `funding_stability_28d` [TS 7d] — in: funding_rate.rate
    - Inverse 28d rolling std of funding; EWMA-z. Exactly the active feature (no EWM — S18 confirmed EWM regresses).
    - coverage: 18 assets
- ● `funding_stability_14d` [TS 7d] — in: funding_rate.rate
    - Inverse 14d rolling std of funding; EWMA-z.
    - coverage: 18 assets
- ● `funding_stability_63d` [TS 7d] — in: funding_rate.rate
    - Inverse 63d rolling std of funding; EWMA-z.
    - coverage: 18 assets
- ● `funding_vol_raw_28d` [TS 7d] — in: funding_rate.rate
    - 28d rolling std of funding, EWMA-z (NOT inverted).
    - coverage: 18 assets

**funding-term**  (2)
- ● `funding_term_spread_7v28` [TS 7d] — in: funding_rate.rate
    - Short-minus-long funding average = funding term-structure slope; EWMA-z.
    - coverage: 18 assets
- ● `funding_term_spread_14v63` [TS 7d] — in: funding_rate.rate
    - 14d minus 63d funding average; EWMA-z.
    - coverage: 18 assets

**implied-vol**  (2)
- ◑ `dvol_level_btc_eth` [TS 7d] — in: dvol.dvol
    - Raw DVOL implied-vol level, EWMA-z 504 span. Exactly CT dvol_fear construction.
    - coverage: BTC/ETH only
- ● `dvol_momentum_btc_eth` [TS 7d] — in: dvol.dvol
    - 14d change in DVOL; EWMA-z.
    - coverage: BTC/ETH only

**iv-term**  (2)
- ○ `iv_term_structure_btc_eth` [TS 7d] — in: options_chain (currency,dte,delta,mid_iv,open_interest)
    - OI-filtered ATM IV by DTE bucket per date; near-far; EWMA-z; negate. Exactly the active options_term_structure feature.
    - coverage: BTC/ETH only; needs options_chain backfill
- ● `iv_term_slope_raw_btc_eth` [TS 7d] — in: options_chain
    - Far minus near ATM IV; EWMA-z; no sign flip — let ML learn sign.
    - coverage: BTC/ETH only

**liquidations**  (2)
- ◑ `liq_imbalance_7d` [TS 7d] — in: liquidations.liq_long, liquidations.liq_short
    - 7d net long-minus-short liquidations; EWMA-z. fs.store.query('liquidations'). Same construction as CT liquidation_cascade (sign kept generic).
    - coverage: 18 aggregated; 2021-09+
- ● `liq_total_z_7d` [TS 7d] — in: liquidations.liq_total
    - 7d total liquidations; EWMA-z.
    - coverage: 18 aggregated; 2021-09+

**macro-liquidity**  (2)
- ◑ `stablecoin_supply_roc_14d` [TS 7d] — in: stablecoin_supply.total
    - 14d ROC of total stablecoin supply; rolling 90d z (z_score_normalize uses trailing rolling). Market-wide, broadcast to all assets. fs.store.query('stablecoin_supply').
    - coverage: market-wide, 2018+
- ◑ `stablecoin_ssr_roc` [TS 7d] — in: crypto_macro.btc_mcap_usd, stablecoin_supply.total
    - Stablecoin Supply Ratio ROC; rolling z. Both market-wide tables; broadcast. All inputs prior-day.
    - coverage: market-wide, 2019+

**macro-rotation**  (2)
- ● `btc_dominance_momentum` [TS 7d] — in: crypto_macro.btc_dominance_proxy
    - 14d change in within-universe BTC dominance; EWMA-z; market-wide broadcast; lagged.
    - coverage: market-wide, 2019+
- ● `eth_btc_momentum` [TS 7d] — in: crypto_macro.eth_btc
    - 14d ETH/BTC momentum; EWMA-z; broadcast; lagged.
    - coverage: market-wide, 2019+

**macro-vol**  (1)
- ● `vix_level_z` [TS 7d] — in: vix.close
    - VIX EWMA-z; market-wide broadcast; weekday ffill; lagged via ts_standardize.
    - coverage: market-wide (weekdays), deep

**microstructure-cost**  (1)
- ● `spread_bps_z` [TS 7d] — in: spread_estimate.cs_spread_bps
    - 7d-avg Corwin-Schultz spread; EWMA-z; lagged. fs.store.query('spread_estimate').
    - coverage: 18 assets, 2017+

**open-interest**  (2)
- ● `oi_momentum_7d` [TS 7d] — in: open_interest.oi
    - 7d OI growth rate; EWMA-z.
    - coverage: 18 assets; OI 2020-09+
- ● `oi_level_z` [TS 7d] — in: open_interest.oi
    - OI level EWMA-z; shift(1) inside.
    - coverage: 18 assets; OI 2020-09+

**order-flow**  (2)
- ● `cvd_momentum_14d` [TS 7d] — in: order_flow.net_taker_base
    - 14d cumulative CVD delta (taker buy-sell imbalance); EWMA-z. fs.store.query('order_flow',columns=['net_taker_base']); net_taker_base used with shift(1).
    - coverage: 18 assets, 2017+
- ● `taker_buy_ratio_z` [TS 7d] — in: order_flow.taker_buy_ratio
    - 7d-avg taker buy fraction (0..1); EWMA-z; lagged.
    - coverage: 18 assets, 2017+

**order-flow-interaction**  (1)
- ● `cvd_x_price_divergence` [TS 7d] — in: order_flow.net_taker_base, ohlcv_spot.close
    - Difference of standardized 14d CVD and standardized 14d return; EWMA-z. CVD up while price flat = absorption/divergence. Both inputs lagged.
    - coverage: 18 assets, 2017+

**perp-basis**  (4)
- ● `perp_basis_level_14d` [TS 7d] — in: perp_basis.basis
    - 14d-avg perp-spot basis (perp_close-spot_close)/spot_close; EWMA-z. fs.store.query('perp_basis').
    - coverage: 18 assets, 2020->2026-05
- ● `perp_basis_momentum_28d` [TS 7d] — in: perp_basis.basis
    - 28d change of 14d-avg basis; EWMA-z.
    - coverage: 18 assets, 2020->2026-05
- ● `perp_basis_vol_28d` [TS 7d] — in: perp_basis.basis
    - 28d rolling std of basis; EWMA-z.
    - coverage: 18 assets, 2020->2026-05
- ● `perp_basis_xs_rank` [XS 7d] — in: perp_basis.basis (panel)
    - Build 18-wide panel of 14d-avg basis; cross-sectional z each date (same-date across assets only).
    - coverage: 18 assets, 2020->2026-05

**positioning**  (2)
- ● `lsr_level_z` [TS 7d] — in: long_short_ratio.ratio
    - Long/short account ratio EWMA-z; shift(1) inside.
    - coverage: 18 assets; 2020-09+
- ● `lsr_momentum_14d` [TS 7d] — in: long_short_ratio.ratio
    - 14d change in LSR; EWMA-z.
    - coverage: 18 assets; 2020-09+

**realized-vol**  (1)
- ● `realized_vol_level_28d` [TS 7d] — in: realized_vol.rv_5m
    - 28d-avg of annualized 5m RV; EWMA-z; rv_5m shifted. fs.store.query('realized_vol').
    - coverage: 18 assets, 2017+

**regime-model**  (1)
- ○ `msm_carry_regime_prob` [TS 7d] — in: funding_rate.rate
    - Rolling-window HMM fit only on past funding; posteriors predicted forward on held-out window (mirrors RegimeHMM). No full-sample fit. Exactly the stub.
    - coverage: 18 assets

**rv-term**  (2)
- ◑ `rv_term_structure_5v28` [TS 7d] — in: realized_vol.rv_5m
    - 5d/28d realized-vol ratio (vol term structure); EWMA-z; rv_5m shifted.
    - coverage: 18 assets, 2017+
- ● `rv_term_structure_14v63` [TS 7d] — in: realized_vol.rv_5m
    - 14d/63d RV ratio; EWMA-z; rv_5m shifted.
    - coverage: 18 assets, 2017+

**tradfi-basis**  (1)
- ○ `cme_basis_btc` [TS 7d] — in: cme_basis.basis (BTC only)
    - CME BTC futures basis, ffill weekday gaps, EWMA-z, negate. Exactly the ablated feature.
    - coverage: BTC only, weekday

**vol-estimator-spread**  (1)
- ● `parkinson_minus_rv5m` [TS 7d] — in: parkinson_vol(28), realized_vol.rv_5m
    - Spread between range-based and 5m-RV vol estimators (jump/overnight-gap proxy); EWMA-z; both inputs lagged.
    - coverage: 18 assets

**vol-of-vol**  (2)
- ● `vol_of_vol_btc_eth` [TS 7d] — in: dvol.dvol
    - 28d rolling std of DVOL (vol of implied vol); EWMA-z.
    - coverage: BTC/ETH only
- ● `vol_of_vol_realized` [TS 7d] — in: realized_vol.rv_5m
    - 28d rolling std of annualized 5m RV; EWMA-z; rv_5m used with shift(1).
    - coverage: 18 assets, 2017+

---

## CROSS-BOOK — Regime & Market-Wide  (29 existing · 65 candidates)

Cataloged 28 existing cross-book / market-wide / regime features grounded in real code (TF/CT/FC books, FeatureStore, combiner IC-routing + regime-authority, rule-based + HMM regime layers) and expanded into a 50-feature candidate pool spanning liquidity (stablecoin supply growth/accel/composition), rotation (BTC dominance momentum, ETH/BTC relative strength, total mcap trend/drawdown), vol regime (RV-based vol-of-vol, market RV level/ratio, DVOL change), macro risk-on/off (decomposed VIX/DXY level+momentum, TIPS real-rate, recession prob, copper/gold level+accel, credit spread — both wired and currently-unused accessors), sentiment (google_trends, fear_greed change), aggregate positioning …


### Existing / previously-tested features

| Feature | Inputs | Transform | Status |
|---|---|---|---|
| `copper_gold` | commodity_prices.copper, commodity_prices.gold | weekly-Friday ratio copper/gold; 12-week pct_change momentum; z_score_normalize… | active (TF prior weight 0.05) |
| `credit_spread` | credit_spread.oas (ICE BofA HY OAS) | weekly-Friday OAS; composite = -0.5*rolling(520,min52).rank(pct) - 0.5*z(diff(4… | active (TF prior weight 0.05); NOTE only 798 rows 2023… |
| `recession_momentum` | vix.close, dxy.close | vix_z = ts_standardize(EWM(vix,span=10)); dxy_mom_z = ts_standardize(21d log mo… | active (CT prior weight 1.0) |
| `fear_greed` | fear_greed.value (Alternative.me 0-100) | fg_z = -ts_standardize(raw). Market-wide broadcast to all assets. Extreme fear … | ABLATED (CT weight 0.0; IC=-0.109 at 21d, dvol_fear ca… |
| `breadth (TF)` | ohlcv_spot.close panel (18 assets) | mkt_breadth = fraction of universe with positive 14d return (NaN-aware row mean… | active (TF prior weight 1.0) |
| `breadth_ma (FeatureStore)` | ohlcv_spot.close panel | fraction of assets above their ma_window-day MA (TFL uses 50, TFS uses 20). Dai… | active helper (used by regime + legacy books) |
| `vol_dispersion` | ohlcv_spot.high/low (Parkinson vol 14d panel) | rel_vol = park_vol_sym / mean(park_vol across universe); signed by sign(tsmom_7… | active (TF prior weight 1.0) |
| `btc_leadlag` | ohlcv_spot.close (BTC 7d return) | btc_7d_ret = EWM(BTC 7d log return, span=3); assigned to every non-BTC asset (B… | active (TF prior weight 1.0) |
| `xsmom_21d` | ohlcv_spot.close panel (21d log returns) | xs_standardize(21d log return panel). Cross-sectional momentum. Horizon: 21d. | ABLATED (TF weight 0.0; adds cross-book corr at 14d) |
| `funding_divergence / relative_funding` | funding_rate.rate panel (18 assets) | xs_standardize(-funding_14d_panel) (EWM span=3 smoothed in CT). Most-negative-f… | active (CT & FC prior weight 1.0) |
| `funding_momentum (XS)` | funding_rate.rate panel | xs_standardize of 28d diff of EWM-smoothed 14d funding panel. Rising funding cr… | active (FC prior weight 1.0) |
| `oi_exhaustion (XS)` | open_interest.oi panel | per-asset 90d (oi-min)/(max-min) pct rank; (0.5-rank)*2; xs_standardize. Extrem… | ABLATED (CT weight 0.0; fires persistently short in bu… |
| `oi_momentum (TS)` | open_interest.oi | 14d pct_change of EWM(oi,span=3), clip +/-5, EWM(span=10), ts_standardize. Grow… | active (TF prior weight 2.0) |
| `dvol_fear` | dvol.dvol (BTC/ETH only) | ts_standardize(dvol, span=504). High DVOL = fear = contrarian long. Market-vol-… | active (CT prior weight 2.0) |
| `vrp (FC)` | dvol.dvol, ohlcv_spot.high/low (Parkinson 30d) | VRP = DVOL_pct - Parkinson30_pct; frac_diff(d=0.4); clip +/-5; ts_standardize. … | active (FC prior weight 1.0) |
| `cme_basis` | cme_basis.basis (BTC=F futures, BTC-only weekday) | -ts_standardize(ffilled basis). Contango = institutional positioning. BTC-only.… | ABLATED (FC weight 0.0; IC=-0.053 at 7d, BTC-only week… |
| `regime: vol_ratio` | ohlcv_spot.close (market/BTC vol) | vol_30 / vol_90 (close-to-close). >threshold = elevated short-term vol. Hard re… | active (regime gate) |
| `regime: ADX(14)` | ohlcv_spot.high/low/close | Wilder ADX(14) with EMA smoothing span=2*period-1. Trend-strength magnitude. Re… | active (regime gate); TF scaler version is no-op (S20 … |
| `regime HMM: xs_dispersion` | ohlcv_spot.close panel (daily log returns) | cross-sectional std of daily log returns across all assets. HMM feature 3. Cros… | active (HMM input) |
| `regime HMM: apmem_innovation` | ohlcv_spot.high/low (Parkinson vol 21d) | log(Parkinson_vol / EWM(Parkinson_vol, span=21)), cross-asset mean. Vol-surpris… | active (HMM input) |
| `regime HMM: autocorr_lag5` | ohlcv_spot.close (daily log returns) | 20d rolling lag-5 autocorrelation of daily returns, cross-asset mean. HMM featu… | active (HMM input) |
| `regime HMM: signed_breadth` | ohlcv_spot.close panel | fraction of assets with positive 14d return rescaled to [-1,+1]. HMM feature 5.… | active (HMM input) |
| `book IC routing weights (rolling)` | book_scores panels + returns_panel | expanding-window monthly-refit per-asset Spearman IC of each book vs 7d fwd ret… | active (v5 default daily mode) |
| `regime authority M(t)` | book_scores, returns_panel, regime_states | causal expanding per-regime per-book mean cross-sectional IC -> within-regime a… | opt-in (authority_override; default heuristic SCALAR_M… |
| `vix (raw macro)` | vix.close | raw weekday close; consumed via recession_momentum. Equity implied-vol risk pro… | active (input to recession_momentum) |
| `dxy (raw macro)` | dxy.close (UUP proxy) | raw weekday close; 21d momentum consumed via recession_momentum. Dollar risk-on… | active (input to recession_momentum) |
| `tips_10y (raw macro)` | tips_10y.yield_value (FRED DFII10) | raw 10y real yield, weekday. Accessor exists but NOT consumed by any active boo… | infrastructure (accessor present, unused) |
| `recession_prob (raw macro)` | recession_prob.prob (FRED RECPROUSM156N) | raw smoothed recession probability 0-100, daily. Accessor exists but NOT consum… | infrastructure (accessor present, unused) |
| `google_trends (raw)` | google_trends.svi (Bitcoin weekly SVI) | raw weekly SVI; docstring guidance = pct_change(4) then z_score_normalize. Acce… | infrastructure (accessor present, unused) |

### Expanded candidate pool (65)


**aggregate-positioning (market-wide)**  (5)
- ● `aggregate_funding_level` [TS 14d avg…] — in: funding_rate.rate (all 18)
    - .shift(1); rolling z per fold.
    - coverage: 18 assets, deep 2019-2020+
- ● `aggregate_funding_momentum` [TS 28d] — in: funding_rate.rate (all 18)
    - .shift(1); rolling z per fold.
    - coverage: 18 assets 2019-2020+
- ● `aggregate_funding_dispersion` [TS 14d] — in: funding_rate.rate (all 18)
    - .shift(1); rolling z per fold.
    - coverage: 18 assets
- ● `aggregate_oi_growth` [TS 14d] — in: open_interest.oi (all 18)
    - .shift(1); EWM/clip then rolling z per fold.
    - coverage: 18 assets 2020-09+
- ● `aggregate_oi_drawup_extreme` [TS 90d] — in: open_interest.oi (all 18)
    - .shift(1); rolling rank causal.
    - coverage: 18 assets 2020-09+

**basis-stress (cross-sectional)**  (1)
- ◑ `perp_basis_stress_xs` [XS 63d roll] — in: perp_basis.basis (all 18)
    - .shift(1) on rolling stats; z per fold. NEEDS fs.perp_basis accessor.
    - coverage: 18 assets 2020+, ENDS 2026-05-31 (staler than funding)

**basis-stress (market-wide)**  (1)
- ● `market_perp_basis_mean` [TS span=252] — in: perp_basis.basis (all 18)
    - .shift(1); rolling z per fold.
    - coverage: 18 assets 2020+ to 2026-05

**co-movement regime (market-wide)**  (1)
- ● `avg_pairwise_correlation` [TS 63d] — in: ohlcv_spot.close panel (daily returns)
    - .shift(1); rolling corr causal; z per fold.
    - coverage: 18 assets, full history

**cross-asset beta (cross-sectional)**  (1)
- ● `btc_beta_xs` [XS 63d] — in: ohlcv_spot.close (asset + BTC daily returns)
    - .shift(1); rolling cov/var causal; z per fold.
    - coverage: 18 assets, full history

**cross-asset beta (market-wide)**  (1)
- ● `btc_beta_dispersion` [TS 63d] — in: ohlcv_spot.close (all 18 vs BTC)
    - .shift(1); rolling causal; z per fold.
    - coverage: 18 assets

**cross-market vol (market-wide)**  (1)
- ● `vix_crypto_vol_spread` [TS level] — in: vix.close, realized_vol.rv_5m (BTC)
    - .shift(1) both; weekday-ffill VIX; z per fold.
    - coverage: BTC rv 2017+, VIX 2014+

**dispersion-regime (market-wide)**  (2)
- ○ `xs_return_dispersion` [TS 1d/21d] — in: ohlcv_spot.close panel
    - .shift(1); rolling causal; z per fold.
    - coverage: 18 assets 2017+
- ● `xs_vol_dispersion` [TS level] — in: realized_vol.rv_5m (all 18)
    - .shift(1); z per fold.
    - coverage: 18 assets 2017+

**illiquidity (cross-sectional)**  (1)
- ◑ `illiquidity_premium_xs` [XS ewm3, s…] — in: spread_estimate.cs_spread_bps, spread_estimate.ar_spread_bps
    - .shift(1); z per fold.
    - coverage: 18 assets 2017+

**interaction (cross-sectional)**  (1)
- ● `dominance_x_breadth` [XS 28d] — in: crypto_macro.btc_dominance_proxy, ohlcv_spot.close panel
    - change-not-level; .shift(1); z per fold.
    - coverage: market-wide 2019-06+

**interaction (market-wide)**  (1)
- ● `stablecoin_growth_x_funding` [TS 28d] — in: stablecoin_supply.total, funding_rate.rate (xs-mean)
    - .shift(1) both legs; z per fold; NEEDS accessors.
    - coverage: market-wide 2019-2020+

**liquidity-regime (market-wide)**  (5)
- ◑ `stablecoin_supply_growth_28d` [TS 28d] — in: stablecoin_supply.total
    - .shift(1) on supply before log-growth (supply reported with lag); rolling/EWM z only; fit z per fold.
    - coverage: market-wide, 2018-01+ (n=3099); covers 2022 bear (~-15% contraction) + recovery
- ● `stablecoin_supply_growth_84d` [TS 84d] — in: stablecoin_supply.total
    - .shift(1); expanding/rolling z per fold.
    - coverage: market-wide 2018+
- ● `stablecoin_supply_accel` [TS 28d acc…] — in: stablecoin_supply.total
    - .shift(1); diff-of-diff causal; z per fold.
    - coverage: market-wide 2018+
- ● `usdt_usdc_share_shift` [TS 28d] — in: stablecoin_supply.usdt, stablecoin_supply.usdc
    - .shift(1); rolling z per fold.
    - coverage: market-wide; usdc full from ~2018-09
- ● `stablecoin_dominance_vs_mcap` [TS 28d] — in: stablecoin_supply.total, crypto_macro.btc_mcap_usd
    - .shift(1) both series; rolling z per fold.
    - coverage: market-wide, 2019-06+ (mcap start)

**macro interaction (market-wide)**  (1)
- ● `dxy_btc_interaction` [TS 21d] — in: dxy.close, ohlcv_spot.close (BTC)
    - .shift(1) both; weekday-ffill; z per fold.
    - coverage: 2014+ weekday / BTC full

**macro risk-on/off (market-wide)**  (12)
- ● `vix_level_z` [TS span=252] — in: vix.close
    - .shift(1) via ts_standardize internal history; weekday ffill to daily; z per fold.
    - coverage: 2014+ weekday
- ● `vix_momentum_21d` [TS 21d] — in: vix.close
    - .shift(1); weekday-ffill; z per fold.
    - coverage: 2014+ weekday
- ● `dxy_momentum_21d` [TS 21d] — in: dxy.close
    - .shift(1); weekday-ffill; z per fold.
    - coverage: 2014+ weekday
- ● `dxy_level_z` [TS span=504] — in: dxy.close
    - .shift(1); weekday-ffill; z per fold.
    - coverage: 2014+ weekday
- ● `tips_10y_level_z` [TS span=504] — in: tips_10y.yield_value
    - .shift(1); weekday-ffill; z per fold.
    - coverage: 2010+ weekday (accessor exists, unused)
- ● `tips_10y_change_63d` [TS 63d] — in: tips_10y.yield_value
    - .shift(1); rolling z per fold.
    - coverage: 2010+ weekday
- ● `recession_prob_level` [TS level] — in: recession_prob.prob
    - .shift(1); FRED is lagged-published so use as-of; z per fold.
    - coverage: 2010+ (accessor exists, unused)
- ● `recession_prob_change` [TS 63d] — in: recession_prob.prob
    - .shift(1); rolling z per fold.
    - coverage: 2010+
- ● `copper_gold_level_z` [TS level, …] — in: commodity_prices.copper, commodity_prices.gold
    - weekly Friday resample; rolling z per fold (weekly-last is causal as-of Friday).
    - coverage: 2017+ (commodity_prices n=2384)
- ● `copper_gold_accel` [TS 12w acc…] — in: commodity_prices.copper, commodity_prices.gold
    - weekly resample; diff-of-diff causal; z per fold.
    - coverage: 2017+
- ● `credit_spread_level_z` [TS level, …] — in: credit_spread.oas
    - weekly resample; rolling z per fold.
    - coverage: ONLY 2023-06+ (n=798); heavily NaN over 2020-2022 backtest
- ● `credit_spread_change_4w` [TS 4w chan…] — in: credit_spread.oas
    - weekly resample; rolling z per fold.
    - coverage: 2023-06+ only

**market-trend (market-wide)**  (1)
- ● `total_mcap_trend_28d` [TS 28d] — in: crypto_macro.btc_mcap_usd, crypto_macro.btc_dominance_proxy
    - .shift(1) both; rolling z per fold; dominance is within-universe so treat as proxy.
    - coverage: market-wide 2019-06+

**market-trend / stress (market-wide)**  (1)
- ● `total_mcap_drawdown` [TS expandi…] — in: crypto_macro.btc_mcap_usd, crypto_macro.btc_dominance_proxy
    - expanding cummax causal; .shift(1).
    - coverage: market-wide 2019-06+

**mean-reversion regime (market-wide)**  (2)
- ● `autocorr_lag1_market` [TS 20d, la…] — in: ohlcv_spot.close (daily returns, xs-mean)
    - .shift(1); rolling autocorr causal; z per fold.
    - coverage: 18 assets full history
- ○ `variance_ratio_market` [TS 1d vs 1…] — in: ohlcv_spot.close (BTC/market daily returns)
    - .shift(1); rolling var causal.
    - coverage: BTC full history

**microstructure (market-wide)**  (1)
- ● `market_depth_imbalance_mean` [TS ewm5, s…] — in: book_depth.depth_imbalance (all 18)
    - .shift(1); rolling z per fold. NEEDS fs.book_depth accessor.
    - coverage: 18 assets ONLY 2023-06+ (thin 2022-bear); fails regime check standalone

**microstructure / illiquidity (market-wide)**  (1)
- ● `market_spread_stress_mean` [TS ewm3, s…] — in: spread_estimate.cs_spread_bps, spread_estimate.ar_spread_bps
    - .shift(1); rolling z per fold. NEEDS fs.spread_estimate accessor.
    - coverage: 18 assets 2017+ (n=44042)

**order-flow (cross-sectional)**  (2)
- ◑ `cvd_trend_divergence_xs` [XS 7d] — in: order_flow.net_taker_base, order_flow.quote_volume, ohlcv_spot.close
    - .shift(1); cumsum/diff causal; z per fold.
    - coverage: 18 assets 2017-08+ (n=44042); strongest-covered microstructure
- ◑ `taker_flow_capitulation_xs` [XS ewm3, s…] — in: order_flow.taker_buy_ratio
    - .shift(1); EWM then z per fold.
    - coverage: 18 assets 2017+

**order-flow (market-wide)**  (2)
- ● `market_cvd_breadth` [TS 7d] — in: order_flow.net_taker_base (all 18)
    - .shift(1); cumsum/diff causal.
    - coverage: 18 assets 2017+
- ● `taker_buy_ratio_market_mean` [TS ewm3, s…] — in: order_flow.taker_buy_ratio (all 18)
    - .shift(1); rolling z per fold.
    - coverage: 18 assets 2017+

**positioning-crowding (cross-sectional interaction)**  (1)
- ◑ `ls_ratio_divergence_vs_price_xs` [XS 14d] — in: long_short_ratio.ratio, ohlcv_spot.close
    - .shift(1) on both legs; z per fold.
    - coverage: 18 assets 2021-12+

**positioning-crowding (cross-sectional)**  (1)
- ◑ `ls_ratio_crowding_xs` [XS span=252] — in: long_short_ratio.ratio (all 18)
    - ts_standardize internal .shift(1); fit z per fold; log before z.
    - coverage: 18 assets, 17 from 2021-12, BTC 2020-09 (n=36478)

**positioning-crowding (market-wide)**  (1)
- ● `ls_ratio_market_mean_z` [TS span=252] — in: long_short_ratio.ratio (all 18)
    - .shift(1); rolling z per fold.
    - coverage: 18 assets 2020-09/2021-12+

**rotation**  (1)
- ● `eth_btc_relative_strength_63d` [XS 63d] — in: crypto_macro.eth_btc
    - .shift(1); z per fold.
    - coverage: BTC/ETH 2019-06+

**rotation (BTC/ETH + alt-complex)**  (1)
- ◑ `eth_btc_relative_strength_21d` [XS 21d] — in: crypto_macro.eth_btc
    - .shift(1) on ratio (pure 2-asset price ratio, no composition lookahead); z per fold.
    - coverage: BTC/ETH direct, 2019-06+; spillover to ETH-beta alts

**rotation (market-wide)**  (1)
- ● `btc_dominance_momentum_63d` [XS 63d] — in: crypto_macro.btc_dominance_proxy
    - change-not-level; .shift(1); z per fold.
    - coverage: market-wide 2019-06+

**rotation (market-wide, BTC-vs-alt)**  (1)
- ◑ `btc_dominance_momentum_28d` [XS 28d] — in: crypto_macro.btc_dominance_proxy
    - use CHANGE not level (level has within-universe composition lookahead); .shift(1); z per fold.
    - coverage: market-wide 2019-06+ (n=2562), usable ~2021 after warmup

**sentiment (market-wide)**  (4)
- ● `google_trends_btc_change` [TS 4w chan…] — in: google_trends.svi
    - weekly; .shift(1) (SVI published with lag); rolling z per fold.
    - coverage: weekly 2021-06+ (n=263); sparse
- ● `google_trends_level_z` [TS level] — in: google_trends.svi
    - weekly; .shift(1); z per fold.
    - coverage: 2021-06+ sparse
- ● `fear_greed_change_7d` [TS 7d] — in: fear_greed.value
    - .shift(1); rolling z per fold.
    - coverage: 2018-02+ (n=3065)
- ○ `fear_greed_level_raw` [TS level] — in: fear_greed.value
    - .shift(1) for as-of; optional rolling z per fold.
    - coverage: 2018-02+

**stress (market-wide)**  (2)
- ● `aggregate_liq_total_z` [TS 7d] — in: liquidations.liq_total (all 18 aggregated)
    - .shift(1); rolling sum then z per fold.
    - coverage: 2021-09+ (n=34192)
- ◑ `aggregate_liq_long_share` [TS 7d] — in: liquidations.liq_long, liquidations.liq_short
    - .shift(1); rolling sum causal.
    - coverage: 2021-09+

**stress-regime (market-wide)**  (1)
- ● `market_drawdown_state` [TS expandi…] — in: ohlcv_spot.close (BTC or equal-weight index)
    - expanding cummax causal; .shift(1).
    - coverage: 18 assets full history

**trend-regime (market-wide)**  (1)
- ○ `market_trend_strength_adx` [TS 14d] — in: ohlcv_spot.high/low/close (BTC or xs-mean)
    - Wilder ADX causal (EWM); .shift(1).
    - coverage: BTC full history

**vol-regime (BTC/ETH)**  (1)
- ● `dvol_term_change` [TS 14d] — in: dvol.dvol (BTC, ETH)
    - .shift(1); rolling z per fold.
    - coverage: BTC/ETH 2021-03+

**vol-regime (market-wide)**  (5)
- ◑ `vol_of_vol_regime_btc` [TS 21d] — in: realized_vol.rv_5m (BTC), realized_vol.n_bars
    - .shift(1) on rv before vov; rolling std causal; z per fold.
    - coverage: BTC 2017-09+ (rv_5m full 18 but use BTC as market proxy)
- ● `vol_of_vol_xs_mean` [TS 21d] — in: realized_vol.rv_5m (all 18)
    - .shift(1); rolling std; z per fold.
    - coverage: 18 assets 2017+
- ● `market_rv_level_xs_mean` [TS level, …] — in: realized_vol.rv_5m (all 18)
    - .shift(1); z per fold.
    - coverage: 18 assets 2017+
- ● `market_rv_ratio_30_90` [TS 30/90d] — in: realized_vol.rv_5m (all 18)
    - .shift(1); rolling means causal.
    - coverage: 18 assets 2017+
- ○ `market_vol_ratio_30_90` [TS 30/90d] — in: ohlcv_spot.close (BTC/market)
    - .shift(1); rolling std causal.
    - coverage: full history

---

_Legend: ● new-derived · ◑ prior-candidate · ○ existing · TS=time-series(per-asset) · XS=cross-sectional._


## References

- `docs/superpowers/specs/2026-06-26-causal-per-book-ml-design.md` — per-book ML harness (Spec #1).
- `docs/research/2026-06-27-new-data-feature-library.md` — the 16 originally-screened candidates with standalone adversarial verdicts.
- `docs/STRATEGY_STATE.md` — data inventory + deferred re-validation gate.
- Workflow `wf_2cd12efc-a5b` — full per-book catalog+expansion transcripts.

