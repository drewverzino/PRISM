# New-Data Signal / Feature Library — for per-book ML models

**Date:** 2026-06-27 · **Status:** research catalog (inputs to Spec #1 causal per-book ML)

**Source:** adversarial signal-research workflow over the Spec-#2 data (16 candidates, 4 data families, per-candidate skeptic pass). See `docs/STRATEGY_STATE.md` §1 for the data tables.


## How to read this (important)

These were screened as **standalone linear signals**: 2/16 passed, 14 showed weak/no standalone edge or redundancy. **For per-book ML models that verdict is NOT a kill** — a feature with no standalone linear IC can still carry nonlinear / interaction / conditional value. But the standalone verdict *is* information: it tells you which features likely carry marginal signal vs which are likely noise even in combination. **Do not use ML to resurrect noise.** Rules that still bind:

- Causal feature engineering only (`.shift(1)`; fit scalers/encoders **per train fold**, never full-sample).
- The Spec #1 **nested walk-forward OOS** is the measurement instrument and the trust anchor; report per-fold OOS, not in-sample importance. **DSR and PBO are not used.**
- Per-fold feature selection + ablation; validate each feature-set on the walk-forward rather than over-searching.
- Respect coverage masks (below) — do not impute across the BTC/ETH-only or 11/18 gaps blindly.


## Summary

| Feature | Book | Standalone verdict | ML use |
|---|---|---|---|
| `cvd_trend_divergence` | TF | ✗ rejected | Caution — regime/epoch artifact; include only if it survives per-fold importance |
| `vol_of_vol_regime` | TF | ✗ rejected | Usable feature; watch overlap with existing book inputs |
| `stablecoin_supply_liquidity_regime` | TF | ✗ rejected | Caution — regime/epoch artifact; include only if it survives per-fold importance |
| `btc_dominance_momentum` | TF | ✗ rejected | Usable feature; watch overlap with existing book inputs |
| `eth_btc_relative_strength` | TF | ✗ rejected | Usable feature; watch overlap with existing book inputs |
| `taker_flow_capitulation` | CT | ✗ rejected | Usable feature; watch overlap with existing book inputs |
| `illiquidity_premium_xs` | CT | ✗ rejected | Usable feature; watch overlap with existing book inputs |
| `ls_ratio_crowding_zscore` | CT | ✅ survivor (low) | **Priority feature** (standalone survivor, low) |
| `ls_ratio_divergence_vs_price` | CT | ✗ rejected | Usable feature; watch overlap with existing book inputs |
| `long_short_liq_imbalance_ratio` | CT | ✗ rejected | Usable feature; watch overlap with existing book inputs |
| `perp_basis_stress_spread` | CT | ✗ rejected | Usable feature; watch overlap with existing book inputs |
| `xs_mvrv_valuation` | CT | ✗ rejected | Usable feature; watch overlap with existing book inputs |
| `exchange_netflow_accumulation` | CT | ✗ rejected | Caution — regime/epoch artifact; include only if it survives per-fold importance |
| `nvt_activity_divergence` | CT | ✗ rejected | Usable feature; watch overlap with existing book inputs |
| `stablecoin_supply_growth` | CT | ✗ rejected | Caution — regime/epoch artifact; include only if it survives per-fold importance |
| `rv_vrp_5m` | FC | ✅ survivor (medium) | **Priority feature** (standalone survivor, medium) |

## TF book — candidate features


### `cvd_trend_divergence`  — ✗ REJECTED standalone
- **Inputs:** order_flow.net_taker_base (daily CVD increment, base units), order_flow.quote_volume (for USD normalization); ohlcv_spot.close (for the price-trend leg). All 18 assets.
- **Rationale:** Cumulative volume delta (CVD) measures net aggressive taker buying vs selling — the directional footprint of market-order flow. Mechanism: when price makes a new high but cumulative taker flow does NOT confirm (CVD slope flattening/negative), the rally is being absorbed by passive sellers and is prone to fail; when pri
- **Orthogonality:** Overlaps conceptually with TF tsmom_7d/tsmom_21d (both directional) and oi_momentum (positioning). It still adds info because CVD is REALIZED aggressive flow (who actually crossed the spread), orthogonal to (a) price return itself and (b) OI which is net open positioning regardle
- **Coverage:** 18 assets. BTC/ETH from 2017-08, most alts from 2020, ICP from 2021-05. ~2000-3236 daily obs/asset = full backtest window. Near-zero nulls. Strongest-coverage microstructure family.
- **Causal compute:** Per asset: cvd_t = cumsum(net_taker_base) (or USD-normalized: cumsum(net_taker_base * close / quote_volume_scale) to make cross-asset comparable). Compute cvd_slope = cvd.diff(7) and price_slope = log(close).diff(7), each on data through t. Raw signal_t = sign(price_slope_t) * (rank/z of cvd_slope_t aligned to price direction) — i.e. ts_s
- **Standalone redundancy risk:** medium · original priority high
- **Skeptic verdict:** REJECT (downgrade from high to low — not an outright kill; the construction is clean but the edge is non-robust). Tested empirically on real data, all 18 assets, full history from data/prism.db.

WHAT PASSES:
1. FEASIBILITY — passes, and is the strongest-covered microstructure family. order_flow table genuinely exists (src/data/schema.py:282; refined from 5m

### `vol_of_vol_regime`  — ✗ REJECTED standalone
- **Inputs:** realized_vol.rv_5m (annualized 5-minute realized vol, daily). realized_vol.n_bars as a quality gate (drop days with n_bars<200, only 29 such days exist). All 18 assets.
- **Rationale:** Vol-of-vol (the volatility of realized volatility) measures regime instability. Mechanism: trend-following edge is regime-dependent — when vol-of-vol is LOW (stable vol regime), realized trends persist and TF conviction should be amplified; when vol-of-vol is HIGH (vol is itself whipsawing), trends are fragile and TF s
- **Orthogonality:** TF already uses Parkinson vol via vol_dispersion (cross-sectional relative vol level) and Parkinson vol feeds position SIZING. Raw rv_5m LEVEL would heavily overlap Parkinson vol_dispersion (both are vol level) — this is exactly why I reject a raw-RV-level signal. The orthogonal 
- **Coverage:** 18 assets, 2017-09+ (BTC), full backtest window, near-zero nulls (only 29 low-n_bars days out of 43,682). rv_5m BTC range 0.18-2.51, mean 0.674 — full dynamic range. Strong coverage.
- **Causal compute:** Per asset: rv = rv_5m (drop n_bars<200). vov_t = rv.pct_change().rolling(21).std() (vol of the daily vol-change series) OR rv.rolling(21).std()/rv.rolling(21).mean() (coefficient of variation of vol). Standardize: vov_z = ts_standardize(vov_t, span=252). As a TF scaler: scaler = clip(1.0 - coeff*tanh(vov_z), 0.7, 1.0) so high vol-of-vol A
- **Standalone redundancy risk:** high · original priority low
- **Skeptic verdict:** REJECT. Verified against real code (src/signals/books/tf.py, src/data/features.py) and the realized_vol table in data/prism.db.

FEASIBILITY (passes): realized_vol table is real — 18 assets, 43,682 rows, BTC from 2017-09-06, exactly 29 days with n_bars<200 (n_bars range 6–288, mean 287.7). Coverage claims are accurate. Caveat: there is NO FeatureStore.realiz

### `stablecoin_supply_liquidity_regime`  — ✗ REJECTED standalone
- **Inputs:** stablecoin_supply table (columns: date, usdt, usdc, total). Market-wide, single series. 2018-01-01 through 2026-06-26 (n=3099). usdt full, usdc from ~2018.
- **Rationale:** Aggregate stablecoin supply is the crypto-native 'dry powder' / liquidity gauge. Rising total stablecoin supply = capital sitting on the sidelines ready to deploy = fuel for sustained uptrends; contracting supply = capital exiting the ecosystem (redemptions to fiat) = liquidity drain = headwind for trend persistence. T
- **Orthogonality:** Mechanically distinct from every TF feature (price/OI momentum) and from the two existing macro conditioners (copper/gold = global growth; credit_spread = TradFi risk appetite). Stablecoin supply is endogenous crypto liquidity. Risk: stablecoin supply growth is partly demand-driv
- **Coverage:** Market-wide, applies to all 18 assets identically. 2018-2026, which covers the 2022 bear (stablecoin supply contracted ~15% in 2022, a clean OOS stress test) and 2023-2025 recovery. Good regime covera
- **Causal compute:** supply = total (or usdt+usdc). Compute 4-week (28d) and 12-week (84d) log growth: g28 = ln(supply/supply.shift(28)); resample to weekly Friday to match rebalance and the copper_gold/credit_spread pattern (features.py:469). z-score over 104-week window via the existing z_score_normalize(series, window=104) helper (which tanh-squashes to [-
- **Standalone redundancy risk:** medium · original priority medium
- **Skeptic verdict:** REJECT. The signal is clean on plumbing but statistically empty — its apparent edge is an autocorrelation/single-epoch artifact.

GATES THAT PASS (none of these is the reason for rejection):
- REDUNDANCY (gate 1): PASS. Signal-level Pearson |r| vs tsmom_1w=0.11, tsmom_3w=0.21, copper_gold=0.13, credit_spread=-0.05 — all well under the 0.70 orthogonality gate

### `btc_dominance_momentum`  — ✗ REJECTED standalone
- **Inputs:** crypto_macro.btc_dominance_proxy (BTC share of 18-asset universe mcap; 2562 rows, 2019-06-22 to 2026-06-26, no gaps). Market-wide scalar per date.
- **Rationale:** Crypto has a well-known dominance rotation cycle (capital rotates BTC->alts 'alt season' and back). The DIRECTION of dominance momentum informs relative BTC-vs-alt positioning: rising dominance => alts underperform BTC and vice versa. Orthogonal to absolute trend — a market can uptrend while dominance falls (alts leadi
- **Orthogonality:** Versus TF btc_leadlag (BTC 7d return spilled to alts, xs_standardized): related but distinct — btc_leadlag is BTC's ABSOLUTE return; dominance momentum is the RELATIVE mcap-share trend (can rise even with flat BTC return if alts fall harder). Versus TF xsmom_21d (ABLATED, w=0) an
- **Coverage:** Market-wide, all 18 assets. 2019-06-22 to 2026-06-26 (covers 2022 bear). After 252d z-score warmup, usable ~2021 onward (~260 weekly obs).
- **Causal compute:** 1) Load btc_dominance_proxy. 2) Use CHANGE not level (level has within-universe composition lookahead — see notes). dom_mom = dominance.shift(1).pct_change(28) (4-week momentum on lagged series). 3) ts_standardize(dom_mom, span=252) => dom_z. 4) Per-asset: BTC feature = +dom_z; non-BTC feature = -dom_z. 5) xs_standardize the (dates x 18) 
- **Standalone redundancy risk:** medium · original priority medium
- **Skeptic verdict:** REJECT. The signal is computable and NOT redundant — but it has no predictive edge, which is decisive.

WHAT I VERIFIED (against real code + data, not the candidate's claims):
- Data feasibility PASSES: crypto_macro.btc_dominance_proxy has 2562 rows, 2019-06-22 to 2026-06-26, no gaps >1 day, market-wide scalar usable for all 18 assets (src/data/lake/market_e

### `eth_btc_relative_strength`  — ✗ REJECTED standalone
- **Inputs:** crypto_macro.eth_btc (ETH/BTC price ratio; 2562 rows, 2019-06-22 to 2026-06-26, no gaps; current ~0.026). A pure 2-asset price ratio (no universe-composition dependence).
- **Rationale:** ETH/BTC is the most-watched intra-crypto relative-value pair and leads the broader BTC-vs-alt rotation (ETH typically leads the alt complex). Momentum in ETH/BTC has persistence: ETH outperforming BTC tends to drag the alt/DeFi complex up. Relative-strength signal orthogonal to absolute USD trend and distinct from domi
- **Orthogonality:** Versus btc_dominance_momentum (candidate above): correlated but not identical — dominance is BTC vs 18-basket; eth_btc is ETH-specific. If both added they may overlap (pairwise 63d-IC corr; likely keep one). Versus TF btc_leadlag: btc_leadlag uses BTC ABSOLUTE return; eth_btc is 
- **Coverage:** Directly BTC and ETH; spillover variant for ETH-beta alts (LINK, UNI, AAVE in universe). 2019-06-22 to 2026-06-26; usable ~2021 onward after warmup (~260 weekly obs).
- **Causal compute:** 1) Load eth_btc. 2) ethbtc_mom = log(eth_btc.shift(1) / eth_btc.shift(1+21)) (21d log-momentum on lagged ratio). 3) ts_standardize(ethbtc_mom, span=252) => rs_z. 4) ETH feature = +rs_z; BTC feature = -rs_z (zero-sum ETH-vs-BTC tilt); optional alt-complex feature = +rs_z for {LINK,UNI,AAVE} only (0 elsewhere). 5) xs_standardize the panel. 
- **Standalone redundancy risk:** medium · original priority medium
- **Skeptic verdict:** REJECT. The candidate is honest about its data and lookahead, and those parts check out — but it fails on predictive edge at the horizon the TF book actually trades.

DATA/FEASIBILITY (PASS): crypto_macro.eth_btc exists in data/prism.db: 2562 rows, 2019-06-22 to 2026-06-26, zero NULLs, current ~0.0263. Coverage claim is accurate.

LOOKAHEAD (CLEAN — the one 

## CT book — candidate features


### `taker_flow_capitulation`  — ✗ REJECTED standalone
- **Inputs:** order_flow.taker_buy_ratio (sum taker_buy_base / volume, 0..1; daily aggressor balance). All 18 assets. Optionally gate with funding_rate.rate (already in FeatureStore) to require crowded-long context.
- **Rationale:** taker_buy_ratio is the fraction of daily volume executed by aggressive buyers. Extreme LOW values (heavy aggressive selling) mark seller exhaustion / capitulation flushes; extreme HIGH values mark euphoric chasing. Mechanism: contrarian mean-reversion after one-sided aggressive flow extremes, where the marginal aggress
- **Orthogonality:** Closest existing signal is CT liquidation_cascade (liq_long - liq_short, forced-selling exhaustion). Distinct mechanism: liquidations capture only LEVERAGED forced selling; taker_buy_ratio captures ALL aggressive flow including spot capitulation by unleveraged holders. Also order
- **Coverage:** 18 assets, 2017-08+ (BTC/ETH), 2020+ (most alts). Full backtest window. taker_buy_ratio BTC range 0.17-0.81, mean 0.495 — well-behaved bounded signal, near-zero nulls.
- **Causal compute:** Per asset: tbr = taker_buy_ratio. Center: tbr_dev = tbr - 0.5. Smooth: tbr_3d = tbr_dev.ewm(span=3).mean() to reduce single-day noise. Contrarian sign: raw = -ts_standardize(tbr_3d, span=252) so extreme aggressive SELLING (tbr<<0.5) -> positive (contrarian long) and extreme aggressive BUYING -> negative. Optional transition gate (mirror C
- **Standalone redundancy risk:** medium · original priority high
- **Skeptic verdict:** REJECT — but for a different reason than the candidate's authors flagged. Redundancy and feasibility both PASS; the kill is lack of edge with an inverted sign.

WHAT I VERIFIED (read src/signals/books/ct.py, tf.py, fc.py, src/data/features.py, src/signals/signal_processing.py, autoresearch/evaluate.py, and queried data/prism.db directly):

1) FEASIBILITY — P

### `illiquidity_premium_xs`  — ✗ REJECTED standalone
- **Inputs:** spread_estimate.cs_spread_bps (Corwin-Schultz 2012) and spread_estimate.ar_spread_bps (Abdi-Ranaldo 2017) — daily effective spread estimates in bps. All 18 assets. Cross-sectional panel signal.
- **Rationale:** Effective bid-ask spread is a direct illiquidity proxy. Amihud-style illiquidity premium: less-liquid assets earn higher expected returns as compensation for liquidity risk, and spread SPIKES mark stress/dislocation that mean-reverts. Mechanism for crypto: when an asset's spread widens sharply relative to its own histo
- **Orthogonality:** No existing book uses spread at all (confirmed: spread_estimate not consumed by costs.py or any feature). Potential overlap with CT contrarian-long cluster (mvrv, funding_extreme, liquidation_cascade) because spread spikes co-occur with crashes — but spread is a microstructure/li
- **Coverage:** 18 assets, 2017-08+, near-zero nulls, full backtest window. cs_spread averages BTC~6bps, alts~10-11bps (correct liquidity ordering verified). Strong coverage.
- **Causal compute:** spread_t = 0.5*(cs_spread_bps + ar_spread_bps) per asset (both bounded, positive). Two complementary components: (1) own-history spike: spike_z = ts_standardize(spread_t.ewm(span=3).mean(), span=252); (2) cross-sectional illiquidity rank: xs_il = xs_standardize(spread panel) for the Amihud premium. Contrarian-long on dislocation: raw = +t
- **Standalone redundancy risk:** medium · original priority medium
- **Skeptic verdict:** REJECT — fails the candidate's own stated kill-switch (IC sign instability across regimes), not redundancy.

What I verified against real code/data (all claims empirically tested, not assumed):

1. REDUNDANCY (PASSES the gate — NOT the reason to reject): Built the candidate exactly as specified [spread_t=0.5*(cs+ar); spike_z=ts_standardize(ewm(span=3), span=

### `ls_ratio_crowding_zscore`  — ✅ SURVIVOR (priority low)
- **Inputs:** long_short_ratio.ratio (fs.long_short_ratio(sym)); ohlcv_spot.close for the directional gate (fs.close)
- **Rationale:** Gate.io's long/short ACCOUNT ratio is a positioning-of-the-crowd gauge distinct from price, funding, and forced-liquidation flow. Retail account crowding (ratio >> its own history) marks one-sided books that are vulnerable to a squeeze in the opposite direction; extreme crowded-long precedes mean-reversion down, extrem
- **Orthogonality:** CT already has funding_extreme and funding_divergence (price-of-leverage) and liquidation_cascade (realized forced flow). LSR is the EX-ANTE positioning *state* (who is positioned how, before any liquidation fires), whereas funding is the carry/price and liquidations are the ex-p
- **Coverage:** All 18 universe assets. 17 of 18 start 2021-12-01; BTC 2020-09-01; INJ 2022-08-17; ICP 2021-12-23. All current to 2026-06-26. ~1650 daily obs (~230 weekly) for most assets -- adequate but the IS windo
- **Causal compute:** raw_t = fs.long_short_ratio(sym). z = -ts_standardize(log(raw)) using existing ts_standardize (span=252, which internally .shift(1)s history -> causal). Negation makes crowded-long (high ratio) -> negative (short) contrarian signal and crowded-short -> positive (long). Optional transition gate mirroring CT funding_extreme: gate = (z * (z 
- **Standalone redundancy risk:** medium · original priority high
- **Skeptic verdict:** KEEP for evaluation but DOWNGRADE from high to low priority. Verified against real code/data.

REDUNDANCY (passes gate): I built the candidate signal (z = -ts_standardize(log(LSR)), span=252) and the live CT funding signals from src/signals/books/ct.py and measured actual correlations. Pooled corr(LSR_z, funding_extreme)=+0.17; corr(LSR_z, funding_divergence

### `ls_ratio_divergence_vs_price`  — ✗ REJECTED standalone
- **Inputs:** long_short_ratio.ratio (fs.long_short_ratio); ohlcv_spot.close 7-14d return (fs.log_returns)
- **Rationale:** Divergence between crowd positioning and price action is a stronger exhaustion signal than either alone. Price rising while the account L/S ratio is FALLING (crowd de-risking into strength) = weak hands selling the rally = bearish-to-neutral; price falling while L/S ratio is RISING (crowd buying the dip / adding longs 
- **Orthogonality:** Distinct from candidate #1 (a pure positioning level) because this is a price-positioning INTERACTION (sign of 14d price return * change in L/S ratio). Distinct from TF momentum because it deliberately fires on price/positioning DISAGREEMENT not agreement. Distinct from CT liquid
- **Coverage:** Same as #1: all 18 assets, 17 from 2021-12-01 (BTC 2020-09, INJ 2022-08, ICP 2021-12-23), current to 2026-06-26. Interaction term inherits the shorter of the two histories (still ~1650 daily obs).
- **Causal compute:** lsr = fs.long_short_ratio(sym); d_lsr = lsr.pct_change(14) (14d change in positioning). px_ret = fs.log_returns(sym, horizon=14). divergence_raw = -sign(px_ret) * ts_standardize(d_lsr): when price up and positioning up together -> consensus -> dampened; when price up but positioning down (or price down but positioning up) -> divergence ->
- **Standalone redundancy risk:** medium · original priority medium
- **Skeptic verdict:** REJECT — no predictive edge. The candidate is clean on the two axes it was most at risk on, but fails the prerequisite test: it doesn't predict.

FEASIBILITY (PASS): Coverage claim verified. long_short_ratio has all 18 universe assets (17 from 2021-12-01, BTC 2020-09-01, ICP 2021-12-23, INJ 2022-08-17), ~1650 daily obs, sourced gate/binance_global, ratio val

### `long_short_liq_imbalance_ratio`  — ✗ REJECTED standalone
- **Inputs:** liquidations.liq_long, liquidations.liq_short (fs.liquidations(sym) -- BOTH columns verified populated, not just liq_total)
- **Rationale:** CT's existing liquidation_cascade uses the NET dollar difference (liq_long - liq_short) summed over 7d. A complementary, scale-free view is the IMBALANCE RATIO: liq_long / (liq_long + liq_short). When ~all liquidations are longs (ratio -> 1) the market is flushing leveraged longs = downside capitulation = contrarian lo
- **Orthogonality:** Same raw table as liquidation_cascade but a fundamentally different functional form: net-dollars (size-dominated, BTC-dominated) vs imbalance-fraction (asymmetry, scale-free). On a day with $100M long and $90M short liqs, net is small (+$10M) but in a day with $5M long and $0.1M 
- **Coverage:** All 18 assets but SHORTER history: liquidations start mostly 2022-04 to 2022-05 (BTC 2022-05-18), ICP earliest (2021-09-24), INJ 2022-08-17; current to 2026-06-27. ~1500 daily obs (~210 weekly). This 
- **Causal compute:** liq = fs.liquidations(sym). long7 = liq['liq_long'].rolling(7, min_periods=3).sum(); short7 = liq['liq_short'].rolling(7, min_periods=3).sum(). imbalance = long7 / (long7 + short7 + 1e-8) in [0,1]. signal_raw = (imbalance - 0.5) * 2  (-1=all-short-liqs=squeeze, +1=all-long-liqs=capitulation -> contrarian long). z = ts_standardize(signal_r
- **Standalone redundancy risk:** high · original priority medium
- **Skeptic verdict:** REJECT. The candidate fails the project's orthogonality gate and adds no incremental edge — both confirmed empirically on current data (data/prism.db), not by argument.

FEASIBILITY (passes): Verified fs.liquidations(sym) returns liq_long/liq_short/liq_total (features.py:248-261) and BOTH columns are genuinely populated — ~1500 daily obs per asset, near-full

### `perp_basis_stress_spread`  — ✗ REJECTED standalone
- **Inputs:** perp_basis.basis (= (perp_close - spot_close)/spot_close). NOTE: no FeatureStore accessor exists yet -- would require adding fs.perp_basis(sym), data-layer only today.
- **Rationale:** Perp-spot basis is the instantaneous lean of leveraged perp traders vs spot, separate from the funding rate (funding is the periodic settlement that pulls basis back; basis is the live dislocation between settlements). A sharply NEGATIVE perp basis (perp trading below spot) signals aggressive perp selling / forced de-l
- **Orthogonality:** Mechanically related to funding (FC and CT funding features) -- this is the BIGGEST redundancy risk in the whole list and the reason it is low priority. The differentiator is timescale and tail behavior: existing funding features are 14d-AVERAGED and span=504-standardized (slow),
- **Coverage:** All 18 universe assets, deep history 2020+ (BTC/ETH/BCH/LTC from 2020-01; SOL/AVAX/etc 2020-09). BUT ends 2026-05-31 -- ~4 weeks staler than funding (2026-06-12) and LSR/OI/liq (2026-06-26/27). Magnit
- **Causal compute:** Add fs.perp_basis(sym) accessor (query perp_basis table, column 'basis'). basis = fs.perp_basis(sym). short-window stress z: z = ts_standardize(basis) (span=252) for the slow version, OR for the acute version z_fast = (basis - basis.rolling(63, min_periods=21).mean().shift(1)) / basis.rolling(63, min_periods=21).std().shift(1).clip(lower=
- **Standalone redundancy risk:** high · original priority low
- **Skeptic verdict:** REJECT. I verified data coverage in prism.db (perp_basis: all 18 universe assets, history from 2020-01, ends 2026-05-31 — ~12 days staler than funding's 2026-06-12, not the "~4 weeks" claimed; staleness is minor) and read src/signals/books/ct.py + src/data/features.py.

FEASIBILITY: Fine. No fs.perp_basis() accessor exists (data-layer only today); would need

### `xs_mvrv_valuation`  — ✗ REJECTED standalone
- **Inputs:** mvrv table (columns: symbol, date, mvrv). 11 usable universe symbols with current data: BTC, ETH, ADA, AAVE, BCH, DOGE, ICP, LINK, LTC, UNI, XRP. SOL/AVAX/NEAR/RUNE/FIL/INJ have no MVRV (NaN). DOT frozen 2022-06.
- **Rationale:** Cross-sectional on-chain valuation. MVRV (market-cap / realized-cap) is a normalized cost-basis ratio: low MVRV = the average holder is near/under water = capitulation/undervaluation = contrarian-long; high MVRV = unrealized profit overhang = distribution risk. The book ALREADY believes this mechanism — it just applies
- **Orthogonality:** Existing overlap candidate is CT mvrv_zscore (ct.py:177-210), but that is (a) BTC/ETH-only and (b) a TS percentile-rank z-score gated on direction-change — a time-series construct. This is xs_standardize across assets — a fundamentally different axis (relative not absolute). It a
- **Coverage:** 11 assets cross-section with current data; full daily history (BTC 2010-07, ETH 2015-08, most alts 2017-2021 start). At each date the XS rank uses only the assets with valid MVRV that day — so the eff
- **Causal compute:** For each symbol s: mvrv_s = fs raw mvrv (already ffill(limit=5) in FeatureStore to bridge on-chain reporting lag). Build wide panel P[date, s]. Compute per-asset 252d rolling percentile rank pr_s = mvrv_s.rolling(252,min_periods=84).rank(pct=True) — this is causal (uses only past+current, and current MVRV is known at decision time given o
- **Standalone redundancy risk:** medium · original priority high
- **Skeptic verdict:** REJECT. Verified against real data (data/prism.db mvrv + ohlcv_spot, src/signals/books/ct.py:177-210, src/signals/books/tf.py:122, src/data/features.py:275-290).

FEASIBILITY (passes): The coverage claim is accurate. MVRV exists for 11 universe symbols with current daily data (BTC, ETH, ADA, AAVE, BCH, DOGE, ICP, LINK, LTC, UNI, XRP), fresh through 2026-06-2

### `exchange_netflow_accumulation`  — ✗ REJECTED standalone
- **Inputs:** exchange_flow table (columns: symbol, date, flow_in_usd, flow_out_usd). BTC and ETH ONLY. Full daily history (BTC 2011-04, ETH 2015-08) through 2026-06-26.
- **Rationale:** Net exchange flow is a direct supply/demand microstructure signal with no analog in any current book. Coins moving OFF exchanges (flow_out > flow_in => negative netflow) = holders self-custodying = reduced sell-side liquidity = accumulation = bullish/contrarian-long pressure. Coins moving ONTO exchanges (positive netfl
- **Orthogonality:** No existing feature touches exchange flow. Closest conceptual neighbor is CT liquidation_cascade (forced-selling exhaustion) and FC/CT funding signals (positioning), but netflow is spot-token movement, not derivatives. Expected low correlation. Must verify |IC r|<0.70 against CT 
- **Coverage:** BTC + ETH only. This is a hard data limit — exchange_flow is free for BTC/ETH from CoinMetrics community only. It will score NaN for all 16 other assets (handled by weighted_composite NaN-renormalizat
- **Causal compute:** netflow_usd_s = flow_in_usd - flow_out_usd (positive=net deposit=bearish). Smooth: nf_7d = netflow_usd.rolling(7,min_periods=4).sum() to remove single-day noise. Scale-normalize by activity to make it stationary across BTC's multi-year growth: divide by a trailing 90d mean of gross flow (flow_in+flow_out).rolling(90).mean() => nf_ratio in
- **Standalone redundancy risk:** low · original priority high
- **Skeptic verdict:** REJECT as a priority candidate (acceptable only as weight-0.0 inactive infrastructure). The proposal's three explicit claims all hold up under verification — but the alpha is a pre-2020 regime artifact that decays to noise in the backtest period, which is disqualifying.

FEASIBILITY — PASS. The exchange_flow table is real (src/data/schema.py:266; columns sym

### `nvt_activity_divergence`  — ✗ REJECTED standalone
- **Inputs:** addr_active table (columns: symbol, date, active_addresses) + ohlcv_spot (close as a market-cap proxy via price; true mcap needs supply, so use price-based NVT-proxy). 11 usable universe symbols (BTC, ETH, ADA, AAVE, BCH, DOGE, ICP, LINK, LTC, UNI, XRP); DOT frozen; SOL/AVAX/NEAR/RUNE/FIL/INJ absent
- **Rationale:** NVT-style network-value-to-activity divergence. The idea (Woo/Kalichkin NVT): when price runs far ahead of underlying network usage (active addresses stagnant while price climbs) the move is speculative and prone to reversal (contrarian-short); when price is depressed relative to sustained/rising on-chain activity, it 
- **Orthogonality:** Distinct mechanism (usage growth) from MVRV (cost-basis valuation), funding (positioning), and price momentum. The divergence construction (price-mom minus activity-mom) is specifically designed to be orthogonal to raw tsmom by SUBTRACTING the price-momentum component. Risk: acti
- **Coverage:** 11 assets, but addr_active for alts is genuinely noisy (LINK ~7k active addrs/day, ADA ~18k vs BTC ~634k — small-count Poisson noise on alts). Realistically reliable only for BTC, ETH, and the higher-
- **Causal compute:** For each s: act = active_addresses (FeatureStore would ffill(limit=5) for reporting lag). act_mom = ln(act.rolling(7).mean() / act.rolling(7).mean().shift(28)) (28d activity growth, 7d-smoothed to kill weekday spam noise). price_mom = fs.log_returns(s, 28). divergence = ts_standardize(price_mom) - ts_standardize(act_mom). Contrarian-short
- **Standalone redundancy risk:** high · original priority low
- **Skeptic verdict:** REJECT. Empirically tested the proposed construction (-ts_std(ts_std(price_mom_28d) - ts_std(act_mom_28d))) on real addr_active + ohlcv data for BTC/ETH/LINK/UNI.

(1) ORTHOGONALITY — FAIL (the proposal's own self-flagged danger). Spearman corr(signal, tsmom_21d) = -0.44 (BTC), -0.52 (ETH), -0.45 (LINK), -0.54 (UNI); corr(signal, tsmom_7d) ~ -0.31 to -0.34. 

### `stablecoin_supply_growth`  — ✗ REJECTED standalone
- **Inputs:** stablecoin_supply.total (and usdt, usdc; 3099 rows, 2018-01-01 to 2026-06-26; usdc NULL only 2018-01..2018-08). Market-wide scalar.
- **Rationale:** Aggregate stablecoin supply is the market's 'dry powder' — USDT/USDC staged to buy. Rapid MINTING (supply growth) historically precedes inflows/rallies (new fiat entering); net REDEMPTION precedes risk-off. A flow/liquidity signal with no price or funding component — structurally orthogonal to every existing momentum, 
- **Orthogonality:** No existing feature uses supply/flow data. Closest neighbors: CT fear_greed (ABLATED, w=0) and CT recession_momentum (macro risk) — sentiment/macro, not on-chain liquidity flow, so low overlap expected. Still run 63d-IC corr vs recession_momentum and dvol_fear; reject if |r|>0.70
- **Coverage:** Market-wide, all 18 assets. 2018-01 to 2026-06; total has no gaps; usdc gap is pre-2019 only. After growth-rate + z-score warmup, usable ~2020 onward (covers 2022 bear + 2023-2025 recovery; ~300+ week
- **Causal compute:** 1) Load total (~2.6e11 USD scale). 2) supply_growth = log(total.shift(1) / total.shift(1+28)) (4-week log growth on lagged series; supply is reported with a lag, shift(1) conservative). 3) ts_standardize(supply_growth, span=252) => liq_z. 4) Broadcast liq_z to all 18 assets (same value per date), reindex per symbol. 5) Positive growth => 
- **Standalone redundancy risk:** low · original priority high
- **Skeptic verdict:** REJECT. The three named checks actually pass, but the signal fails on predictive content and direction consistency — which is what matters.

WHAT PASSES:
- REDUNDANCY (pass): Verified no book reads supply/stablecoin/flow data. grep across src/signals/books/{tf,ct,fc}.py + features.py returns nothing for supply/stablecoin/flow; even the existing exchange_flow

## FC book — candidate features


### `rv_vrp_5m`  — ✅ SURVIVOR (priority medium)
- **Inputs:** dvol.dvol (BTC, ETH; annualized vol points e.g. 45.5 = 45.5%) and realized_vol.rv_5m (BTC, ETH; decimal annualized e.g. 0.48 = 48%) plus realized_vol.n_bars as a quality filter. Both keyed (symbol, date).
- **Rationale:** Variance risk premium = implied vol minus realized vol. When IV >> RV, option sellers are paid a premium and the vol-selling/carry environment is supported; persistent VRP is a documented cross-asset carry signal (Bollerslev-Tauchen-Zhou; Bakshi-Kapadia). FC ALREADY has a 'vrp' feature but it uses DVOL minus PARKINSON 
- **Orthogonality:** Overlaps directly with FC's existing 'vrp' (DVOL - Parkinson) by construction — that is the point; it is a measurement UPGRADE of the SAME signal, so it must NOT be added alongside the old vrp (would fail |r|>0.70 against it). Test as a REPLACEMENT, not an addition. Versus CT's d
- **Coverage:** BTC and ETH only (DVOL is BTC/ETH-only: 1922 rows each, 2021-03-24+). realized_vol has all 18 assets 2017+ but VRP needs DVOL, so candidate is BTC/ETH-only. Usable 2021-03-24 to present (~5y, ~260 wee
- **Causal compute:** 1) Load dvol[sym] (pct) and realized_vol[sym].rv_5m (decimal) for sym in {BTC,ETH}. 2) rv_pct = rv_5m*100. 3) Mask days with n_bars<250 to NaN. 4) Realized variance over day t is only fully observed at end of day t, so lag it: vrp_raw = dvol.shift(1) - rv_pct.shift(1) (conservative; both inputs lagged to the prior close). 5) Optionally fr
- **Standalone redundancy risk:** high · original priority high
- **Skeptic verdict:** KEEP as a REPLACE-and-compare-IC experiment (not an addition), downgraded high->medium. I read fc.py, ct.py, features.py, signal_processing.py, schema.py and queried the live prism.db, then empirically replicated both VRP variants.

REDUNDANCY (the decisive axis): The candidate is honest that it overlaps the existing FC 'vrp' (DVOL-Parkinson30) by constructi

## Coverage masks (per-book feature availability)

- **Full 18 assets, 2017-2020+:** order_flow (CVD/taker), spread_estimate, realized_vol, funding, OI, long_short_ratio.
- **2023-06+ only:** book_depth (thin 2022-bear coverage → fails regime check as a standalone; treat as exploratory ML feature only).
- **BTC/ETH only:** exchange_flow, dvol (→ VRP). On-chain MVRV/active-addresses **11/18** (no SOL/AVAX/NEAR/RUNE/FIL/INJ; DOT frozen 2022-06).
- **Market-wide (broadcast to all assets):** stablecoin_supply, crypto_macro (dominance/ETH-BTC), macro tables.
- **perp_basis** ends 2026-05 (perp-1d monthly lag).


## Priority for the ML build

1. **`rv_vrp_5m`** (FC) — *replace* the existing Parkinson-based VRP with the 5m-RV version and compare per-fold IC (decorrelates to ~0.47 standardized; real measurement upgrade). BTC/ETH only.
2. **`ls_ratio_crowding_zscore`** (CT) — positioning-crowding feature, orthogonal to funding (corr +0.17), all 18 assets; low-priority but clean.
3. The 14 rejected remain in the **candidate pool** as ML features, but enter only through causal per-fold selection + ablation — most are expected to be dropped. `exchange_netflow` and `book_depth` features carry explicit artifact/coverage warnings.


## References

- `docs/superpowers/specs/2026-06-26-causal-per-book-ml-design.md` — the ML harness (Spec #1).
- `docs/STRATEGY_STATE.md` — data inventory + the deferred re-validation gate.
- Workflow run `wf_041a6faa-aef` — full per-candidate research + skeptic transcripts.

