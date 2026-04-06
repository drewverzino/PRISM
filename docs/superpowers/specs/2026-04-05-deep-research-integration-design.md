# Deep Research Integration Design

**Date:** 2026-04-05
**Updated:** 2026-04-06 (Wave 1 post-mortem)
**Source documents:**
- "Novel Feature Families for the PRISM Crypto Long-Short Strategy" (Document 1)
- "PRISM Systematic Crypto Long-Short Strategy: Deep Research Assessment and Critical Recalibrations" (Document 2)

**Approach:** Staged Eval (Approach C) — 3 waves with go/no-go gates
**Constraint:** Free-data-only signals first
**Parameter budget:** Soft cap 20 (from 13 current → 19 projected)
**Integration pattern:** ~~Embed new signals in existing 4-book architecture~~

## Wave 1 Post-Mortem (2026-04-06)

**Result: ALL signal book integrations reverted. Every metric degraded.**

Embedding macro signals as book COMPONENTS (replacing weight from proven signals)
was the wrong integration pattern. Copper/gold at 8% of TFL displaced TSMOM weight
(35%→31%), and credit at 10% of TFS displaced gated core output. Both signals have
lower IC than the components they replaced, causing net dilution.

Additional findings:
- Regime blending beta=0.3 caused PBO 0.250→0.500 (smoothed CSCV splits)
- Same macro signal in both TFL+TFS created cross-book common factor → PBO failure
- Adaptive CUSUM k=2.5 too restrictive → Sharpe 1.25→0.73
- CTL/CTS credit scaler (1.2×) was neutral — no help, no harm

**Correct integration pattern for future waves:** Use macro signals as SCALERS
(like autocorrelation or vol-dispersion scaling) that amplify existing proven signals
rather than replacing them. Test via autoresearch diagnostic loop with IC validation
BEFORE embedding in books.

**Infrastructure retained:** Fetchers, FeatureStore methods, schema tables, absorption
ratio module, adaptive CUSUM function — all available for autoresearch experimentation.

**Pipeline state unchanged:** Sharpe 1.25, CAGR 23.3%, MaxDD -15.6%, PBO 0.250, params 13.

---

## What's Already Incorporated from the Research

Document 2 recalibrations (~80% done, commit `fc4bf4c`):
- Tiered per-asset costs (BTC 5bps, ETH 8bps, SOL 12bps, AVAX/LINK 15bps)
- Funding carry on short perp leg
- Convex drawdown scaling (DDmax=-35%, exponent=1.5, floor=10%)
- CPCV embargo increased to 2 weeks
- Stationary bootstrap CI (10K reps, 6-week blocks)
- Perps expansion to SOL/LINK (pre-existing)
- Signal-agreement modulation (pre-existing session 5)

**Remaining Doc 2 items (included in Wave 1):**
- Adaptive CUSUM threshold (§8.2)
- Probability-weighted regime blending (§3.2)

Document 1 novel signals: 0% implemented. 15 proposed; 8 use free data.

---

## Wave 1: Macro + Portfolio Signals + Doc 2 Remnants

### 1A. Copper/Gold Ratio Signal

**Rationale:** Most orthogonal macro signal in the entire set. Captures global growth
expectations vs. safe-haven demand through a completely independent information channel.
3-6 month documented lead from copper/gold reversals to BTC trend changes (Chen, Stanford,
*Journal of Alternative Investments*). Expected correlation: ~0 with TSMOM, MVRV, funding.

**Data source:** yfinance `HG=F` (copper futures), `GC=F` (gold futures). Free. Already
available via yfinance infrastructure.

**Construction:**
```python
copper = yf.download('HG=F')['Close']
gold = yf.download('GC=F')['Close']
ratio = (copper / gold).resample('W-FRI').last()
ratio_mom = ratio.pct_change(12)   # 12-week momentum (matches 3-6mo lead)
ratio_z = z_score_normalize(ratio_mom, window=104)  # 2-year baseline
signal = ratio_z.shift(1)          # Avoid lookahead
```

**FeatureStore method:** `copper_gold_ratio() -> pd.Series` (weekly, Friday-sampled).

**Fetcher changes:** Add `HG=F` and `GC=F` to yfinance fetcher. New table `commodity_prices`
in schema (or reuse existing yfinance OHLCV with extended symbol map).

**Book mapping:**
- `ratio_z > 0.75` → TFL (risk-on tailwind). Integration: new TFL component TFL-6 at ~8%
  weight, existing weights rescaled proportionally.
- `ratio_z < -0.75` → TFS. Integration: new TFS component TFS-5 at ~8% weight, applied
  to all short-eligible assets. Does NOT enter TFS multi-confirm gate (continuous signal,
  not binary). Instead, acts as additive component after gate passes.
- Cross-sectional modifier: falling ratio → overweight BTC vs alts (store-of-value narrative).

**Parameters:** +1 (12-week momentum horizon, literature-fixed).

**Orthogonality gate:** Expected |r| < 0.10 with all existing signals. Reject if > 0.70.

---

### 1B. Credit Spreads (HY OAS)

**Rationale:** Most stable negative correlation with BTC of all bond indicators (Binance
Research, 2025). Lee (2026, *European Financial Management*) studied the state-dependent
relationship explicitly. Bitcoin bottoms historically form 3-6 months after credit spreads
begin widening. Doc 1: "the single best signal during stress regimes."

**Data source:** FRED API series `BAMLH0A0HYM2` (ICE BofA US HY OAS). Daily, free. Already
have FRED fetcher infrastructure (`src/data/fetchers/fred.py`).

**Construction:**
```python
hy_oas = fred.get_series('BAMLH0A0HYM2')
hy_weekly = hy_oas.resample('W-FRI').last()
hy_percentile = hy_weekly.rolling(520).rank(pct=True)   # 10-year percentile
hy_change_z = z_score_normalize(hy_weekly.diff(4), window=104)  # 4-week change z
signal_credit = -0.5 * hy_percentile - 0.5 * hy_change_z  # Inverted: tight = bull
```

**FeatureStore method:** `credit_spread() -> pd.Series` (weekly, Friday-sampled).

**Fetcher changes:** Add `BAMLH0A0HYM2` to FRED fetcher. New table `credit_spread` in
schema, or extend existing `tips_10y` / `recession_prob` pattern.

**Book mapping:**
- `signal > 1.0` → TFL component (tight credit = strong risk appetite)
- `signal < -1.0` → TFS component (wide credit = risk deterioration)
- **Stress regime amplifier:** When credit spread widening confirms VIX stress, amplify
  CTL/CTS signals. This is a SCALER on CTL/CTS, not a new component in those books.
- Cross-sectional: deteriorating credit → underweight high-beta alts, overweight BTC.

**Integration:**
- TFL: new component TFL-7 at ~7% weight.
- TFS: new component TFS-6 at ~7% weight. Same as copper/gold — additive after gate.
- CTL/CTS: scaler (not component). When `signal < -1.5`, scale CTL by 1.2× and CTS by
  1.2× (stress confirmation increases contrarian conviction).

**Parameters:** +1 (0.5/0.5 percentile-vs-change blend, literature-derived).

**Orthogonality:** Expected |r| < 0.15 with TSMOM, |r| < 0.10 with MVRV. HIGH orthogonality
confirmed by Doc 1.

---

### 1C. Absorption Ratio (Correlation Regime Indicator)

**Rationale:** First eigenvalue / total eigenvalue sum measures systemic risk concentration
(Kritzman et al., 2011). James (2022, *Physica D*) found fewer non-random eigenvalues in
crypto → regime shifts more detectable. Doc 1 explicitly states: "This is not a directional
signal — it is a position-sizing modifier."

**Data source:** Computed from OHLCV price returns. Zero cost, zero API calls.

**Construction:**
```python
def absorption_ratio(returns_df, window=30, long_window=90):
    """Rolling absorption ratio from 5x5 correlation matrix."""
    results = []
    for i in range(window, len(returns_df)):
        C = returns_df.iloc[i-window:i].corr().values
        eigenvalues = np.linalg.eigvalsh(C)
        ar = eigenvalues[-1] / eigenvalues.sum()  # lambda_1 / sum(lambda)
        results.append(ar)
    ar_series = pd.Series(results, index=returns_df.index[window:])
    return z_score_normalize(ar_series, long_window)
```

**Integration point:** Portfolio-level scaler in `src/portfolio/constructor.py`.
- `ar_z > 1.5` → scale ALL position sizes by 0.3× (extreme correlation = systemic risk)
- `ar_z < -0.5` → scale by 1.3× (differentiated market = more independent signals)
- Secondary: when `ar_z > 1.0`, favor time-series signals over cross-sectional signals
  (XS signals lose power when everything is correlated).

**Parameters:** +0 (30d/90d windows from Kritzman; thresholds from first principles).

**Placement:** New module `src/portfolio/absorption.py` (single responsibility — keeps
constructor.py focused on sizing). Called from constructor during portfolio construction,
AFTER signal combination, BEFORE granularity filter.

---

### 1D. Adaptive CUSUM Threshold

**Rationale:** Doc 2 §8.2. Harvey, Leybourne & Sollis (2023, *Journal of Financial
Econometrics*) showed standard CUSUM false positive rates exceeded 0.33 when vol shifted.
Fixed 5% threshold fires at ~2σ in low-vol but <1σ in high-vol regimes (too frequent).

**Current implementation:** `src/portfolio/cusum.py`, `symmetric_cusum_filter()` with
`threshold=0.05`.

**Modification:**
```python
def adaptive_cusum_filter(returns, k=2.5, ewm_span=63):
    """CUSUM with volatility-adaptive threshold."""
    sigma_ewm = returns.ewm(span=ewm_span).std()
    t_events = []
    s_pos = 0.0
    s_neg = 0.0
    for t, r in returns.items():
        if np.isnan(r):
            continue
        thresh = k * sigma_ewm.get(t, 0.05)
        if np.isnan(thresh) or thresh <= 0:
            thresh = 0.05  # Fallback during burn-in
        s_pos = max(0.0, s_pos + r)
        s_neg = min(0.0, s_neg + r)
        if s_pos > thresh:
            s_pos = 0.0
            t_events.append(t)
        elif s_neg < -thresh:
            s_neg = 0.0
            t_events.append(t)
    return pd.Index(t_events)
```

**Expected behavior:**
- k=2.5, σ_daily≈2.5% (current BTC) → threshold≈6.25%
- Crypto winter (σ_daily≈1.5%) → threshold≈3.75%
- Target: 2-4 CUSUM events per month for BTC

**Parameters:** +1 (k=2.5, derived from Harvey et al.'s kernel-based approach).

**Migration:** Replace `symmetric_cusum_filter` calls in `cli.py` pipeline with
`adaptive_cusum_filter`. Keep old function for backward compatibility / A-B testing.

---

### 1E. Probability-Weighted Regime Blending

**Rationale:** Doc 2 §3.2. Nystrup et al. (2016): "gradually adjusting the weight as a
linear function of the forecasted probability delivers similar OOS performance compared
to switching allocations between 100% and 0%." Agakishiev et al. (2025, *Digital Finance*)
confirmed regime probabilities as continuous inputs outperform hard-classified labels.

**Current implementation:** `src/regime/blender.py` blends HMM posteriors with rule-based
when they AGREE (alpha=0.5). Falls back to hard rule-based one-hot when they DISAGREE
(lines 107-109).

**Modification:** When HMM and rule-based disagree, instead of pure rule-based fallback,
use a confidence-discounted blend:

```python
# In RegimeBlender.blend(), replace the disagree branch:
if hmm_available and not agree:
    # Confidence-discounted blend: reduce HMM influence when it disagrees
    post = post_row.values.astype(float)
    hmm_weights = post @ weight_matrix
    hmm_exposure = float(post @ scalar_vec)
    # Discount HMM contribution by beta when disagreeing
    book_weights = (1 - self.beta) * rule_weights + self.beta * hmm_weights
    exposure = (1 - self.beta) * rule_exposure + self.beta * hmm_exposure
```

**New parameter:** `beta=0.3` (disagreement discount factor). Based on Nystrup's finding
that linear interpolation with any reasonable weight performs near-optimally.

**Parameters:** +1 (beta=0.3).

**Testing:** Compare regime state sequence before/after. Verify no lookahead introduced
(HMM posteriors are already computed via rolling window with monthly refit).

---

### Wave 1 Summary

| Signal | Book integration | Data source | Cost | Params | Orthogonality |
|--------|-----------------|-------------|------|--------|---------------|
| Copper/Gold | TFL-6, TFS-5 | yfinance | Free | +1 | VERY HIGH |
| Credit Spreads | TFL-7, TFS-6, CTL/CTS scaler | FRED | Free | +1 | HIGH |
| Absorption Ratio | Portfolio scaler | OHLCV | Free | +0 | N/A (meta) |
| Adaptive CUSUM | CTL/CTS gating | Existing | Free | +1 | N/A (infra) |
| Prob Regime Blend | Regime weights | Existing | Free | +1 | N/A (infra) |

**Parameter count after Wave 1:** 13 + 4 = 17/20 (soft cap).

**Go/No-Go gate for Wave 2:**
- Tier 1: Each new signal IC > 0 at 7d horizon, |corr| < 0.70 with existing signals
- Tier 3: Full pipeline PBO remains < 0.30, CPCV ≥ 60% positive paths
- Bootstrap CI lower bound > 0

---

## Wave 2: Derivatives + Volatility Signals

### 2A. Variance Risk Premium (VRP)

**Rationale:** Among the most robustly documented risk premia in finance, dramatically
larger in crypto than equities. Alexander & Imeraj (2021, *J Alternative Investments*):
BTC implied vol persistently exceeds realized vol. Almeida et al. (2024): higher VRP
in low-vol regimes (~0.17) than high-vol (~0.12). Forward-looking, options-derived signal.

**Data source:** Deribit public API (`public/get_volatility_index_data`). Free, no auth.
BTC and ETH DVOL. Already fetched by `src/data/fetchers/deribit.py` for CTL-4.

**Construction:**
```python
dvol_30d = deribit_dvol_close / 100  # Annualized IV
rv_30d = log_ret.rolling(30).std() * np.sqrt(365)  # 30d realized vol (annualized)
vrp = dvol_30d - rv_30d  # Positive = IV overestimates future RV
vrp_z = z_score_normalize(vrp, window=90)
```

**FeatureStore method:** `vrp(symbol) -> pd.Series` (daily).

**Alt coverage:** For SOL/AVAX/LINK, proxy via beta-scaling: `vrp_proxy = vrp_btc * beta`.
Beta estimated as 90d rolling covariance of log returns vs BTC, divided by BTC variance.

**Book mapping:**
- `vrp_z > 1.0` → TFL (fear premium overpriced, go long). Component TFL-8, ~5% weight.
- `vrp_z < -1.0` → TFS (realized vol catching up, crisis mode). Scaler on TFS, not new
  component (to avoid altering multi-confirm gate).
- Regime interaction: strongest in choppy/transition regimes (VRP mean-reverts); less
  useful during sustained trends.

**Parameters:** +0 (90d z-score, 1.0/-1.0 thresholds match existing architecture).

---

### 2B. Realized Volatility Term Structure

**Rationale:** Short-to-long-term RV ratio captures mean-reversion dynamics and impending
breakouts. Fidelity Digital Assets (2024): low BTC realized vol precedes bull market
onsets. Inverse leverage effect in crypto (Hou et al., 2020): positive returns increase
vol, so inverted vol TS signals shocks in either direction.

**Data source:** Computed from OHLCV. Zero cost.

**Construction:**
```python
rv_5d = log_ret.rolling(5).std() * np.sqrt(365)
rv_30d = log_ret.rolling(30).std() * np.sqrt(365)
rv_ratio = rv_5d / rv_30d
rv_ratio_smooth = rv_ratio.ewm(span=3).mean()
rv_ratio_z = z_score_normalize(rv_ratio_smooth, window=60)
```

**FeatureStore method:** `rv_term_structure(symbol) -> pd.Series` (daily).

**Distinction from existing CTL vol TS inversion scaler:** CTL already has a 7d/30d
Parkinson vol ratio scaler (session 6). That scaler amplifies CTL signal amplitude.
This new signal uses 5d/30d close-to-close RV as a DIRECTIONAL input with different
book mappings and an independent z-score baseline.

**Book mapping:**
- `rv_ratio_z > 1.5` after selloff (14d return < -5%) → CTL scaler 1.3× (vol spike =
  mean-reversion opportunity)
- `rv_ratio_z > 1.5` after rally (14d return > 5%) → TFS scaler 1.2× (overextension)
- `rv_ratio_z < -0.7` sustained → breakout imminent signal → amplify existing book
  signals by 1.2× (use TSMOM direction)

**Parameters:** +1 (5d/30d ratio windows — 5d is standard short-term RV).

---

### Wave 2 Summary

| Signal | Book integration | Data source | Cost | Params | Orthogonality |
|--------|-----------------|-------------|------|--------|---------------|
| VRP | TFL-8, TFS scaler | Deribit | Free | +0 | HIGH |
| RV Term Structure | CTL/TFS scaler | OHLCV | Free | +1 | HIGH (2nd order) |

**Parameter count after Wave 2:** 17 + 1 = 18/20.

**Go/No-Go gate for Wave 3:** Same criteria as Wave 1 gate.

---

## Wave 3: Microstructure + Sentiment

### 3A. Amihud Illiquidity Ratio

**Rationale:** Amihud (2002) foundational measure. Crypto twist: Wei (2018) found no
illiquidity premium in level, but CHANGE in illiquidity predicts short-term negative
returns. Brauneis et al. (2021, *J Banking & Finance*) validated alongside Kyle-Obizhaeva.

**Data source:** OHLCV (price + volume). Zero cost. Must use real-volume exchanges.

**Construction:**
```python
amihud_daily = abs(log_return) / usd_volume
log_amihud = np.log(amihud_daily.rolling(21).mean() + 1e-12)
amihud_z = z_score_normalize(log_amihud, window=90)
# Orthogonalize against TSMOM (correlation ~0.3 without this)
amihud_resid = amihud_z - beta * tsmom_30d  # beta from rolling OLS
```

**FeatureStore method:** `amihud_illiquidity(symbol) -> pd.Series` (daily, residualized).

**Book mapping:**
- Rising `amihud_z > 1.5` → TFS scaler 1.2× (liquidity withdrawal = stress incoming)
- Falling `amihud_z < -0.5` → TFL scaler 1.1× (improving liquidity)
- Cross-sectional: overweight assets with improving liquidity

**Parameters:** +1 (21d rolling window, standard from Brauneis et al.).

---

### 3B. Cross-Exchange Price Dispersion

**Rationale:** Makarov & Schoar (2020, *J Financial Economics*): arbitrage index below 2%
normally, spikes to 4%+ during stress. Pure microstructure signal; essentially zero
expected correlation with MVRV.

**Data source:** CCXT library (free, open-source, 100+ exchanges). Coverage: all 5 assets.

**Construction:**
```python
# For backtesting: use historical close from multiple exchanges (yfinance + CCXT)
# For live: fetch real-time from 4 exchanges
exchanges = [ccxt.binance(), ccxt.coinbasepro(), ccxt.kraken(), ccxt.okx()]
prices = [ex.fetch_ticker(f'{symbol}/USDT')['last'] for ex in exchanges]
dispersion = np.std(prices) / np.mean(prices)  # CoV
disp_7d = dispersion_daily.rolling(7).mean()
disp_z = z_score_normalize(disp_7d, window=90)
```

**FeatureStore method:** `cross_exchange_dispersion(symbol) -> pd.Series` (daily).

**Implementation note:** For backtesting, historical multi-exchange data is limited.
Options: (a) CoinMetrics reference rates (free Community tier) from multiple exchanges,
(b) use Binance + Coinbase OHLCV from yfinance where available, (c) defer to live-only
signal. Recommend option (b) for initial evaluation — 2-exchange dispersion captures
the same dynamics with less data infrastructure.

**Book mapping:**
- `disp_z > 2.0` → TFS scaler 1.3× (extreme fragmentation = systemic stress)
- `disp_z > 1.0` → CTS scaler 1.2× (market structure unreliable, reduce contrarian size)
- Interaction: high dispersion + negative momentum = panic (amplify shorts)

**Parameters:** +0 (7d/90d windows standard; 2.0 threshold structural).

---

### 3C. Google Trends Attention Reversal

**Rationale:** Kristoufek (2013, *PLoS ONE*): bidirectional causality between Google Trends
and BTC price. Arratia & López-Barrantes (2021): profitability in long-short context.

**Data source:** pytrends Python package. Free, no API key. Rate limit ~1,400 queries/session.
Weekly resolution (matches PRISM rebalance).

**Construction:**
```python
fear = df[['crypto crash', 'bitcoin crash']].mean(axis=1)
greed = df[['buy bitcoin', 'buy crypto']].mean(axis=1)
ratio = fear / (greed + 1)
z_ratio = z_score_normalize(ratio, window=8)
gt_signal = -z_ratio  # Contrarian: high fear → positive
```

**FeatureStore method:** `google_trends_reversal() -> pd.Series` (weekly, market-wide).

**Fetcher changes:** Extend existing `pytrends_` fetcher to pull multi-term data (fear vs
greed queries) rather than single "Bitcoin" SVI.

**Book mapping:**
- `gt_signal > 1.0` → TFL scaler (contrarian buy during extreme fear)
- `gt_signal < -1.0` → TFS scaler (contrarian sell during euphoria)
- Very low weight: 3% of signal stack (experimental).

**Risk factors:**
- Non-deterministic: Google normalizes differently on each pull
- 5-year max history per pull (backtest coverage limited)
- Doc 2 found F&G Index (which includes Google Trends) has "no OOS forecasting gain"
- **Recommendation: treat as experimental. Evaluate but be prepared to discard.**

**Parameters:** +0 (8-week z-score from natural weekly resolution).

---

### Wave 3 Summary

| Signal | Book integration | Data source | Cost | Params | Orthogonality |
|--------|-----------------|-------------|------|--------|---------------|
| Amihud Illiquidity | TFL/TFS scaler | OHLCV | Free | +1 | MOD→HIGH (resid.) |
| XE Dispersion | TFS/CTS scaler | CCXT | Free | +0 | VERY HIGH |
| Google Trends | TFL/TFS scaler | pytrends | Free | +0 | HIGH |

**Final parameter count:** 18 + 1 = 19/20 soft cap.

---

## Deferred Signals (Require Paid Data)

These signals require CryptoQuant Advanced ($29/mo) or similar paid services:

| Signal | Data source | Cost | Priority if budget allows |
|--------|-------------|------|--------------------------|
| Exchange Net Flow | CryptoQuant | $29/mo | HIGH (orthogonal to MVRV) |
| SSR Change Rate | CryptoQuant/Glassnode | $29/mo | MEDIUM |
| aSOPR | CryptoQuant/Glassnode | $29/mo | MEDIUM (MVRV correlated) |
| Liquidation Cascade Composite | CoinGlass (already have) | $0 extra | LOW (overlaps CTL-3) |
| Perp Futures Basis | CoinGlass / Binance | $0 extra | LOW (high funding corr) |

**Decision point:** After Wave 3 evaluation, if signals perform well, the marginal value
of adding exchange net flow and SSR may justify CryptoQuant subscription.

---

## Implementation Order Within Each Wave

Each wave follows the autoresearch evaluation protocol:

### Per-signal evaluation (Tier 1):
1. Implement FeatureStore method
2. Implement fetcher/schema changes (if needed)
3. Compute IC at 3d/7d/14d/28d horizons
4. Compute rolling 63d IC correlation with ALL existing signals
5. **Rejection gate:** |r| > 0.70 with any existing signal → discard

### Per-signal integration (Tier 2):
1. Add as component/scaler in target book(s)
2. Run autoresearch `evaluate.py` (IC + correlation)
3. Run `evaluate_robustness.py` (IC decay, rolling IC, turnover)
4. **Flag:** rolling IC < 50% positive windows → review before proceeding

### Wave-level evaluation (Tier 3):
1. Full pipeline backtest with all wave signals active
2. CPCV (N=6, k=2, embargo=2wk) — ≥60% positive paths required
3. PBO — must remain < 0.30
4. Bootstrap CI — 95% lower bound > 0
5. Regime stability — ≥3/4 cells positive
6. **Go/No-Go:** If PBO degrades above 0.30, revert wave and investigate

### Evaluation order within waves:
- **Wave 1:** copper/gold → credit spreads → absorption ratio → adaptive CUSUM → prob blending → TIER 3
- **Wave 2:** VRP → RV term structure → TIER 3
- **Wave 3:** Amihud → XE dispersion → Google Trends → TIER 3

---

## Book Weight Adjustments

Adding components to TFL/TFS requires weight rebalancing. The approach:

**TFL (currently 5 components at 35/25/15/10/15):**
Adding TFL-6 (copper/gold, 8%), TFL-7 (credit, 7%), TFL-8 (VRP, 5%):
- Total new: 20%
- Scale existing weights by 0.80: 28/20/12/8/12 + 8/7/5 = 100%

**TFS (currently 4 components at 35/25/25/15 with multi-confirm gate):**
Adding TFS-5 (copper/gold) and TFS-6 (credit) as ADDITIVE components, not gate participants.
- Gate remains: 4/4 → 100%, 3/4 → 50%, ≤2 → 0%
- After gate, additive blend: 80% × gated_signal + 10% × copper_gold + 10% × credit
- These additive weights are INITIAL values; evaluated during autoresearch Tier 1
  and adjusted if IC analysis warrants. The multi-confirm gate structure is not touched.
- Preserves the structural multi-confirm constraint

**CTL/CTS:** No new components. Only scalers (credit stress, RV term structure). No weight
changes needed. Activation gates unchanged.

---

## Risk Considerations

1. **Adding components to TFL/TFS increases the number of active signals.** Each new signal
   adds information but also noise. The autoresearch Tier 1-3 evaluation is designed to
   catch signals that degrade PBO. If PBO rises above 0.30 after any wave, the wave is
   reverted.

2. **Cross-exchange dispersion (Wave 3) requires live API calls.** For backtesting, use
   2-exchange proxy (Binance + Coinbase via yfinance). For live trading, use CCXT with
   error handling for exchange outages.

3. **Google Trends (Wave 3) is explicitly experimental.** Non-deterministic data makes
   backtesting unreliable. Doc 2's finding that F&G has "no OOS forecasting gain" applies
   partially to Google Trends. Expect this signal to be discarded at Wave 3 evaluation.

4. **VRP proxy for altcoins via beta-scaling (Wave 2)** introduces model risk. The beta
   estimate is noisy with 90d rolling windows and N=5 assets. If VRP proxy IC is negative
   for alts, restrict VRP to BTC/ETH only.

5. **Parameter budget at 19/20 after all waves.** One parameter slot remains. This is
   intentional — leaves room for one adjustment discovered during evaluation. If all
   waves pass, the 1 remaining slot can be used for a final calibration.

---

## Files to Create/Modify

### New files:
- `src/data/fetchers/commodities.py` — yfinance copper/gold fetcher
- `src/portfolio/absorption.py` — absorption ratio computation
- (Optional) `src/signals/scalers/` — if scaler logic grows, extract to dedicated module

### Modified files:
- `src/data/schema.py` — new tables: `commodity_prices`, `credit_spread`
- `src/data/store.py` — CRUD for new tables
- `src/data/features.py` — new methods: `copper_gold_ratio()`, `credit_spread()`,
  `vrp()`, `rv_term_structure()`, `amihud_illiquidity()`,
  `cross_exchange_dispersion()`, `google_trends_reversal()`
- `src/data/fetchers/fred.py` — add `BAMLH0A0HYM2` series
- `src/data/fetchers/pytrends_.py` — extend for multi-term fear/greed queries
- `src/signals/books/tfl.py` — add TFL-6 (copper/gold), TFL-7 (credit), TFL-8 (VRP)
- `src/signals/books/tfs.py` — add TFS-5 (copper/gold), TFS-6 (credit) as additive post-gate
- `src/signals/books/ctl.py` — add credit stress scaler, RV TS scaler
- `src/signals/books/cts.py` — add credit stress scaler, dispersion scaler
- `src/portfolio/cusum.py` — add `adaptive_cusum_filter()`
- `src/portfolio/constructor.py` — integrate absorption ratio scaler
- `src/regime/blender.py` — add `beta` parameter for disagreement blending
- `src/cli.py` — update pipeline to use adaptive CUSUM, wire new data backfill
- `tests/` — new tests for all new features and signals

---

## Success Criteria

**Per-wave:**
- All new signals IC > 0 at ≥1 horizon (3d/7d/14d/28d)
- No new signal |corr| > 0.70 with any existing signal
- PBO remains < 0.30
- CPCV ≥ 60% positive paths (currently 100%)
- Bootstrap CI 95% lower bound > 0

**Full integration:**
- Sharpe improvement or stable (not expecting large gains — signals are scalers/small components)
- PBO ≤ 0.30 (hard gate)
- CPCV mean Sharpe ≥ current 1.712 (non-regression)
- Turnover does not increase > 50% (new signals should not cause churn)
- Parameter count ≤ 20 (soft cap)
