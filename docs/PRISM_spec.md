# PRISM v4 — Master Architecture Specification

**Version:** 4.0  
**Date:** 2026-04-07  
**Status:** Active — supersedes all prior version specs  
**Branch:** feat/v4-architecture

---

## Authority

This document is the master design specification for PRISM v4. When this file
and CLAUDE.md conflict, this file wins. When this file and any backtest result
conflict, this file wins. Template weights, IC parameters, and validation
thresholds are LOCKED in this document — they are not adjusted based on
in-sample results.

---

## 1. Research Phase and Account Targets

**Research phase:** Paper Trading Phase — forward test running since Jan 2026.  
**No live capital deployed.**  
**Account target:** $25–40K minimum viable NAV (see Section 11).  
**Venues:** Coinbase CFM (Phase 1, 10 assets) + Kraken Futures (Phase 2, +15 assets).  
**Rebalance:** Weekly, Friday 16:00–18:00 ET.  
**Vol target:** 15% annualized base (σ_base = 0.15).

---

## 2. What Changed from v3

| Component | v3 | v4 |
|---|---|---|
| Signal books | 4: TFL, TFS, CTL, CTS | 3: TF, CT, FC |
| Activation gates | Hard count-based per book | None — removed entirely |
| Within-book weighting | IC with hard gate at IC ≤ 0.02 | IC-proportional + James-Stein shrinkage |
| IC estimator | Cross-sectional Spearman (N≈5 obs/date) | Pooled panel Spearman (N×W obs per estimate) |
| IC horizon | Inconsistent | Book-specific: TF=5d, CT=21d, FC=7d |
| Feature standardization | Cross-sectional for all | TS features: own-history EWMA z-score; XS: cross-sectional |
| Cross-book weighting | Fixed locked regime templates | IC-proportional + regime scalar amplitude modulation |
| Regime layer | Hard state routing, locked allocation weights | Soft HMM posterior + amplitude scalar matrix |
| Changepoint detection | None | BOCPD override on regime scalars |
| IC estimation window | Fixed (W_TF=63d, W_CT=84d, W_FC=70d) | Adaptive: contracts post-break, expands in stable regimes (BOCPD-driven) |
| Universe | 5 assets (BTC/ETH/SOL/AVAX/LINK) | 10 Phase 1 (CFM) + 15 Phase 2 (Kraken) = 25 total |
| Execution model | Spot longs (Coinbase Advanced) + perp shorts (CFM) | All-perp: all positions via perp contracts |
| Funding carry scope | Short perp leg only | Both long and short legs (symmetric) |
| Idle cash yield | Not modeled | FRED DFF minus 10bps, applied to non-margin NAV |
| Contract granularity | Continuous (unexecutable) | Rounded to whole contracts before cost calculation |
| TS standardization | Rolling 252-day window | EWMA span=252 (smooth, no boundary discontinuities) |
| IC smoothing | None | Causal 2nd-order Butterworth low-pass (cutoff=13 weeks) |
| Features per book | Variable | 10 per book (8 core + 2 options). Options: BTC/ETH only |
| TS standardization | Rolling window | EWMA (span=252) |

### What Is NOT Changing

- Vol target: 15% annualized base
- IC-adaptive vol target (Level 5): retained, formula unchanged
- Parkinson volatility estimator: `σ²_p = (1/(4×ln2)) × (ln(H/L))²` rolled 21d
- Drawdown scaling: convex, `scale = max(0.10, 1 - (DD/0.35)^1.5)`, floor 0.10
- Granularity filter: `|D_i| ≥ $50`, rebalance only if `|ΔD_i| > 0.02 × NAV`
- Transaction costs: tiered BTC/ETH 10bps, SOL/AVAX 25bps, LINK/XRP/DOT/DOGE/LTC/ADA 40bps
- CPCV parameters: N=6, k=2, purge=1wk, embargo=2wk
- PBO threshold: < 0.30
- DSR threshold: p < 0.05
- HMM: 3-state, diagonal Gaussian, monthly refit, 20 restarts, sorted by emission variance
- Symmetric CUSUM filter: threshold=0.05

---

## 3. Universe

### 3.1 Phase 1 (10 assets — CFM execution)

```
BTC, ETH, SOL, AVAX, LINK, XRP, DOT, DOGE, LTC, ADA
```

**Eligibility dates (earliest entry to IS backtest):**

| Asset | OHLCV from | Gate.io Funding from | MVRV | DVOL |
|---|---|---|---|---|
| BTC | 2019-01-01 | 2019-11-18 | ✓ | ✓ |
| ETH | 2019-01-01 | 2019-11-20 | ✓ | ✓ |
| SOL | 2020-04-10 | 2020-11-09 | ✗ | ✗ |
| AVAX | 2020-09-22 | 2020-09-22 | ✗ | ✗ |
| LINK | 2019-01-01 | 2020-02-24 | ✗ | ✗ |
| XRP | 2019-01-01 | 2022-01-01 | ✗ | ✗ |
| DOT | 2020-08-01 | 2022-01-01 | ✗ | ✗ |
| DOGE | 2019-01-01 | 2022-01-01 | ✗ | ✗ |
| LTC | 2019-01-01 | 2022-01-01 | ✗ | ✗ |
| ADA | 2019-01-01 | NEEDS BACKFILL (target 2022-01-01) | ✗ | ✗ |

**ADA prerequisite:** ADA enters Phase 1 only after Gate.io funding rate coverage is
confirmed ≥ 2022-01-01 with <5% gap rate. If not confirmable, Phase 1 = 9 assets.

**Cost tiers:**
```python
COST_BPS = {
    'BTC': 10, 'ETH': 10,
    'SOL': 25, 'AVAX': 25,
    'LINK': 40, 'XRP': 40, 'DOT': 40, 'DOGE': 40, 'LTC': 40, 'ADA': 40
}
```

**Execution:** All positions via Coinbase CFM perpetual-style contracts.
No spot book. Positive weight D_{i,t} > 0 = long perp. Negative weight = short perp.

### 3.2 Phase 2 (15 additional assets — Kraken Futures execution)

Confirmed additions: ATOM, NEAR. Remaining 13 slots selected by Gates 1/2/3
(data coverage, execution confirmation, IC diagnostic). Selection locked before
any Phase 2 backtest runs.

**Cost tier — Phase 2:** 50bps round-trip until calibrated from observed spreads.

**Minimum viable NAV at N=25:** $40,000.

---

## 4. Signal Books

### 4.1 Core Principle: No Activation Gates

v3 activation gates (TFS 4/4, CTL ≥2/4, CTS ≥2/4) are removed entirely.
Replacement: IC-proportional weighting with James-Stein shrinkage. A feature
with persistently negative IC is gated to zero through the `max(IC, 0)` clip —
continuously and automatically, not via a hard threshold.

Prior weight asymmetry handles the Dobrynskaya (2021) finding on directional
asymmetry: long-side features receive 2× prior weight in TF and CT books.
Short-side suppression happens through priors, not gates.

### 4.2 Feature Standardization — Two Paths

**Time-Series (TS) standardization** — use when the signal's value relative to
the asset's OWN HISTORY matters (TSMOM, funding level, MVRV, DVOL, Fear & Greed):

```python
def ts_standardize(x: pd.Series, span: int = 252) -> pd.Series:
    x_shifted = x.shift(1)
    mu = x_shifted.ewm(span=span, min_periods=span // 2, adjust=False).mean()
    sigma = x_shifted.ewm(span=span, min_periods=span // 2, adjust=False).std()
    z = (x - mu) / sigma.clip(lower=1e-8)
    return z.clip(-3, 3)
```

Key: `adjust=False` (recursive EWMA). `shift(1)` before computing statistics
(no lookahead). span=252 identical memory to old 252-day rolling window — zero
new parameter.

**Cross-Sectional (XS) standardization** — use when the signal's value relative
to PEERS matters (XSMOM, relative funding, breadth, BTC lead-lag):

```python
def xs_standardize(panel: pd.DataFrame) -> pd.DataFrame:
    mu = panel.mean(axis=1)
    sigma = panel.std(axis=1).clip(lower=1e-8)
    z = panel.sub(mu, axis=0).div(sigma, axis=0)
    return z.clip(-3, 3)
```

**Critical rule:** If all assets could simultaneously show the same extreme value
and the signal should still fire for all of them → use TS standardization.
XS removes the common signal.

### 4.3 Book: TF (Trend Following)

**File:** `src/signals/books/tf.py`  
**Replaces:** `tfl.py` + `tfs.py` (delete both)  
**IC horizon:** 5 trading days  
**Assets:** All universe assets

| # | Feature | Type | Construction |
|---|---|---|---|
| 1 | `tsmom_7d` | TS | Log return 7d, own-history z-score |
| 2 | `tsmom_21d` | TS | Log return 21d, own-history z-score |
| 3 | `tsmom_63d` | TS | Log return 63d, own-history z-score |
| 4 | `oi_momentum` | TS | 14d ROC of open interest, own-history z-score |
| 5 | `xsmom_21d` | XS | 21d return, cross-sectional z-score |
| 6 | `btc_leadlag` | XS | BTC 7d log return → each non-BTC asset; 0 for BTC |
| 7 | `breadth` | XS | Fraction of assets with positive 14d return, sign-matched |
| 8 | `vol_dispersion` | XS | Parkinson vol / mean cross-sectional vol, signed by 7d momentum |
| 9 | `gex` | TS | Net dealer gamma / BTC market cap. Negated (neg GEX = momentum amplifying). BTC/ETH only |
| 10 | `options_call_put_volume` | TS | (Call vol − Put vol) / total vol, 5d. BTC/ETH only |

**Prior weights:**
```python
TF_PRIOR_WEIGHTS = {
    'tsmom_7d': 2.0, 'tsmom_21d': 2.0, 'tsmom_63d': 2.0, 'oi_momentum': 2.0,
    'xsmom_21d': 1.0, 'btc_leadlag': 1.0, 'breadth': 1.0, 'vol_dispersion': 1.0,
    'gex': 1.0, 'options_call_put_volume': 1.0,
}
```

### 4.4 Book: CT (Contrarian)

**File:** `src/signals/books/ct.py`  
**Replaces:** `ctl.py` + `cts.py` (delete both)  
**IC horizon:** 21 trading days  
**Assets:** All universe assets; MVRV/DVOL/options: BTC/ETH only (NaN for others)

| # | Feature | Type | Sign convention |
|---|---|---|---|
| 1 | `mvrv_zscore` | TS | `z = -ts_standardize(mvrv_raw)` |
| 2 | `funding_extreme` | TS | `z = -ts_standardize(funding_14d_avg)` |
| 3 | `dvol_fear` | TS | `z = ts_standardize(dvol_raw)` |
| 4 | `liquidation_cascade` | TS | `z = ts_standardize(liq_long_vol - liq_short_vol)` |
| 5 | `oi_exhaustion` | XS | `(0.5 - percentile_rank) × 2`, then XS standardize |
| 6 | `funding_divergence` | XS | Cross-sectional rank of 14d avg funding, negated |
| 7 | `fear_greed` | TS | `z = -ts_standardize(raw_index)` (market-wide, same for all assets) |
| 8 | `recession_momentum` | TS | `raw = (vix_z + dxy_mom_z) / 2`, then `z = -ts_standardize(raw)` |
| 9 | `iv_skew_25d` | TS | `raw = IV_25d_put - IV_25d_call`, `z = -ts_standardize(raw)`. BTC/ETH only |
| 10 | `pc_oi_ratio` | TS | `raw = put_OI / call_OI`, `z = -ts_standardize(raw)`. BTC/ETH only |

**Prior weights:**
```python
CT_PRIOR_WEIGHTS = {
    'mvrv_zscore': 2.0, 'funding_extreme': 2.0, 'dvol_fear': 2.0,
    'liquidation_cascade': 2.0,
    'oi_exhaustion': 1.0, 'funding_divergence': 1.0, 'fear_greed': 1.0,
    'recession_momentum': 1.0, 'iv_skew_25d': 1.0, 'pc_oi_ratio': 1.0,
}
```

### 4.5 Book: FC (Funding Carry)

**File:** `src/signals/books/fc.py`  
**New book — no predecessor to delete**  
**IC horizon:** 7 trading days  
**Assets:** All universe assets; CME basis/VRP/term structure: BTC/ETH or BTC only

| # | Feature | Type | Sign convention |
|---|---|---|---|
| 1 | `funding_carry` | TS | `z = -ts_standardize(funding_14d_avg)` |
| 2 | `funding_persistence` | TS | `z = ts_standardize(persistence_fraction)` |
| 3 | `funding_magnitude` | TS | `z = ts_standardize(abs(funding_14d_avg))` |
| 4 | `oi_carry_pressure` | TS | `raw = oi_zscore × sign(funding_14d_avg)`, `z = -ts_standardize(raw)` |
| 5 | `relative_funding` | XS | Cross-sectional rank of 14d avg funding, negated |
| 6 | `funding_momentum` | XS | `z = xs_standardize(delta_funding_4wk)` |
| 7 | `cme_basis` | TS | `z = -ts_standardize(cme_basis_raw)`. BTC only |
| 8 | `funding_stability` | TS | `z = ts_standardize(1 / rolling_std(funding, 28d))` |
| 9 | `vrp` | TS | `raw = dvol_30d_ann - parkinson_vol_30d_ann`, `z = ts_standardize(raw)`. BTC/ETH only |
| 10 | `options_term_structure` | TS | `raw = near_atm_iv(7-14 DTE) - far_atm_iv(60-90 DTE)`, `z = -ts_standardize(raw)`. BTC/ETH only |

**Prior weights:** All 1.0 (carry is symmetric — no long/short prior asymmetry)

**Orthogonality check required before first backtest:** Compute pairwise IC
correlations for (`funding_carry`, `funding_persistence`, `funding_magnitude`,
`funding_stability`). Drop lower-IC member if any pair |r| > 0.70.

---

## 5. IC Weighting Mechanics

### 5.1 Pooled Panel IC Estimator

At rebalance date t, for feature f in book b, pool all (asset, date) pairs
within the estimation window:

```python
# signal window: [t - W - h, t - h - 1]  (exclusive of current date)
# return window: [t - W,     t - 1]
# N × W ≈ 630–840 observations (vs N=10 for cross-sectional)
```

Book-specific IC horizons and windows:

| Book | IC Horizon h | Default W | W_min | W_max |
|---|---|---|---|---|
| TF | 5d | 63d | 21d | 94d |
| CT | 21d | 84d | 63d | 126d |
| FC | 7d | 70d | 21d | 105d |

W is adaptive (Section 5.4). Default W is the initial window before BOCPD
accumulates history.

### 5.2 IC Smoothing — Causal Butterworth

Apply before shrinkage, after pooled IC estimation. Uses `scipy.signal.lfilter`
(causal, single-pass) NOT `filtfilt` (non-causal, introduces lookahead).

- Cutoff period: 13 weeks (= 3 × REFIT_FREQUENCY_DAYS / 7 ≈ 3 × 4wk)
- Filter order: 2 (literature standard)
- Apply to IC TIME SERIES, not single estimate
- Clip to zero AFTER filtering (pre-clip causes ringing near zero)

### 5.3 Within-Book IC-Proportional Weights (monthly refit)

```
Step 1: IC_f_clipped = max(pooled_panel_ic(f), 0)
Step 2: weighted_ic_f = IC_f_clipped × prior_weight_f
        w_raw_f = weighted_ic_f / sum(weighted_ic_f)
        (fallback to prior-normalized equal weight if all IC = 0)
Step 3: w_star_f = (1 - 0.30) × w_raw_f + 0.30 × (1/10)   [James-Stein, λ=0.30]
Step 4: w_floored_f = max(w_star_f, 0.05)                   [floor δ=0.05]
        w_final_f = w_floored_f / sum(w_floored_f)
```

**Parameters (locked):**
```python
WITHIN_BOOK_SHRINKAGE = 0.30   # λ
WITHIN_BOOK_FLOOR = 0.05       # δ
EQUAL_WEIGHT_BASELINE = 1/10   # w_bar (10 features per book)
REFIT_FREQUENCY_DAYS = 21      # monthly
```

### 5.4 Graceful Degradation for Missing Features

When feature is NaN for an asset (e.g., `mvrv_zscore` for SOL), that feature
contributes zero weight. Remaining features renormalize to sum=1.

### 5.5 Book-Level IC and Cross-Book Weights

After computing per-asset book scores S_{i,b,t}, estimate book IC using same
pooled panel estimator on the composite score. Cross-book weights:

```
Step 1: W_b = IC_b / sum(IC_b)  (fallback to 1/3 if all zero)
Step 2: W_star_b = (1 - 0.20) × W_b + 0.20 × (1/3)   [λ=0.20]
Step 3: W_final_b = max(W_star_b, 0.05) / sum(...)     [floor δ=0.05]
```

**Parameters (locked):**
```python
CROSS_BOOK_SHRINKAGE = 0.20
CROSS_BOOK_FLOOR = 0.05
```

### 5.6 Adaptive IC Estimation Window

BOCPD run-length posterior provides the MAP estimate of days since last break.
Adaptive window = BOCPD MAP run-length, clipped to [W_min, W_max] per book.
Short run-length (recent break) → window contracts. Long run-length (stable) →
window expands. Immediately after a break, IC returns 0.0 and James-Stein
falls back to prior-weighted equal weights.

---

## 6. Regime Layer

### 6.1 HMM (unchanged from v3)

- 3 states: Trending (0), Choppy (1), Stress (2)
- Diagonal Gaussian emissions on [daily return, 30d vol, 20d autocorr]
- Monthly refit on 2-year rolling window, 20 random restarts
- States sorted by emission variance ascending (prevents label switching)
- Output: soft posterior vector p_t = (p_Trending, p_Choppy, p_Stress)

### 6.2 Regime Scalar Matrix (LOCKED — replaces allocation weights)

```
               Trending   Choppy   Stress
TF book:         1.20       0.50     0.30
CT book:         0.60       1.10     1.20
FC book:         0.90       1.00     0.80
```

Effective scalar per book: φ_b = M @ p_t  (matrix-vector product with HMM posterior)

These values are derived from first principles. Do not adjust based on IS results.

### 6.3 Composite Signal Formula

```
C_{i,t} = Σ_b  W_{b,t} × φ_{b,t} × S_{i,b,t}
```

No signal-agreement modulation. No directional suppression of any book.
CT fires on contrarian logic that may oppose TF — this is its value.

### 6.4 BOCPD Override

```python
PI_STAR = 0.80   # alarm threshold (locked)
hazard_lambda = 252  # expected run length = 1 year

# When pi_t > PI_STAR, blend phi toward Stress column of M:
blend_weight = (pi_t - PI_STAR) / (1.0 - PI_STAR)
phi_overridden = phi + blend_weight * (M[:, 2] - phi)
```

BOCPD input: BTC daily log returns only. BOCPD state updated incrementally
(streaming), not refitted on full series each step.

### 6.5 CUSUM Gating

Symmetric CUSUM filter (threshold=0.05) applied to BTC daily returns.
CT book signals are zeroed on non-CUSUM-event days, with 14-day linear
decay back after an event. Renamed `gate_ct_on_cusum` (was `gate_ctlcts_on_cusum`).
TF and FC books are NOT gated by CUSUM.

---

## 7. Portfolio Layer

### 7.1 Position Sizing

```
q_{i,t} = C_{i,t} / σ_{i,t}^asset × σ_t^target / sqrt(N_effective)
```

where `N_effective = N / (1 + (N-1) × ρ̂_t)` uses Ledoit-Wolf rolling
pairwise correlation.

**Ledoit-Wolf window:**
- N ≤ 15 assets: 30-day window (T/N = 3.0, well-conditioned)
- N > 15 assets: 60-day window (T/N = 2.4, required for N=25)

### 7.2 Position Caps (unchanged)

- Per-asset: max 30% gross notional
- Gross leverage: max 2.0×

### 7.3 Conviction Scorer (unchanged)

```
conviction[i] = |C_{i,t}|^0.5 × vol_stability[i]^0.2
```

No `exposure_scalar` in conviction (double-counting bug fixed in v3, must remain fixed).

### 7.4 Risk Controls (unchanged)

- Full liquidation: NAV < 0.50 × initial
- Vol spike: 5d vol > 2× 60d vol → halve positions for 5 days
- Single-asset: daily loss > 15% → zero that asset
- Correlation cap: avg pairwise > 0.85 → reduce 50%
- Drawdown: convex `max(0.10, 1 - (DD/0.35)^1.5)`

---

## 8. Execution Model

### 8.1 All-Perp (Amendment B)

All positions — long and short — are executed via perp contracts.
No spot book. The Coinbase Advanced spot account is eliminated.

**Funding P&L (symmetric):**
```python
pnl_funding_i = -funding_rate_i × weight_i × NAV × (holding_period_days / 365)
```
This single formula handles long (weight > 0) and short (weight < 0) correctly.

**Change from v3:** previously only applied when weight < 0.

### 8.2 Margin Management

Minimum margin buffer: 30% free margin before each rebalance. If violated,
scale all target weights down proportionally. This is a LIVE EXECUTION guard —
not a backtest parameter. In the backtest, assume margin is never binding at
the gross leverage levels PRISM generates (mean 0.29×, max 1.04×).

### 8.3 Idle Cash Yield (Amendment C)

```
yield_rate = max(FRED_DFF - 0.001, 0)   # 10bps haircut
idle_cash = NAV - required_margin        # per venue
idle_cash_pnl = idle_cash × yield_rate × (holding_period / 365)
```

At mean 0.29× gross leverage and 10% margin rate: idle cash ≈ 97% of NAV.
At 5% DFF: ≈4.75% CAGR addition. Material — must be modeled in every backtest path.

### 8.4 Contract Rounding (Amendment C)

Order of operations:
1. Compute target dollar positions from weights × NAV
2. Round to whole contracts (nearest integer)
3. Apply granularity filter ($50 minimum)
4. Calculate transaction costs on rounded change
5. Calculate funding carry on rounded position
6. Calculate idle cash yield on remaining NAV

**Contract multipliers for CFM (BTC confirmed; others must be verified):**
```python
CFM_CONTRACT_MULTIPLIERS = {
    'BTC':  0.01,       # 1/100 BTC nano perp — confirmed
    'ETH':  ...,        # verify from CFM docs
    'SOL':  ...,        # verify from CFM docs
    'AVAX': ...,        # verify from CFM docs
    'LINK': ...,        # verify from CFM docs
    'XRP':  ...,        # verify from CFM docs (Dec 2025 contract)
    'DOT':  ...,        # verify from CFM docs (Dec 2025 contract)
    'DOGE': ...,        # verify from CFM docs (Dec 2025 contract)
    'LTC':  ...,        # verify from CFM docs (Dec 2025 contract)
    'ADA':  ...,        # verify from CFM docs (Dec 2025 contract)
}
```

### 8.5 Minimum Viable NAV

| Universe | Minimum NAV | Reason |
|---|---|---|
| 10 assets (Phase 1) | $25,000 | BTC rounding error acceptable |
| 25 assets (Phase 2) | $40,000 | T/N conditioning + per-asset granularity |

Paper trading at $20K must acknowledge that BTC position cannot be sized correctly
(rounds to 0 or 1 contract, deviating from model by >100% of target).

---

## 9. Options Chain Data (Amendment D)

**Data source:** Deribit public API — `/api/v2/public/get_book_summary_by_currency`
**Coverage:** BTC and ETH only. SOL options too thin. All other assets: NaN.
**GEX source:** Laevitas ($99/mo) preferred for historical; raw Deribit chain acceptable for live.

**Options features are NaN (not 0.0) for non-BTC/ETH assets.** NaN → graceful
degradation in IC weighting renormalization. 0.0 would be treated as a valid signal.

**Expiry bucket conventions (not free parameters — industry standard):**
- Near-term: 7–14 DTE
- Far-term: 60–90 DTE
- ATM delta: |delta| closest to 0.50

---

## 10. Validation Framework (unchanged thresholds)

- **CPCV:** N=6, k=2, purge=1wk, embargo=2wk → C(6,2)=15 paths
- **PBO:** < 0.30 (conservative vs. standard 0.50)
- **DSR:** p < 0.05 with documented trial count
- **Regime stability:** positive Sharpe in ≥3 of 4 cells in {low/high vol × pos/neg trend}
- **Holdout:** Touch exactly once, after all gates pass + ≥4 weeks paper trading

**v3 results (PBO 0.125, CPCV mean 1.405) belong to the 4-book architecture.**
They do not carry forward. v4 validation resets to zero.

---

## 11. Parameter Budget

All parameters below are LOCKED. Any value not listed here must be derived
from theory and documented before implementation.

| Parameter | Value | Source |
|---|---|---|
| Vol target σ_base | 0.15 | Spec |
| IC horizon TF | 5d | Spec |
| IC horizon CT | 21d | Spec |
| IC horizon FC | 7d | Spec |
| W_TF (default) | 63d | Spec |
| W_CT (default) | 84d | Spec |
| W_FC (default) | 70d | Spec |
| W_min TF | 21d | 3 × h_TF, floored at 21 for stability |
| W_max TF | 94d | 1.5 × W_TF |
| W_min CT | 63d | 3 × h_CT |
| W_max CT | 126d | 1.5 × W_CT |
| W_min FC | 21d | 3 × h_FC |
| W_max FC | 105d | 1.5 × W_FC |
| Within-book shrinkage λ | 0.30 | Spec |
| Within-book floor δ | 0.05 | = w_bar / 2 |
| Cross-book shrinkage λ | 0.20 | Spec |
| Cross-book floor δ | 0.05 | Spec |
| Refit frequency | 21d | Spec |
| BOCPD hazard λ | 1/252 | 1-year expected run length |
| BOCPD alarm threshold π* | 0.80 | Spec |
| Regime scalar TF/Trend | 1.20 | Theory |
| Regime scalar TF/Chop | 0.50 | Theory |
| Regime scalar TF/Stress | 0.30 | Theory |
| Regime scalar CT/Trend | 0.60 | Theory |
| Regime scalar CT/Chop | 1.10 | Theory |
| Regime scalar CT/Stress | 1.20 | Theory |
| Regime scalar FC/Trend | 0.90 | Theory |
| Regime scalar FC/Chop | 1.00 | Theory |
| Regime scalar FC/Stress | 0.80 | Theory |
| EWMA span | 252 | = prior rolling window |
| Butterworth cutoff | 13wk | = 3 × refit_freq |
| Butterworth order | 2 | Literature standard |
| Max per-asset weight | 0.30 | Spec |
| Max gross leverage | 2.0× | Spec |
| Drawdown DDmax | -35% | Spec |
| Drawdown exponent | 1.5 | Chassang (2019) |
| Drawdown floor | 0.10 | Spec |
| CUSUM threshold | 0.05 | Spec |
| CT decay days | 14 | Spec |
| Granularity min $ | $50 | Spec |
| Rebalance threshold | 2% of NAV | Spec |
| Idle cash haircut | 10bps | USDC vs T-bill |
| Margin buffer threshold | 30% | Safety constraint |
| LW window N≤15 | 30d | T/N=3.0 |
| LW window N>15 | 60d | T/N=2.4 at N=25 |
| CPCV N | 6 | Spec |
| CPCV k | 2 | Spec |
| PBO threshold | 0.30 | Conservative |
| Butterworth VRP near DTE | 7–14 | Industry standard |
| Butterworth VRP far DTE | 60–90 | Industry standard |

---

## 12. Behavioral Rules (carry forward from CLAUDE.md)

1. Read files before making claims about them
2. Backtest humility checklist applies to every result (lookahead, survivorship, overfitting flags, costs, sample size, regime coverage)
3. Report performance with full context (period, n obs, IS/OOS, costs, benchmark)
4. Regime scalars are locked — do not adjust based on IS results
5. Holdout is touched exactly once, after all gates pass
6. Push back when Sharpe > 3.5, hit rate > 60%, or spec gates are being skipped
7. BOCPD must pass unit tests before being wired into the pipeline
8. Paper trading (src/paper_trading/) is paused pending v4 validation
