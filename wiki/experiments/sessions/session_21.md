# Session 21 — 10-Asset Universe Baseline + S21 Ablations

**Date:** 2026-04-09 / 2026-04-10
**Branch:** feat/v4-architecture
**Type:** Universe transition + autoresearch
**Total experiments:** 6 (0 kept)

## Summary

Primary purpose was establishing the true 10-asset IS baseline after the universe
expansion from 5 assets (PHASE1_SYMBOLS). All three planned S21 research directions
(xs_reversal_7d funding-gated, return_skewness_extreme BTC/ETH only, DFA Hurst
scaler) were rejected. A pre-S21 CT horizon test (21d→28d) was also rejected.
Post-session discovery: convexity_scaler (S20 keep on 5-asset) is net negative on
the 10-asset universe and was ablated.

**Net change: composite 0.036047 (no improvement vs S18 on 10-asset universe).**

---

## Context: Universe Expansion

All prior sessions (S1–S20) ran on 5 assets: BTC, ETH, SOL, AVAX, LINK.
As of S19/S20, DEFAULT_SYMBOLS was expanded to 10 assets (PHASE1_SYMBOLS):
BTC, ETH, SOL, AVAX, LINK, XRP, DOT, DOGE, LTC, ADA.

The S20 composite (0.036841) was on the 5-asset universe and is NOT a valid
baseline for 10-asset experiments. A fresh 10-asset baseline was required.

---

## 10-Asset Baseline Establishment

**Tier 1 (evaluate.py):**

| Metric | Value |
|--------|-------|
| TF IC (14d) | +0.052 |
| CT IC (21d) | +0.099 |
| FC IC (7d) | +0.043 |
| avg_pairwise_corr | 0.096 |
| **composite** | **0.036047** |
| Tests | 870/870 PASS |

Note: This matches S18-85 exactly. S19/S20 scaler additions (ADX, skewness,
convexity) all came out neutral or negative on the 10-asset universe; the true
clean baseline is structurally equivalent to the S18 endpoint.

**Tier 3 (validate_is_baseline.py — IS period 2020-01-01 to 2025-01-04, 247 weeks):**

| Metric | Value |
|--------|-------|
| Sharpe (ann) | +0.9531 |
| CAGR | 20.6% |
| Max Drawdown | -21.2% |
| Realized Vol | 19.6% (target 15%) |
| Calmar | 0.9684 |
| Sortino | 1.3674 |
| CPCV | 15/15 positive paths (mean Sharpe 0.9837) |
| PBO | 0.2500 — PASS |
| DSR | p=0.000000 — PASS |
| Regime Stability | 3/3 eligible cells — PASS |
| **Gates** | **4/4 PASS** |

Note: Vol utilization is 130.4% (19.6% realized vs 15% target). Trending regime
drives 29.3% realized vol; vol targeting is calibrated correctly for choppy/stress.

**IS diagnostic findings:**
- FC book is the highest-value contributor (leave-one-out marginal Sharpe +0.351)
- Strategy spends 80.6% of time in choppy regime; all 5 major drawdowns occur there
- Cross-book correlation all pairs < 0.12 — healthy diversity

---

## Pre-S21 Test: CT Horizon 28d

**Rationale:** IC diagnostic suggested CT peaks at 28d (0.089) vs 14d (0.085).
But the diagnostic only sampled {1, 3, 7, 14, 28}d — it missed 21d.

**Result:** CT IC (28d) = 0.089020 < CT IC (21d) = 0.099035. Composite dropped
from 0.036047 to 0.031439 (−0.004608). The diagnostic was misleading — 28d > 14d
but 21d > 28d. The true peak is at 21d.

**Decision:** REJECT. Reverted. 21d confirmed as the natural CT horizon.

---

## S21 Experiments

### Direction 1: xs_reversal_7d (funding-gated)

**Design:** xs_reversal_7d fires only when funding_14d > 0 per asset (crowded-long
environment). Hypothesis: in crowded-long environments, reversal has orthogonal cause
(forced long unwind) rather than correlation with TF XS momentum signals.

**Test sequence:**
- S21-1: weight=1.0 → SUSPICIOUS_IC triggered (CT IC > 0.10) at some configurations
- S21-2: weight=0.5 → avg_corr +0.042; still correlated with TF btc_leadlag/breadth

**Result:** REJECT. Funding gate insufficient — even gated firing correlates with
existing TF cross-sectional signals. Signal needs stronger orthogonality redesign.

| Config | CT IC | avg_corr | Composite | Decision |
|--------|-------|---------|-----------|----------|
| Baseline | 0.099 | 0.096 | 0.036047 | — |
| w=0.5 | — | +0.042 | < baseline | Reject |

---

### Direction 2: return_skewness_extreme (BTC/ETH only)

**Design:** _CT_SKEWNESS_BTC_ETH_ONLY=True restricts to BTC and ETH (longest history,
most stable IV regime) to reduce SUSPICIOUS_IC risk from the S20 all-asset version
(which fired at 0.122).

**Test sequence:**
- S21-4: BTC/ETH only, weight=0.5 → SUSPICIOUS_IC (CT IC > 0.10) still fired
- S21-5: weight=0.2 (all assets, lower attenuation) → SUSPICIOUS_IC still fired

**Result:** REJECT. SUSPICIOUS_IC fires at all tested weights (0.2, 0.5) on both
BTC/ETH-only and all-asset configurations. Signal appears to be IS-overfit at any
weight that produces measurable IC. Would need a longer OOS sample to validate.

---

### Direction 3: TF DFA Hurst Scaler

**Design:** DFA (Detrended Fluctuation Analysis) Hurst exponent scaler replacing
the broken R/S method from S20 (52.5% of values outside [0,1]). DFA is reliable
at 126d window. Scaler formula: `(1 + coeff × (H − 0.5) × 2).clip(0.5, 1.5)`.

**Pre-test validation:** DFA values confirmed in [0,1] for all assets (<5% violation).
Proceeded to coefficient testing.

**Test sequence:**
- S21-7: _HURST_COEFF=0.4 → positive signal (proceeded to S21-8)
- S21-8: _HURST_COEFF=0.3 → working tree left at 0.3

**Baseline measurement:** Running evaluate.py with the working tree (Hurst=0.3 active)
vs. reverting to 0.0 showed that Hurst=0.3 is net negative:

| Config | TF IC | Composite | Delta |
|--------|-------|-----------|-------|
| _HURST_COEFF=0.0 | 0.052031 | 0.036047 | baseline |
| _HURST_COEFF=0.3 | 0.051043 | 0.034778 | −0.001269 |

**Result:** REJECT all Hurst coefficients. DFA values are valid but the scaler
adds noise rather than signal on a universe dominated by choppy regime (80.6%
of time). With H≈0.5 (random walk) in choppy periods, the scaler is uninformative.
The 126d warmup period (defaulting to scaler=1.0) also dilutes signal in the
first ~18 months. _HURST_COEFF reverted to 0.0.

---

### Post-Session Discovery: Convexity Scaler Ablated on 10-Asset

**Context:** S20 kept convexity_scaler (TF IC 0.052→0.054, composite +0.000794)
on the 5-asset universe. The working tree had convexity_scaler hardcoded to
`pd.Series(1.0)` — a no-op. Testing whether to restore it on 10-asset:

| Config | TF IC | avg_corr | Composite | Delta |
|--------|-------|----------|-----------|-------|
| No convexity (1.0) | 0.052031 | 0.095695 | 0.036047 | baseline |
| Convexity active | 0.050129 | 0.101191 | 0.033764 | −0.002283 |

**Result:** ABLATED. The convexity scaler degrades TF IC by 0.002 and raises
avg_corr by 0.005 on the 10-asset universe. Altcoins (XRP, DOT, DOGE, LTC, ADA)
have noisier trend structure; the quadratic convexity of 21d log-price is less
predictive when trend quality varies widely across assets.

---

## Final Metrics

| Metric | S20 (5-asset) | S21 (10-asset) | Notes |
|--------|--------------|----------------|-------|
| Composite | 0.036841 | **0.036047** | Different universe — not a regression |
| TF IC (14d) | 0.054 | **0.052** | Convexity ablated on 10-asset |
| CT IC (21d) | 0.099 | **0.099** | Unchanged |
| FC IC (7d) | 0.043 | **0.043** | Unchanged |
| avg_corr | 0.096 | **0.096** | Stable |
| Tests | 870 | **870** | — |

---

## Key Learnings

1. **5-asset signals don't port directly to 10-asset.** Convexity and Hurst scalers
   were positive or neutral on BTC/ETH/SOL/AVAX/LINK but negative on the full 10-asset
   universe. Alts have lower trend quality, shorter data history, and noisier IC
   estimation — scalers that amplify trend conviction add noise for these assets.

2. **Diagnostic IC buckets can mislead.** The IC decay diagnostic sampled {1, 3, 7, 14, 28}d
   and showed 28d > 14d for CT, suggesting horizon extension. But 21d (between buckets)
   is actually the true peak. Always test the actual candidate value, not the nearest
   sampled bucket.

3. **xs_reversal funding gate is insufficient for orthogonality.** Funding-gated
   reversal still correlates with TF cross-sectional signals because both respond
   to the same crowding dynamic. A true orthogonal design would need to condition on
   something TF doesn't already capture (e.g., options market, on-chain metric).

4. **SUSPICIOUS_IC gate caught two more candidates correctly.** return_skewness_extreme
   at both BTC/ETH-only and all-asset configurations triggered the IC > 0.10 gate.
   With N=10 assets and 247 weekly observations, IC > 0.10 is implausible from a
   signal information-theory standpoint. The gate is well-calibrated.

5. **Hurst exponent in choppy-dominant regimes is uninformative.** 80.6% of IS time
   is classified as choppy (H≈0.5). The Hurst scaler only adds signal in the trending
   13.4% of time — insufficient frequency to pay for the noise it introduces in choppy
   periods. Consider regime-gating the Hurst scaler (only active in trending regime).

---

## Next Research Directions (Session 22)

The 10-asset universe opens new signal candidates that were infeasible at 5 assets:

**High priority:**
- **Cross-asset funding dispersion:** Std deviation of funding rates across 10 assets
  (not just XS mean). Higher dispersion = crowding heterogeneity = predictive of reversal.
  Orthogonal to existing CT signals which use absolute funding levels.
- **Vol-of-vol regime gate:** 30d rolling std of Parkinson vol. High vol-of-vol = regime
  transition risk. Could gate TF exposure scalar (reduce in vol-of-vol spikes).
- **Breadth quality filter:** Fraction of assets with positive IC vs. negative IC in
  rolling window. Low-quality breadth periods → reduce CT book weight. Uses the same
  breadth concept but as a filter, not a signal.

**Medium priority:**
- **Hurst with regime gate:** Only activate Hurst scaler when blended regime = "trending".
  Eliminates the choppy-regime noise issue; tests whether Hurst has genuine edge in trending.
- **FC basis curve:** CME futures basis vs. spot (premium/discount). Carry-based predictor
  orthogonal to funding rates. Data available for BTC/ETH via yfinance BTC=F.

**Deprioritized (S21 learnings):**
- xs_reversal redesign: requires stronger orthogonality mechanism than funding gate alone
- return_skewness: SUSPICIOUS_IC pattern suggests genuine overfit; skip until longer OOS
- DFA Hurst (ungated): revisit only with regime gate
