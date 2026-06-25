# PRISM — Statistical Analysis Battery (Fundamentals of Alpha Research)

Statistical analyses of the PRISM strategy applying the *Fundamentals of Alpha Research* seminar framework
(A. Smirnov) and two reference texts — Carver, *Systematic Trading* and Ilmanen, *Expected Returns*. Read-only
consumers of the canonical `combined_e2_bv26` pipeline; nothing here changes production behaviour.

**Reproduce:** `uv pip install -e ".[analysis]"` then `uv run python analysis/seminar/run_all.py`
(per-analysis JSON in `analysis/seminar/out/`). Each script is independently runnable.

**Convention.** Returns are weekly **simple** ROI (`roi = px_t/px_{t-1} − 1`, per Session 3), Sunday-anchored,
n=330 weeks (2020-02 → 2026-05). Sharpe is `mean/std·√52`. Reconciliation of the headline number across conventions:

| convention | Sharpe |
|---|---|
| weekly **simple**, arithmetic (this report) | **0.95** |
| weekly **log**, arithmetic (CPCV / audit) | 0.85 |
| geometric, rf=5% (`benchmarks.py`, deck headline) | 0.70 |

All three are the same return stream. Newey–West HAC t-stat of the mean = **3.06** (p=0.002) — the edge is
statistically significant and robust to autocorrelation.

---

## Executive summary — what the battery shows

1. **PRISM is genuinely idiosyncratic.** A 13-factor model (crypto + Fama-French + macro) explains **R²=3.1%** of
   its variance — **96.9% is specific**. Orthogonalizing to risk factors removes <1.3% of vol because there is
   almost no factor variance to strip (residual-to-factor correlation ≈ 0). *(S4 risk-factor story; Ilmanen.)*
2. **The edge is statistically real** (HAC t=3.06) but **cost-tight**: gross Sharpe **1.48 → net 0.95**, a cost
   drag of **0.53 SR = 36% of gross** — inside Carver's 33–50% "speed limit" but near the upper bound.
3. **The carry book is dead weight; the contrarian book is the engine.** Leave-one-out: removing FC *raises*
   Sharpe 0.95→**1.17**, removing CT collapses it to **0.46**. *(S3 PNL decomposition.)*
4. **The majors don't pay for their trading.** BTC, ETH and 7 others have trading costs exceeding their gross PNL;
   the edge is concentrated in the alts (ADA, XRP, LTC, SOL, RUNE). *(Carver cost-per-instrument.)*
5. **Market-neutral, mildly defensive, robust across macro states.** Positive Sharpe in *every* macro cut; best in
   high-recession-probability (1.64) and trending (1.66) environments; in BTC's 5 worst weeks PRISM averaged
   **−2.6% vs BTC −25%.** *(Ilmanen conditional performance + tail risk.)*
6. **Honest marks, with a twist.** Returns are non-normal (Jarque-Bera p≈0, fat tails) and show **mild *negative*
   autocorrelation** (lag-2 ACF −0.17) — which *deflates* the Sharpe rather than inflating it. No stale-pricing
   artifact. *(S2 "get to know your data".)*

---

## WS3 — Risk model, factor orthogonalization, diversification  *(S4 + Ilmanen + Carver)*

### Statistical risk model (PCA) — `risk_model.py`
PCA on the 18-asset weekly return correlation matrix (n=346):

| | PC1 | top-2 | top-3 | top-5 |
|---|---|---|---|---|
| cumulative variance (absorption ratio) | **48.0%** | 55.1% | 61.5% | 71.2% |

PC1 is the crypto "market" factor (48% of cross-asset variance). The **absorption ratio** (Kritzman & Li 2010) —
share of variance in the top-5 PCs — averages **82%** on a rolling 52-week window (range 66–91%, latest 88%): crypto
is a highly co-moving, systemically concentrated asset class, which is exactly why diversification is hard (below).

### Portfolio variance decomposition (factor vs specific)
PRISM weekly return regressed on 13 factors (crypto market/mom/carry + FF5+UMD + DXY/gold/VIX/rates), HAC SE:

| factor-explained R² | specific share | factor vol (ann) | specific vol (ann) | residual alpha (ann, t) |
|---|---|---|---|---|
| **3.1%** | **96.9%** | 3.9% | 21.7% | +14.9% (t=1.98) |

Per-factor variance shares are all < 1.4% (largest: crypto momentum 1.3%, crypto market 0.9%). **The strategy's risk
is overwhelmingly idiosyncratic** — it is not a repackaged factor premium.

### Factor orthogonalization — `factor_orthogonalization.py`
Residualizing PRISM against each factor set (S4: "limiting risk-factor exposure brings value by reducing σ"):

| factor set | Sharpe raw → resid | vol reduction | residual–factor corr |
|---|---|---|---|
| equity (FF5+UMD) | 0.92 → 0.80 | **0.3%** | ≈ 0 |
| crypto (mkt/mom/carry) | 0.92 → 0.72 | 1.1% | ≈ 0 |
| combined (9 factors) | 0.92 → 0.75 | **1.3%** | ≈ 0 |

**The honest reading:** orthogonalization buys almost nothing here — *because PRISM is already near-factor-neutral*
(only 1.3% of vol is factor-driven). The Sharpe dip on residualization is removing the small factor-explained
*return*, not a vol benefit. For a book that already carries near-zero factor beta, the "risk factor story" has
little left to add — a strength, not a gap.
- **cvxpy min-variance illustration:** a risk-model-aware (LedoitWolf-covariance) min-variance carry construction
  cuts ex-ante vol **22%** vs equal-weight for the same carry exposure — showing the *mechanism* by which a
  covariance-aware construction reduces risk (N=18 limits precision; illustrative).

### Diversification — `diversification.py`  *(Carver + S4 cross-alpha rule)*
- **Cross-alpha (cross-book) correlation** of the three books' standalone L/S returns: max |off-diagonal| =
  **0.11**, all pairs **PASS** the 0.70 gate (S4: mature desks disallow alphas correlated >~0.7 to existing ones;
  PRISM's own orthogonality gate is 0.70). The books are genuinely independent (TF/CT slightly *negative*).
- **Carver multipliers (18 assets):** Instrument Diversification Multiplier **IDM = 1.49**; Forecast
  Diversification Multiplier **FDM = 1.81** (books avg corr −0.04). Effective N = 15.3 naive / **2.3
  correlation-adjusted**. The production sizing divisor `√(N/(1+(N−1)ρ))` = **1.34** at the realized avg pairwise
  correlation ρ=0.53 (rolling Ledoit-Wolf), vs a naive √N = 4.24 — **crypto's high cross-correlation cuts the
  diversification benefit to ~⅓ of the independent-asset ideal.** PRISM's correlation-adjusted sizing already
  reflects this (it does not assume √N).

---

## WS4 — PNL decomposition, trading analytics, cost-in-Sharpe  *(S3 + Carver)*

### PNL decomposition — `pnl_decomposition.py`
**Leave-one-out book ablation** (zero a book, re-run the pipeline; full Sharpe 0.95):

| remove | LOO Sharpe | Δ vs full | mean ann contribution |
|---|---|---|---|
| TF (trend) | 1.06 | +0.11 | −1.4% |
| **CT (contrarian)** | **0.46** | **−0.49** | **+9.6%** |
| **FC (carry)** | **1.17** | **+0.22** | −7.2% |

**CT is the engine; TF and FC are dilutive at their current weight.** (Regime-routing makes contributions
non-additive — LOO deltas are the honest framing.) This corroborates the separate finding that a 2-book (TF+CT)
configuration improves the strategy out-of-sample.
- **Per-asset:** top earners ADA/XRP/LTC/SOL/RUNE; worst FIL/BTC/LINK/AAVE/UNI. Concentration top-1 **16.7%**,
  top-3 **43.1%** — **PASS** (≤50% / ≤70% gates).
- **Long vs short:** long sleeve Sharpe **1.22** (+2.36 cumulative), short sleeve **−0.13** (−0.24 cumulative).
  The short book is a drag on raw return — its value is the *hedge* (negative beta, below), not standalone PNL.
- **By regime:** trending 1.30 · choppy 0.90 · stress 0.12. **By year:** 2020 2.09 · 2021 0.10 · 2022 1.30 ·
  2023 0.89 · 2024 0.81 · 2025 0.88.

### Trading analytics — `trading_analytics.py`
| | win rate | payoff (W/L) | profit factor | expectancy/wk |
|---|---|---|---|---|
| overall | 56.1% | 1.13 | 1.44 | +0.40% |
| trending | 57.1% | 1.20 | 1.60 | +0.69% |
| choppy | 56.9% | 1.07 | 1.42 | +0.35% |
| stress | 42.9% | 1.39 | 1.05 | +0.05% |

Win rate is a defensible 56% (below the 60% overfit flag). In stress, the win rate drops below 50% but the payoff
ratio rises to 1.39 — it loses more often but wins bigger, netting roughly flat. **Turnover** = 31.8× two-way
annualized → **implied holding period 3.3 weeks** (highest in trending, 55×).

### Cost in Sharpe units — `cost_in_sharpe.py`  *(Carver "speed limit")*
| gross SR | net SR | cost drag (SR) | % of gross | Carver verdict |
|---|---|---|---|---|
| **1.48** | **0.95** | 0.53 | **35.8%** | within 33–50% limit (near upper bound) |

(Log convention: gross 1.39 → net 0.85, matching the deck.) **Carver's rule** — keep trading costs below ~⅓ to ½
of pre-cost Sharpe — is **met but tight**: PRISM spends 36% of its raw edge on costs. The breakeven is **2.76×**
modeled cost (3× turns it negative). **Nine assets don't pay for their own trading** (cost > gross PNL): BTC, ETH,
LINK, DOT, DOGE, BCH, UNI, AAVE, FIL — strikingly, **the majors**. The net edge is earned on the alts (ADA, XRP,
LTC, SOL, RUNE, ICP, INJ, NEAR). This is a concrete, actionable finding: the book trades the majors actively for
little net reward.

---

## WS5 — Conditional performance + tail risk + distribution  *(Ilmanen + S2)*

### Conditional performance — `conditional_performance.py`
PRISM Sharpe by macro state (each bucket n≥25, none low-confidence):

| conditioning | best state (Sharpe) | worst state (Sharpe) |
|---|---|---|
| VIX tercile | high vol (1.08) | mid vol (0.79) |
| USD (DXY) week | up (1.13) | down (0.75) |
| recession prob | **high (1.64)** | low (0.40) |
| 10y real yield | falling (1.24) | rising (0.57) |
| own regime | **trending (1.66)** | stress (0.58) |

**Positive Sharpe in every macro environment** — the edge is not a single-regime artifact. It is *strongest* when
equity stress is elevated (high VIX, high recession probability, falling real yields), i.e. it tends to do best
exactly when a traditional book struggles — the diversification property an allocator wants (Ilmanen).

### Tail risk — `tail_risk.py`
Sortino **1.13** · Calmar **1.10** · Max DD **−18.5%** · Ulcer **0.055** · skew **+0.47** · excess kurtosis
**+2.4** · tail ratio **1.28** · CVaR-95 (weekly) **−5.8%**. Across **84 drawdown episodes**, mean depth −3.9%,
median −2.3%; the worst (−18.5%, May–Nov 2021) recovered in 85 days. **In BTC's 5 worst weeks, PRISM averaged
−2.6% vs BTC −25.1%** — shallow, largely uncorrelated losses in crashes (positive skew confirms the asymmetry).

### Return distribution / honest marks — `return_distribution.py`
- **Normality:** Jarque-Bera = 89.8, **p ≈ 0 → reject normality** (fat-tailed; reported, not assumed Gaussian).
- **Serial correlation (the stale-marks test):** lag-1 ACF −0.066, **lag-2 ACF −0.165** (negative). Ljung-Box
  rejects zero autocorrelation (p<0.01) — but the autocorrelation is **negative (mean-reverting)**, which
  **deflates** the naive Sharpe rather than inflating it. Durbin-Watson 2.09. **There is no positive-autocorrelation
  smoothing artifact** — the marks are honest (this *refines* the deck's "≈0 autocorrelation" claim: it is mildly
  negative, which is even safer). HAC t-stat 3.06 confirms significance after accounting for the dependence.

---

## Honest caveats
- **N=18 assets / 3 books** is small for cross-sectional covariance work: PCA deep eigenvalues, the Barra-style
  decomposition, and the cvxpy min-variance comparison are **directional/illustrative**, not precise. The
  time-series results (variance decomposition, conditional performance, tail risk) are on firmer footing.
- These are **descriptive diagnostics on one realized in-sample path** (n=330 weekly obs). Nothing here was tuned
  to maximize Sharpe. The unbiased estimate remains the live forward test.
- The residualization vol-reduction is small *because* the book is already factor-neutral — read it as
  confirmation of neutrality, not as a missed opportunity.
- Fama-French factors are fetched live (pandas_datareader); the Sunday-anchored alignment introduces minor
  edge-week mismatch handled by inner-join.

## Mapping to the curriculum
| Analysis | Source |
|---|---|
| OLS variance decomposition, residual diagnostics, honest-marks tests | S2 (OLS, "get to know your data"), Newey-West 1987, Jarque-Bera, Ljung-Box |
| PNL decomposition, win/loss, turnover, cost realism | S3 (evaluation) |
| PCA risk model, factor orthogonalization, mean-variance/cvxpy, diversification | S4 (risk + portfolio construction), Kritzman-Li 2010 |
| Cost-in-Sharpe "speed limit", IDM/FDM, diversification multipliers | Carver, *Systematic Trading* |
| Conditional performance across macro regimes, tail/drawdown, risk-premia framing | Ilmanen, *Expected Returns* |
