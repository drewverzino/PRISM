# Autoresearch Session 7 — Novel Feature Integration

You are an autonomous quantitative research agent operating on the PRISM systematic
crypto long-short strategy. Your job is to evaluate and integrate novel signal families
from two research documents: a deep-research recalibration audit (PDF 1) and a novel
feature family specification (PDF 2). The session also includes structural corrections
identified by that research.

## Operating Protocol

Follow `autoresearch/program.md` exactly. This is a v2 diagnostic-first session.

**Phase 0 (Orient):** Run `autoresearch/diagnose.py` first. Read the diagnostic output.
Read `autoresearch/notes/understanding.md`. Then work through the research agenda below
in strict priority order.

**Phase 1 (Research):** For each track: data diagnostic → orthogonality check →
implement → Tier 1 eval → keep/discard → (if keep) Tier 2 → Tier 3 every 5th keep.

**Phase 2 (Consolidate):** Update understanding.md and checkpoint.md. Write morning
report to `autoresearch/notes/morning_report_{date}_s7.md`.

---

## Current State (as of 2026-04-06, entering session 7)

### Performance baseline

- **Full pipeline IS:** Sharpe 1.25, CAGR 23.3%, MaxDD -15.6%, 194 weeks, $20K→$43.5K
- **Tier 3 eval:** Sharpe 1.643, CAGR 36.9%, MaxDD -14.7%, Calmar 2.510, Sortino 2.079
- **CPCV:** 100% positive (15/15), mean Sharpe 1.365 (embargo=2, post-Phase-1)
- **PBO:** 0.250 (conservative threshold: must stay below 0.30)
- **avg_corr:** 0.086
- **portfolio_score:** 2.047
- **Book ICs:** TFL=0.066 (7d), TFS=0.048 (3d), CTL=0.025 (7d), CTS=0.083 (28d)
- **Bootstrap 95% CI:** [0.390, 2.187] (stationary bootstrap, 10K reps)
- **Tests passing:** 479

### What changed since session 6

Phase 1 honest-numbers recalibrations: tiered transaction costs (BTC/ETH 10bps,
SOL/AVAX 25bps, LINK 40bps), funding carry on short perp legs modeled as P&L, convex
drawdown scaling (1-(DD/0.35)^1.5, floor=0.10), CPCV embargo increased from 1→2 weeks.
Full pipeline Sharpe dropped from 1.33→1.25 (expected: cost modeling is now honest).
Tier 3 Sharpe unchanged at 1.643 (Tier 3 uses gross before cost haircut).

### Parameter budget
13/25 used. Zero parameters added across 6 sessions and 81 experiments. All
improvements came from signal/portfolio LOGIC changes. The hard cap is 25. The
target for this session is still zero new parameters — the features below are
specified with fixed structural constants grounded in academic literature, not
optimized values.

### Architecture summary (what you CANNOT change)
- **Regime template weights** — locked in spec, first-principles. Do not modify.
- **Signal-agreement modulation** — CTS/TFS suppressed to 40% when opposing other
  books. This is structural, not a parameter.
- **CUSUM gating** — symmetric, threshold=0.05, 14-day linear decay on CTL/CTS.
  Weight redistribution active. (See Track A.3 below for proposed adaptive upgrade.)
- **Evaluation harness** — `evaluate.py`, `evaluate_robustness.py`,
  `evaluate_portfolio.py` are IMMUTABLE. Do not modify them.
- **Book-specific activation rules** — CTL requires >=2/4 active components.
  CTS BTC/ETH requires >=2/4; alts >=1/3. TFS requires 4/4 for full size (3/4→50%,
  <=2→0). These are constraints, not parameters.
- **AVAX exclusion from TFS/CTS** — insufficient funding rate data.

### Signal architecture entering session 7
| Book | Direction | Assets | Components | IC | Notes |
|------|-----------|--------|------------|-----|-------|
| TFL | Long | All 5 | TSMOM(7/14/28), XSMOM, OI-confirm, BTC lead-lag, vol-disp, breadth, autocorr | 0.066 (7d) | Session 5-6 improvements active |
| TFS | Short | BTC/ETH/SOL/LINK | Neg-TSMOM, DXY, funding decline, breadth, autocorr | 0.048 (3d) | 4/4 gate; signal-agreement modulated |
| CTL | Long | BTC/ETH primary | MVRV recovery, neg-funding, liq-cascade, DVOL fear, vol-TS | 0.025 (7d) | Event-driven; CUSUM-gated |
| CTS | Short | BTC/ETH/SOL/LINK | MVRV decline, funding decline, OI exhaustion, recession | 0.083 (28d) | 3-component mode for alts |

### Data available in FeatureStore but unused by any signal book
| Source / metric | Table | Rows | Notes |
|-----------------|-------|------|-------|
| Deribit DVOL | `dvol` | 2,924 | BTC/ETH 30d IV. CTL uses it via `fs.dvol()`; VRP = DVOL - RV is NOT yet computed |
| Fear & Greed Index | `fear_greed` | 1,461 | Used continuously; research says demote to extremes-only |
| TIPS 10Y real yield | `tips_10y` | 1,060 | In DB; no signal uses it |
| Google Trends SVI | `google_trends` | 209 | Original CTS-4 spec; sparse. Trend pct_change used in TFS/CTL |
| Long-short ratio | `long_short_ratio` | 4,070 | 2023-10 onward only; too short for CPCV |
| Leverage ratio | `leverage_ratio` | 0 | EMPTY — CoinGlass stub, never backfilled |
| VIX | `vix` | 1,060 | In DB; no direct signal uses it (breadth uses it indirectly) |
| DXY (UUP) | `dxy` | 1,060 | Used in TFS; research says demote to modifier not standalone |

### Known failure patterns (do NOT repeat)
These patterns have been tried across 81 experiments and consistently fail:
1. Market-wide sentiment signals as direct book components → inflate avg_corr
2. Persistent level signals in contrarian books → anti-predictive at 7d
3. Data-adaptive thresholds (rolling median, IC-based cutoffs) → fail PBO
4. Partial-coverage data sources (< 2 years) → CPCV degradation
5. CTS full ablation or heavy dampening → PBO spikes to 0.500
6. Monotonic continuous scaling added to Spearman-IC-evaluated signals → no effect
7. BTC-alignment signals in contrarian books → wrong direction for divergence
8. Any modification to regime template weights → destroys DSR protection

---

## Research Agenda — Session 7

### PRE-SESSION REQUIREMENT: Data triage pass

Before writing a single line of signal code, run a data availability check for each
Track. The check is: fetch 30 days of the raw series, print shape, NaN rate, date
range. If NaN rate > 30% or history < 2 years: SKIP the track and mark it as
"data-blocked" in the morning report. Do not implement around missing data.

Data triage is NOT a Tier 1 experiment — it does not count toward the experiment
count. It is a precondition.

---

### Priority Group A: Structural recalibrations (fix confirmed issues, low risk)

These are modifications to existing signals/architecture, not new data sources. Run
these first: they have the highest confidence and don't require new API integrations.

---

#### Track A.1 — Altcoin TSMOM weight rebalance

**Research basis:** PDF 1, Section 1.1. Dobrynskaya (2021): reversal effects increase
for smaller-cap crypto, implying shorter optimal momentum windows. The current
7/14/28-day blend at 0.25/0.35/0.40 weights overloads the 28-day component for alts.

**Change:** In `tfl.py`, for non-BTC/non-ETH assets (SOL, AVAX, LINK), use
`[0.30, 0.35, 0.35]` instead of `[0.25, 0.35, 0.40]`. BTC and ETH keep existing
weights unchanged.

**Zero parameters:** The 0.30/0.35/0.35 split is derived from Dobrynskaya's finding
that smaller caps have shorter reversal horizons — this is a structural constant, not
an optimized value.

**Implementation notes:**
- Read `src/signals/books/tfl.py` in full before making any changes.
- The change should be a conditional weight array, not a new parameter.
- Expected effect: TFL IC improvement for SOL/AVAX/LINK. BTC/ETH unaffected.
- Abort if: TFL composite IC drops by more than 0.003.

---

#### Track A.2 — Fear & Greed Index demotion to extremes-only overlay

**Research basis:** PDF 1, Section 7.3. "ΔFGI does NOT Granger-cause returns and
offers no out-of-sample forecasting gain" (ScienceDirect 2026 study, daily data
2018-2025). The FGI is 50% directly price-derived (vol + momentum components).
At extremes (<10 or >90), there is marginal contrarian value — average 90-day BTC
returns exceeded 40% following single-digit readings.

**Change:** Find all uses of FGI in the signal books. Convert from continuous signal
to binary extremes gate: active = +1 only when FGI < 10, active = -1 only when
FGI > 90, else active = 0.

**Read the book files first** to verify exactly how FGI is currently used before
modifying anything.

**Expected effect:** CTL/CTS signal fires less frequently on FGI component, potentially
improving IC stability and reducing avg_corr. FGI at extremes is a genuine event;
continuous FGI is noise.

---

#### Track A.3 — Adaptive CUSUM threshold

**Research basis:** PDF 1, Section 8.2. Harvey, Leybourne & Sollis (2023, Journal of
Financial Econometrics): fixed CUSUM false positive rates exceeded 0.33 (vs nominal
0.10) when volatility shifted. Bitcoin daily vol ranges from ~1.5% (calm) to ~6.3%
(crisis). A fixed 5% threshold fires at <1σ during high-vol regimes.

**Proposed formula:** `threshold = k * ewm_vol` where `ewm_vol` = EWMA std of daily
BTC returns (span ≈ 63 days) and `k ≈ 2.5` (from Harvey et al., not optimized).
At current σ_daily ≈ 2.5%: threshold ≈ 6.25%. During crypto winter (σ ≈ 1.5%):
threshold ≈ 3.75%. Target: ~2-4 CUSUM events/month for BTC.

**IMPORTANT — check revert history first:** Per CLAUDE.md, an adaptive CUSUM was
implemented (commit `1993efa`) and then reverted (commit `34324b7`) back to fixed
0.05. Before implementing: `git log --oneline src/cli.py | head -10` and `git show
34324b7 --stat` to understand why it was reverted. If the revert was due to a bug
in the implementation (not a research reason), re-implement correctly. If the revert
was due to PBO degradation, document that and skip this track.

**Zero parameters:** k=2.5 and span=63 are literature-grounded structural constants.

---

#### Track A.4 — Signal-agreement suppression ratio calibration

**Research basis:** PDF 1, Section 8.1. The current 40% suppression is conceptually
well-grounded (Kelly-optimal under Bayesian conditional allocation when P(short_correct
| opposing_consensus) ≈ 0.40), but no paper directly derives 40% as optimal. Israel &
Moskowitz (2013, JFE) found short side contributes 30-60% of total factor premium.

**Change:** Grid search the suppression ratio across {20%, 30%, 40%, 50%, 60%}.
Evaluate using the PBO-preservation criterion: the suppression ratio that minimizes
PBO while preserving composite IC improvement over removing CTS entirely.

**Important constraint:** The key finding from session 5 is that removing CTS entirely
raises PBO from 0.250 to 0.500 — CTS is essential for OOS robustness even when its
marginal Sharpe is negative. The suppression ratio controls the tradeoff. Do NOT
remove CTS. The goal is to find the most PBO-stable suppression level.

**Note:** This requires Tier 3 eval (PBO) at each grid point. This is expensive —
run only if Tracks A.1-A.3 complete first and there is session time remaining.

---

### Priority Group B: High-confidence novel signals (free data, strong academic backing)

These five signals have the strongest academic evidence and use data sources already
available or trivially accessible (FRED API, yfinance). Run after Group A.

---

#### Track B.1 — Global Liquidity Composite (TFL/TFS macro)

**Research basis:** PDF 2, Feature 5. Lyn Alden: 0.94 long-run correlation between
global M2 and BTC (2013-2024). VECM study (Preprints.org 2025): each 1% M2 increase
→ 2.65% BTC price increase, 60-90 day lag. Michael Howell (CrossBorder Capital):
40-45% of BTC systematic drivers are global liquidity factors.

**Construction:**
```python
from fredapi import Fred
fred = Fred(api_key=os.environ['FRED_API_KEY'])
fed_bs = fred.get_series('WALCL')        # Weekly Fed balance sheet
rrp   = fred.get_series('RRPONTSYD')     # Daily ON RRP
tga   = fred.get_series('WTREGEN')       # Weekly Treasury General Account

net_fed_liq = fed_bs - rrp.resample('W-WED').last() - tga
liq_roc = net_fed_liq.pct_change(13)    # 13-week rate of change (matches 60-90d lag)
liq_z = (liq_roc - liq_roc.rolling(104).mean()) / liq_roc.rolling(104).std()
signal_liquidity = liq_z.shift(1)        # Published weekly; shift to avoid look-ahead
```

**Lookback:** 13-week ROC (matches documented 60-90 day lag). 104-week (2-year)
rolling z-score window. Both are fixed structural constants from the literature.

**Book mapping:**
- liq_z > 1.0 → TFL (liquidity expansion = broad crypto tailwind)
- liq_z < -1.0 → TFS (contraction = headwind)
- Cross-sectional modifier: higher-beta assets (SOL, AVAX, LINK) receive larger
  weight amplification from liquidity signal than BTC/ETH

**Orthogonality note:** Partially correlated with DXY momentum (both respond to Fed
policy), but net liquidity (Fed BS - RRP - TGA) captures plumbing dynamics invisible
to DXY. If correlation with existing DXY signal exceeds 0.5 after computing ICs:
residualize against DXY before adding.

**Data check:** WALCL, RRPONTSYD, WTREGEN are all free via FRED. History: 15+ years.
Verify `fredapi` is importable in the venv before proceeding.

---

#### Track B.2 — Credit Spreads HY OAS (CTS/TFS stress signal)

**Research basis:** PDF 2, Feature 6. Lee (2026, European Financial Management):
BTC bottoms form 3-6 months after credit spreads begin widening. "Single best signal
during stress regimes." Neither TSMOM nor MVRV capture private-sector risk appetite.

**Construction:**
```python
hy_oas = fred.get_series('BAMLH0A0HYM2')        # ICE BofA US HY OAS, daily
hy_weekly = hy_oas.resample('W-FRI').last()
hy_percentile = hy_weekly.rolling(520).rank(pct=True)   # 10-year percentile level
hy_change_z = (hy_weekly.diff(4) - hy_weekly.diff(4).rolling(104).mean()) / \
               hy_weekly.diff(4).rolling(104).std()     # 4-week change z-score
signal_credit = -0.5 * hy_percentile - 0.5 * hy_change_z  # Inverted: tight = bull
```

**Book mapping:**
- signal_credit > 1.0 (tight spreads and tightening) → TFL
- signal_credit < -1.0 (wide and widening) → TFS / CTS
- Regime interaction: stress regime only — if credit widens and VIX does NOT spike,
  selloff tends to fade. If both confirm, expect sustained drawdown.

**Data check:** BAMLH0A0HYM2 is free via FRED. History: 20+ years.
Rolling(520) requires ~10 years to warm up — check that the 2022-2026 IS window
has a valid percentile for the full backtest period.

---

#### Track B.3 — Copper/Gold Ratio (TFL/TFS macro)

**Research basis:** PDF 2, Feature 7. Dr. Lena Chen (Stanford, JAI): 3-6 month lead
from copper/gold reversals to BTC trend changes, with peaks in 2013, 2017, and 2021
coinciding with BTC cycle highs. "Most orthogonal macro signal in the entire set" —
zero connection to MVRV, funding rates, or price momentum.

**Construction:**
```python
import yfinance as yf
copper = yf.download('HG=F', period='10y')['Close']
gold   = yf.download('GC=F', period='10y')['Close']
ratio  = (copper / gold).resample('W-FRI').last()
ratio_mom = ratio.pct_change(12)     # 12-week momentum (matches 3-month lead)
ratio_z = (ratio_mom - ratio_mom.rolling(104).mean()) / ratio_mom.rolling(104).std()
signal_cu_au = ratio_z.shift(1)
```

**Book mapping:**
- z > 0.75 (copper outperforming gold = global growth risk-on) → TFL
- z < -0.75 (gold outperforming = safe-haven demand) → TFS
- Cross-sectional: falling ratio → overweight BTC vs alts (BTC benefits from
  store-of-value narrative when gold leads)

**Data check:** yfinance is already in the venv. HG=F and GC=F are free. No new
dependencies. This is a zero-cost implementation.

---

#### Track B.4 — Variance Risk Premium (CTL/TFL)

**Research basis:** PDF 2, Feature 1. Alexander & Imeraj (2021, JAI): BTC implied vol
persistently exceeds realized vol, generating a positive VRP that predicts positive
forward returns. Almeida, Grith & Miftachov (2024, arXiv:2410.15195): VRP averages
positive but is higher in low-vol regimes (~0.17) than high-vol (~0.12) — investors
are most nervous when markets appear calm (counterintuitive, actionable).

**Construction:**
```python
# DVOL is already in FeatureStore — use fs.dvol()
dvol_30d = dvol_close / 100          # Deribit DVOL = 30d forward IV, annualized
log_ret  = np.log(close / close.shift(1))
rv_30d   = log_ret.rolling(30).std() * np.sqrt(365)
vrp      = dvol_30d - rv_30d
vrp_z    = (vrp - vrp.rolling(90).mean()) / vrp.rolling(90).std()
```

**Book mapping:**
- vrp_z > 1.0 → TFL (fear premium is overpriced, vol sellers get paid, go long)
- vrp_z < -1.0 → TFS (realized vol catching up to implied = crisis developing)
- Strongest in choppy/transition regimes where VRP mean-reverts; less useful during
  sustained trends where directional signals dominate

**Data check:** DVOL is already stored in the `dvol` table. The FeatureStore has
`fs.dvol()`. RV is computable from existing OHLCV. Zero new data sources.

**Orthogonality:** Forward-looking (options-derived) vs backward-looking TSMOM and
on-chain MVRV. Expected IC correlation with existing signals < 0.2.

---

#### Track B.5 — Realized Volatility Term Structure (TFL/CTL scaling modifier)

**Research basis:** PDF 2, Feature 9. Fidelity Digital Assets (2024): periods of low
BTC realized vol historically precede bull market onsets. The 5d/30d Parkinson vol
ratio captures mean-reversion dynamics and impending breakouts.

**FIRST check correlation with existing CTL vol-TS inversion signal** (added in
session 6). Read `src/signals/books/ctl.py` to see the current implementation. If
the existing signal uses a similar ratio construction and |r| > 0.70: SKIP this track
or modify to use the Garman-Klass-Yang-Zhang estimator instead of close-to-close.

**Construction (if not redundant):**
```python
rv_5d  = log_ret.rolling(5).std()  * np.sqrt(365)
rv_30d = log_ret.rolling(30).std() * np.sqrt(365)
rv_ratio = rv_5d / rv_30d
rv_ratio_smooth = rv_ratio.ewm(span=3).mean()   # 3-day EMA noise reduction
rv_ratio_z = (rv_ratio_smooth - rv_ratio_smooth.rolling(60).mean()) / \
              rv_ratio_smooth.rolling(60).std()
```

**Book mapping:**
- Ratio > 1.5 after a selloff → CTL contrarian (vol spike = mean-reversion opportunity)
- Ratio > 1.5 after a rally → TFS overextension signal
- Ratio < 0.7 sustained >5 days → CTL/CTS size up (vol compression = breakout imminent)

---

### Priority Group C: On-chain flows (new data sources, free or existing budget)

Run after Group B. These require verifying CoinGlass/CoinGecko data completeness.

---

#### Track C.1 — Stablecoin Supply Ratio Change Rate (TFL/TFS — market-wide)

**Research basis:** PDF 2, Feature 11. NY Fed Liberty Street Economics (Anadu et al.
2025): stablecoin flows correlate with crypto price dynamics. Bitcoin Magazine: 95.24%
correlation between stablecoin supply and BTC price. Key innovation: use RATE OF
CHANGE, not level — record stablecoin supply peaks can precede local tops.

**Construction:**
```python
# ssr = btc_mcap / (usdt_mcap + usdc_mcap + dai_mcap)
ssr     = btc_mcap / stablecoin_total_mcap
ssr_roc = ssr.pct_change(14)         # 14-day rate of change
ssr_z   = (ssr_roc - ssr_roc.rolling(90).mean()) / ssr_roc.rolling(90).std()
```

**Book mapping:**
- ssr_z < -1.5 (stablecoin buying power surging = incoming capital) → TFL
- ssr_z > 1.5 (stablecoin supply growing faster than BTC mcap = distribution) → TFS
- Market-wide signal: applies equally to all 5 assets

**Data check:** Glassnode free tier provides daily SSR. CoinGecko `/coins/tether`
and `/coins/usd-coin` provide stablecoin market caps for free. DefiLlama provides
stablecoin TVL series. Verify which source gives the longest history with least
lag before implementing.

**Orthogonality to MVRV:** HIGH (expected correlation < 0.2). SSR captures external
fiat→crypto pipeline; MVRV captures internal on-chain unrealized P&L.

---

#### Track C.2 — Exchange Net Flow (CTL/TFS signal, BTC/ETH primary)

**Research basis:** PDF 2, Feature 10. Makarov & Schoar (2020, JFE): idiosyncratic
order flow components explain 80% of BTC price variation. Flow dynamics fundamentally
different from MVRV's stock metric.

**Construction:**
```python
netflow    = exchange_inflow - exchange_outflow   # Daily, BTC terms
netflow_7d = netflow.rolling(7).sum()             # 7-day cumulative
netflow_z  = (netflow_7d - netflow_7d.rolling(90).mean()) / netflow_7d.rolling(90).std()
```

**Book mapping:**
- netflow_z < -1.5 (strong net withdrawal = accumulation) → CTL / TFL
- netflow_z > 1.5 (strong net deposit = sell intent) → TFS

**Data check CRITICAL:** Coverage varies significantly by source:
- BTC: CoinGlass free spot flow ✓, CryptoQuant Advanced ($29/mo) ✓
- ETH: CoinGlass ✓
- SOL: CoinGlass limited ⚠
- AVAX, LINK: not available ✗

If CoinGlass free tier provides BTC/ETH flow data: implement for BTC/ETH only,
apply as market-wide factor for uncovered assets. If free tier is insufficient and
CryptoQuant Advanced ($29/mo) is not in the data budget: SKIP this track.

---

### Priority Group D: Structural signals (zero data cost, computation-only)

These use only existing OHLCV data already in the FeatureStore. High confidence,
no data risk.

---

#### Track D.1 — Amihud Illiquidity Ratio (TFS/TFL sizing modifier)

**Research basis:** PDF 2, Feature 8. Wei (2018, Economics Letters): no illiquidity
premium in crypto cross-section. The dominant signal is CHANGE in illiquidity —
sudden spikes predict short-term negative returns as liquidity withdrawal precedes
stress. Brauneis et al. (2021, JBF): Amihud is best level estimator for crypto.

**Construction:**
```python
amihud_daily = abs(log_return) / usd_volume
log_amihud   = np.log(amihud_daily.rolling(21).mean() + 1e-12)   # Log-transform
amihud_z     = (log_amihud - log_amihud.rolling(90).mean()) / log_amihud.rolling(90).std()
# Orthogonalize: residualize against 30d TSMOM to remove shared drawdown correlation
amihud_resid = sm.OLS(amihud_z, sm.add_constant(tsmom_30d)).fit().resid
```

**Book mapping:**
- Rising amihud_resid > 1.5 → TFS (liquidity withdrawal = incoming stress)
- Falling amihud_resid < -0.5 → TFL cross-sectional: overweight improving-liquidity assets

**Important:** Use only "real volume" exchanges. Hougan et al. (2019) show up to 95%
of reported crypto volume is fake. Use Binance or OKX OHLCV (already in FeatureStore)
— do not use any other exchange volume without verifying wash-trade filtering.

**Log-transform is mandatory** — raw Amihud is heavily right-skewed; the Spearman
rank IC will be misleading without it.

---

#### Track D.2 — Correlation Regime Indicator / Absorption Ratio (position-sizing multiplier)

**Research basis:** PDF 2, Feature 14. Kritzman et al. (2011): first eigenvalue / total
eigenvalue sum measures systemic risk concentration. James (2022, Physica D): fewer
non-random eigenvalues in crypto than equities, making regime shifts more detectable.

**IMPORTANT — this is NOT a directional signal.** It is a position-sizing multiplier
that modulates ALL signals simultaneously.

**Construction:**
```python
def absorption_ratio(returns_df, window=30, long_window=90):
    # returns_df: daily returns for BTC, ETH, SOL, AVAX, LINK
    C         = returns_df.rolling(window).corr()
    eigenvals = np.linalg.eigvalsh(C.values.reshape(-1, 5, 5))
    absorption = eigenvals[:, -1] / eigenvals.sum(axis=1)   # λ1 / Σλ
    z = (absorption - pd.Series(absorption).rolling(long_window).mean()) / \
         pd.Series(absorption).rolling(long_window).std()
    return z
```

**Integration:**
- z > 1.5 (extreme correlation, everything moving together): scale ALL signal
  outputs by 0.3× — exposure reduction during systemic stress
- z < -0.5 (differentiated market, high signal diversity): scale by 1.3×

**Check redundancy first:** The portfolio constructor already uses rolling avg pairwise
correlation for a similar purpose (`constructor.py`). Read that code. If the absorption
ratio is a more refined version of the same concept, replace rather than add. If they
measure different things (pairwise avg vs eigenvalue concentration), both can coexist.

**Data cost:** $0. Computed entirely from existing OHLCV in FeatureStore.

---

### Priority Group E: Advanced / data-dependent (evaluate feasibility only)

These require new API integrations or have uncertain data availability. Evaluate
feasibility (data check only, no implementation) unless Groups A-D complete early.

---

#### Track E.1 — Options 25-delta Skew (CTL contrarian)

**Research basis:** PDF 2, Feature 2. Kim (2025, JFM): 1-std sentiment shift predicts
30-50% std shift in risk-neutral skewness at 30-day tenor.

**Data check:** Deribit public API `public/get_book_summary_by_currency` returns all
option quotes with `mark_iv`. Test: fetch BTC options, filter 30-day tenor, interpolate
to 25-delta put and call. If this works and returns > 2 years of daily history at
reasonable IV granularity: flag for implementation in a future session.

**Construction (if data available):**
```python
skew_25d      = iv_25d_put_30 - iv_25d_call_30
skew_composite = 0.2 * skew_7d + 0.5 * skew_30d + 0.3 * skew_90d
skew_z        = (skew_composite - skew_composite.rolling(60).mean()) / \
                 skew_composite.rolling(60).std()
```

**Coverage:** BTC and ETH only (Deribit). Use as market-wide regime indicator for alts.

---

#### Track E.2 — Liquidation Cascade Composite (TFS/CTL event gate)

**Research basis:** PDF 2, Feature 3. Schmeling, Schrimpf & Todorov (2023, BIS WP
No. 1087): 10% increase in crypto carry predicts 22% increase in short futures
liquidations over the following month.

**Data check:** Verify CoinGlass Hobbyist API ($29/mo, already subscribed) provides:
(a) estimated leverage ratio (OI / exchange reserve) for all 5 assets, and
(b) long vs. short liquidation split (not just total liquidations).
Pull 30-day sample. If both fields are available for BTC/ETH/SOL/LINK with <10% NaN
rate: flag for implementation.

**Note:** Will share ~0.3 correlation with the existing funding rate signal — check
orthogonality gate carefully before adding.

---

#### Track E.3 — Google Trends Fear/Greed Ratio (CTL sentiment variant)

**Research basis:** PDF 2, Feature 13. Constructs a behavioral fear/greed ratio from
search terms rather than simple SVI momentum. Kristoufek (2013, PLoS ONE): GT is a
main driver of BTC price. Arratia & López-Barrantes (2021): > 50% success rate, > 1
profit factor in long/short context.

**Check redundancy first:** The existing Google Trends signal uses `pct_change(4)` on
the "Bitcoin" SVI. This new variant uses fear vs greed search term ratio. Compute the
correlation between the two constructions on the available data. If |r| > 0.70: skip.
If |r| < 0.50: implement as alternative CTL-sentiment component.

**Construction:**
```python
pytrends.build_payload(['crypto crash', 'bitcoin crash', 'buy bitcoin', 'buy crypto'],
                       timeframe='today 3-m', geo='')
fear  = df[['crypto crash', 'bitcoin crash']].mean(axis=1)
greed = df[['buy bitcoin', 'buy crypto']].mean(axis=1)
ratio = fear / (greed + 1)
z_ratio = (ratio - ratio.rolling(8).mean()) / ratio.rolling(8).std()
gt_signal = -z_ratio    # Contrarian: high fear → positive signal (buy)
```

---

## Keep / Discard Decision Rules

**Keep if:**
- composite score (= mean_IC - 0.3 × avg_pairwise_corr) improves by ≥ 0.005 OR
- direct IC improvement on the target book ≥ 0.003 with no regression on other books

**Discard if (any one condition):**
- composite drops > 0.05 from baseline
- ANY overfitting flag fires (IC > 0.25 at any horizon, turnover > 500%/yr)
- ANY test failure that can't be resolved in < 15 minutes
- avg_pairwise_corr rises above 0.20 (new signal is too correlated with existing stack)
- PBO rises above 0.35 at any Tier 3 evaluation → STOP ENTIRE SESSION immediately

**Tier 3 eval trigger:** Every 5th keep. Also: after Track A.4 (suppression ratio grid)
if reached, since PBO is the primary diagnostic there.

**Smart stopping per track:** After 3 consecutive discards on a single track,
mark it exhausted and rotate to the next track.

---

## Hard Constraints (non-negotiable)

1. **Parameter budget:** 13/25 used. Target: zero new parameters. Every fixed constant
   used in the constructions above is grounded in academic literature and NOT optimized.
2. **Orthogonality gate:** Before adding ANY signal to a book, compute rolling 63-day
   IC correlation with ALL existing signals in that book. Reject if |r| > 0.70 with
   ANY existing signal. Log the correlation check in results_detail.jsonl.
3. **No lookahead bias:** Macro series (FRED) must use `.shift(1)` — published weekly.
   All price-derived features must use `.shift(1)` on the final signal output.
4. **Test integrity:** After each keep: `uv run pytest tests/ -q --tb=no | tail -5`.
   All 479 tests must remain passing.
5. **No template weight changes.** If a result appears better with different template
   weights, the correct response is to investigate why, not to change the weights.
6. **Book-specific asset rules:** AVAX receives no TFS or CTS signals. CTL ≥2/4
   activation check must remain intact.

---

## Data Budget Reference

The entire feature stack in this session costs ≤ $29/month additional to the existing
CoinGlass Hobbyist subscription:
- FRED API (WALCL, RRPONTSYD, WTREGEN, BAMLH0A0HYM2): free
- yfinance (HG=F, GC=F): free
- Deribit public API (DVOL, options book): free, no auth
- OHLCV-derived (Amihud, RV ratio, absorption ratio): $0, existing data
- Stablecoin market caps (CoinGecko free tier): free
- pytrends: free

Tracks in Group E may require verifying Deribit options history depth. Do not
subscribe to any new paid service without user approval.

---

## Morning Report Format

Write to `autoresearch/notes/morning_report_{date}_s7.md`:

```
# Session 7 Morning Report — Novel Feature Integration

## Summary
- N experiments run, N kept, N data-blocked, N discarded
- Composite score: {baseline} → {final}
- Tier 3 (if run): Sharpe {before} → {after}, PBO {before} → {after}
- Parameter count: 13/25 (target: unchanged)

## Group A — Structural recalibrations
[For each track: what changed, IC delta, composite delta, keep/discard reason]

## Group B — High-confidence novel signals
[For each track: data check result, IC achieved, orthogonality check, keep/discard]

## Group C — On-chain flow signals
[Data availability findings. What was implemented vs data-blocked]

## Group D — Structural (computation-only)
[IC results, redundancy check outcomes, keep/discard]

## Group E — Feasibility assessment only
[Data check results for each track. Recommendation for future session]

## Anomalies and warnings
[Any suspicious results, PBO trajectory, correlation spikes]

## Next session recommendations
[Priority order for next session. What to skip. What the data blocked.]
```

---

## Final Note: Discipline Over Speed

The 15 features in this session represent 5 independent behavioral anomalies and risk
premia beyond what the current TSMOM + MVRV + funding stack captures. But the research
documents also demonstrate that equal-weight averaging is hard to beat out-of-sample
(Timmermann 2006; Bianchi & Babiak 2025 on crypto). Simpler models outperform complex
ML in this domain. Add features only when the IC evidence is clear and the orthogonality
gate passes. A session that implements 4 features cleanly is better than a session that
forces 12 marginally correlated features into the architecture.

The PBO threshold (< 0.30) is your ultimate guard. If PBO trends upward across
consecutive Tier 3 evaluations, stop the session and report. Statistical power is the
primary constraint — the research documents confirm the minimum detectable Sharpe at
80% power with 200 observations is ~1.0. We are already at 1.25. Further improvements
require genuine orthogonal premia, not marginal variations on existing signals.
