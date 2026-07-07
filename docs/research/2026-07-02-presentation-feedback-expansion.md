# Presentation feedback expansion — independent bets, dollar bars, Avellaneda-Lee (2026-07-02)

**Context.** After the quant-PM presentation, we received three pieces of feedback:

1. "Look at BTC with other pairs — more independent bets"
2. "Look at volume/dollar bars to build our time series on"
3. "Avellaneda and Lee, part 3"

This memo expands each item with (a) empirical diagnostics run on our actual data
(`data/prism.db` daily closes; `data/lake/spot_klines_5m` Binance 5m klines), (b) a
verified read of the primary literature, and (c) an inventory of adjacent prior PRISM
experiments so we don't retread nulls. Everything below is **gross-of-cost descriptive
diagnostics, not backtests**, unless stated otherwise. All rolling estimates causal
(fit through t−1). Analysis scripts live in the session scratchpad, not the repo.

---

## TL;DR

**The three comments are one program, not three ideas.** All three appear in
Avellaneda & Lee (2010, *Quantitative Finance* 10(7):761–782) itself: hundreds of
near-independent residual bets is the paper's core premise; "part 3" is Sections 3–4
(the factor-decomposition → OU-residual → s-score signal engine — the intro says
verbatim "In sections 3 and 4, we construct the trading signals"); and volume/dollar
bars is Section 6, the "trading-time" modification that revived their decayed ETF book
(Sharpe 0.6 → 1.51, 2003–07). The PM is pointing at: *build an A&L-style residual
mean-reversion sleeve on crypto, in volume time, as a source of bets orthogonal to your
directional books.*

**Verdicts after running the diagnostics:**

| Feedback item | Diagnosis | Prescription | Verdict |
|---|---|---|---|
| (1) More independent bets | ✅ **Confirmed, and it's the binding constraint** — 18 assets ≈ 2.2–2.6 effective bets; FLAM ceiling at honest breadth ≈ 0.58, matching our honest IS Sharpe 0.38–0.50 almost exactly | Hedged/residual bet construction lifts ENB 2.6 → ~7 (BTC hedge), but only pays if IC survives residualization — untested, and 3 of 4 internal priors point against | **MODERATE** — highest-EV of the three; one cheap decisive test |
| (3) A&L OU residual reversion | The signal half of the same program | Causal s-score IC on BTC-hedged residuals ≈ **0** (t=0.06, n=33.7k pooled); tercile L/S loses **gross** in all 6 years; the "5-day half-life everywhere" diagnostic is a construction artifact reproduced exactly by iid noise | **CLOSED** (addendum §3b.4): the pre-registered closing ablation ran same-day — eq.18 centering, eq.20 volume-time, combos, Binance closes, per liquidity tier — all pooled IC ≤ 0.012, \|t\| ≤ 1.0. Criterion fired |
| (2) Volume/dollar bars | Statistics replicate on our data (BTC kurtosis 39→20) | No transmission channel to weekly PnL; both plausible insertion layers (vol estimation, HMM inputs) already proven all-null in the 2026-06 vol/regime program | **LOW-EV — confirmed on the illiquid tier the PM actually meant** (addendum §3b): improvement is uniform across tiers, not illiquidity-scaled; the real Tier-I pathology is stale prints, which dollar bars can't fix |

**The single most valuable output:** the breadth numbers falsify the deck's slide-6
claim ("≈936 near-independent weekly decisions", FLAM ceiling ≈1.5). Honest numbers:
ENB 2.6 → ~135 effective bets/yr → ceiling ≈ 0.58 — **which is where our realized
Sharpe actually sits.** That coherence is a *better* pitch than the falsified claim:
the system extracts roughly what its true breadth allows; the axis for improvement is
breadth, exactly as the PMs said. We should volunteer this correction before it is
extracted from us.

---

## 1. Item 1 — "More independent bets": the diagnosis is right

### 1.1 How few bets we actually have

18-asset universe, daily simple returns, 2021-01 → 2026-06-26 (common sample from
2021-05-10, ICP listing; n=1,873 daily / 267 weekly). ENB = (Σλ)²/Σλ² on
correlation-matrix eigenvalues (participation ratio).

| Panel | avg pairwise ρ | PC1 share | ENB |
|---|---|---|---|
| Daily, common sample | 0.641 | 66.3% | **2.23** |
| Weekly (W-FRI, our decision clock) | 0.580 | 60.8% | **2.62** |

Every alt except DOGE has daily ρ(BTC) ≥ 0.58; ETH is 0.81. The eigenvalue spectrum is
one giant factor and a flat tail (PC2 = 3.8%) — no sector structure to exploit.
**18 tickers ≈ 2.5 independent bets.** The deck's "936 near-independent weekly
decisions" (18×52) is off by roughly a factor of 7 on the independence dimension.

Per-year, it gets worse when it matters: raw ENB bottoms at **1.86 in 2022** (the bear)
and sits at **1.89–1.93 in 2025/2026H1**. Correlation rises in stress and has been
rising recently — consistent with (though not shown to explain) the 2026-H1 live
failure.

### 1.2 The coherence check (new, load-bearing)

Fundamental Law with honest inputs: IR ≈ IC·√(ENB×52) = 0.05·√(2.62×52) ≈ **0.58**.
Our honest IS Sharpe is 0.38–0.50. The system is already *at* its breadth-limited
ceiling — signal-quality work can't raise the ceiling; only breadth can. This
simultaneously (a) validates the PM diagnosis, (b) explains why every signal/ML/vol
lever of the last month came back null, and (c) replaces the falsified slide-6 story
with a defensible one.

### 1.3 What hedging buys — and the catch

Causal BTC hedge (rolling 90d β through t−1) on the 17 alts, BTC kept as its own bet:

| Construction | avg pairwise ρ (resid) | ENB weekly | Grinold IR multiplier |
|---|---|---|---|
| Raw (today) | 0.580 | 2.62 | 1.00× |
| BTC-hedged residuals | 0.255 | **6.99** | **1.63×** |
| PC1-eigenportfolio-hedged | −0.052 | 12.73 | 2.20× |

At IC=0.03: IR 0.35 → 0.57 (BTC hedge) → 0.77 (PC1 hedge). Sounds decisive. Four
caveats make it an **upper bound, not a forecast**:

1. **Assumes IC survives residualization.** Untested for the books, and the internal
   record leans against: the causal β-hedge *overlay* (Pass 3) reduced Sharpe 1.00→0.86
   and worsened stress-regime Sharpe −0.48→−1.94; factor-neutral pooled ML zeroed the
   matched IC (−0.003, "the signal WAS the tilt"); BTC-beta-stripped TSMOM was reverted
   (CPCV −0.015, "BTC momentum IS the TFL signal"). The one supportive datapoint:
   Pass 2 found the books' cross-sectional IC roughly unchanged against residualized
   returns (tf −0.001→−0.003, ct +0.029→+0.032, fc +0.016→+0.016) — but that was
   in-sample with full-sample betas. **Nobody has explained why construction-level
   hedging would succeed where the Pass-3 overlay failed — this is the first question
   a PM will ask.**
2. **Hedged breadth is shrinking:** BTC-hedged ENB ~7 in 2021/2023 → **4.4–4.7 in
   2025/2026H1**. Forward-looking multiplier is nearer 1.3× than 1.63×.
3. **Costs double:** every bet becomes two legs (alt + BTC-perp hedge), ~30–60 bps
   round-trip per position cycle, plus a funding-carry term on the persistent hedge leg
   that nobody has quantified (data exists in `data/lake/perp_funding` — this gates the
   whole direction and is a few hours of work).
4. The PC1-hedge ENB of 12.7–15 is partly mechanical (residual avg ρ −0.052 sits near
   the −1/17 floor forced by factor removal), has no per-year breakdown, and the hedge
   instrument is an untradeable 18-leg basket. Treat the BTC-hedge numbers as the
   realistic case. Note also ENB definitions disagree (participation ratio ≈7 vs
   equal-correlation N_eff ≈2.9 for the same construction) — the honest multiplier
   range is wide.

### 1.4 Prior art check

A BTC-numeraire cross-rate book was **never built** — all books compute on USD closes.
The only pair ever touched was ETH/BTC (one discarded autoresearch scaling experiment,
IC +0.00007; one momentum feature inside the net-of-cost-NULL ML pool). The
`btc_leadlag` signal in the TF book does the *opposite* of independence (broadcasts
BTC's return onto alts). So item 1 is genuinely mostly new territory.

---

## 2. Item 3 — Avellaneda-Lee: the method, and a clean negative on our universe

### 2.1 The method (verified from the published PDF this session)

Universe ~1,400 US stocks >$1B point-in-time. Decompose returns on 15 sector ETFs or
PCA eigenportfolios (fixed 15, or enough to explain 55% of correlation-matrix trace);
model the cumulative regression residual X_t as OU via a 60-day AR(1)
(κ = −252·ln b, σ_eq = √(Var(ζ)/(1−b²))); trade the s-score s = (X−m)/σ_eq with
**cross-sectionally centered m (eq. 18, used in all their sims)**: open long s<−1.25,
open short s>+1.25, close long s>−0.50, close short s<+0.75; accept only names with
reversion time τ=1/κ < 30 days (⇔ b < 0.9672, clock-free); bang-bang $1 positions,
β-hedged, 10 bps round-trip, no borrow costs. Honest performance record from the paper
itself: PCA book Sharpe 1.44 over 1997–2007 **but ~0.9 in 2003–07**; the ETF book
"does not produce significant returns after 2004"; thresholds were lightly tuned
in-sample 2000–04. Post-2010 evidence (Yeo & Papanicolaou 2017; Guijarro-Ordóñez,
Pelger & Zanotti) is consistent with continued decay of the vanilla strategy.

Crypto applications: the only direct A&L-with-PCA crypto replication found (Jung 2025,
SSRN, snippet-level) reports **non-robustness**; the strongest peer-reviewed
daily-frequency evidence (Fil & Kristoufek 2020, IEEE Access) finds crypto pairs mean
reversion **exists intraday but is missing in daily data** and daily strategies fail
net of costs. Positive results in the genre concentrate intraday and pre-2021.

### 2.2 Our empirical diagnostic (17 alts vs BTC, 2021–2026H1)

Exact A&L recipe, single BTC factor, 60d causal windows, 1-day execution lag.

**Finding A — the standard diagnostic is uninformative, and that's a finding.** 100% of
rolling windows fit as "mean-reverting" with median half-life ~5.5 days across all 17
alts. But an iid-Gaussian-noise null pushed through the identical construction gives
*exactly the same numbers* (frac MR 1.000, median HL 5.6d, 20,000 windows, seed 42):
OLS residuals with an intercept sum to zero, so the cumulative-residual path is a
bridge, which mechanically produces AR(1) b<1. The A&L HL<30d tradability filter
passes ~99.9% of windows — same as noise, zero bite at this window length. Most
"crypto residuals mean-revert with ~5-day half-life" claims in the wild likely rest on
this artifact.

**Finding B — the honest test is null at our horizon.** Causal cross-sectional rank IC
of (−s) vs forward BTC-hedged residual return:

| Horizon | IC (lag=1) | NW t | n | Per-year pattern |
|---|---|---|---|---|
| 5d | +0.0007 | 0.06 | 1,997 days / 33,760 pooled | +/−/−/+/−/− |
| 7d | +0.0020 | 0.15 | 1,995 days / 33,726 pooled | only 2024 positive (t≈1.65, n.s.) |
| 14d | −0.0173 | −1.10 | — | flips to residual **momentum** |

The weekly tercile long-short on −s loses money **gross** in every one of six years
(−28 bps/cycle non-overlapping, n=285; 2023 worst at −142 bps/cycle). Implied gross
alpha ≈ 1–2 bps/week pooled (≈26 bps/week in the best year, 2024) vs a 30–60 bps
two-leg round-trip hurdle. A faint 1-day residual reversal exists (IC +0.0125, t=2.05
at lag 0) but is non-executable (lag-0), decays below significance after one day of
lag, may be yfinance 00:00-UTC stale-print bounce, and at IC~0.01/day with daily
turnover is cost-doomed regardless.

**Finding C — breadth seals it.** A&L ran ~100 long + ~100 short concurrent residual
positions; we have ~3–4.7 effective residual bets (per-year N_eff of the alt residual
panel, two ways of counting). Even at A&L's own 2003–07 per-bet quality, an N_eff≈3
book projects to Sharpe ~0.1–0.3 — statistically indistinguishable from noise at our
sample size (min detectable ≈1.0 at n≈280 weekly obs). The 55%-of-variance rule
selects **k=1 factor** on our universe (PC1 = 58–75% every year) — the "many assets,
few factors" sweet spot is only half-present: the factor concentration is extreme, but
the *many assets* leg is missing.

### 2.3 Why this isn't a retread of the factor-neutral null

The 2026-06 factor-neutral ML null neutralized an *existing prediction* and found
nothing underneath. Residual *reversion as the alpha itself* — OU fit, s-score,
entry/exit on the residual — had never been constructed in this repo (confirmed by
grep: no OU/s-score/half-life-of-residual code anywhere; the battlepack concedes it
verbatim). The only residual signal ever tried was residual **momentum** (reverted).
So the PM suggestion was legitimately untested — and now it has been tested, with a
clean negative on daily bars at tradeable horizons.

### 2.4 What remains before writing the null

The diagnostic skipped three spec details that a referee could poke at: (i) eq. 18
cross-sectional centering of m (not rank-equivalent since σ_eq varies per asset);
(ii) the eq. 20 volume-time return modification — the one variant that rescued A&L's
decayed ETF book (+0.9 Sharpe), though it did *not* help their PCA variant, so a weak
prior; (iii) a BTC+ETH two-factor variant. And it ran on yfinance closes — rerunning
on Binance daily closes aggregated from the 5m lake kills the stale-print objection.
That closing ablation is 1–2 days on the existing harness. **Pre-registered criterion:
if pooled IC stays <0.01 with |t|<1, the direction is closed and the null memo is the
deliverable.**

---

## 3. Item 2 — volume/dollar bars: statistics replicate, no transmission channel

### 3.1 What we measured on our own lake

Dollar bars from 5m `quote_volume` (causal yearly threshold = prior-year avg daily
dollar volume / 24; bars snap to 5m boundaries — approximations, not true tick bars).
BTC, 2018–2026, n=117.5k dollar bars vs 74.3k 1h time bars:

| Metric | Dollar bars | 1h time bars |
|---|---|---|
| Excess kurtosis | **19.5** | 39.4 |
| Monthly per-bar variance CV | **0.73** | 1.17 |
| ACF₁ of returns | −0.022 | −0.026 |

Kurtosis drops in 7 of 9 years; vol-clustering ACF falls markedly in well-calibrated
years. Textbook result confirmed — **improvement, not cure** (JB still rejects
normality overwhelmingly; the literature's "returns become IID Gaussian" claim
(Ané-Geman 2000) failed independent replication (Murphy & Izzeldin) and should never
be quoted as more than "closer to Gaussian").

Two engineering findings worth keeping:
- **A yearly causal threshold fails on crypto regime swings** (BTC realized 2–211
  bars/day vs the 24 target; SOL 2021 fully degenerate — 64% of its sample — because
  the threshold came from tiny partial-2020 volume). Production use needs a lagged
  rolling 30–90d EWMA threshold. This is also why SOL's apparent "dollar bars hurt"
  full-sample stats are an artifact — per-year 2025–26 SOL shows the same kurtosis
  reduction as BTC.
- **Bar-arrival rate is a legible causal regime indicator** (BTC bars/day: 50–110 in
  the 2021 bull, 5–9 in quiet mid-2023, spiking around FTX) — the cheapest genuinely
  new HMM input if we ever revisit the regime layer.
- Bonus null: taker-buy order-flow imbalance has strong same-day correlation with
  returns (+0.29 to +0.66/yr) but **no next-day predictive power** at daily
  aggregation (BTC full-sample +0.026 Pearson, inside the ±0.035 noise band, n=3,234).

### 3.2 Why it doesn't reach our PnL

PRISM decides weekly from daily bars. Weekly returns aggregate ~2,000 five-minute
increments — aggregational Gaussianity already does most of what a dollar clock would
do at our horizon. Dollar clocks are asynchronous across assets, which breaks the
cross-sectional panel all three books need. And the two layers where cleaner sampling
plausibly helps — vol estimation (Oomen 2006's realized-variance MSE result) and HMM
emission inputs — are exactly where the 2026-06 vol/regime program returned all-null
net-of-cost (realized-vol sizing, HAR-RV, GARCH, HMM feature variants). The one
peer-reviewed crypto win for information-driven sampling (Financial Innovation 2025:
BTC/ETH ticks, triple-barrier, deep learning, positive after costs) is an intraday
pipeline — and its winning clock was **price CUSUM, not volume/dollar bars**, i.e. the
event clock PRISM already runs (CUSUM gating, historically worth ~+0.32 gate Sharpe vs
fixed-7d).

The one PnL-touching test that respects all this: swap the BTC daily-return CUSUM gate
for a **dollar-volume-clock CUSUM** (rolling causal threshold, event rate calibrated
pre-2023 to ~15–25/yr), one pre-registered config through nested walk-forward vs the
frozen baseline. Stated up front: min detectable Sharpe delta at ~230 OOS weeks is
~0.5, so the expected outcome is "indistinguishable" — record it as null and keep the
bar-builder as reusable tooling.

---

## 3b. Addendum (same day) — PM clarification: "the volume/dollar bars was more for the less liquid assets"

The first-round bar tests used BTC and SOL — the two *most* liquid names — so the
LOW-EV verdict was extrapolated, not demonstrated, on the tier the PM meant. A second
workflow re-ran the empirics scoped by liquidity tier. Census (median daily Binance
quote-volume, 2024+): **Tier L** BTC $1.7B / ETH $1.1B / SOL $515M / XRP $238M /
DOGE $149M; **Tier M** ADA–LTC $35–58M; **Tier I** AAVE, UNI, RUNE, DOT, BCH, FIL,
INJ, ICP at **$14–24M/day** — a ~120× liquidity gap top to bottom, and Tier I is
exactly the Phase-2 Kraken tier with the highest execution costs. Four channels were
tested separately (they must not be conflated). **Net verdict: LOW-EV stands,
direction unchanged, confidence upgraded — the PM's intuition was right about *where*
the noise lives, wrong on *materiality*: every quantified transmission path lands
1–25× below its cost or materiality hurdle.**

### 3b.1 Bar statistics by tier — improvement does NOT scale with illiquidity

Dollar bars rebuilt with the **rolling causal threshold** (trailing 60d median daily
quote-volume, lagged 1d — validated: median 17–26 realized bars/day in every
asset-year, vs the yearly scheme's 2–211 failure) on 10 assets spanning the tiers,
2021–2026H1. Findings:

- The improvement is **real but uniform**: robust tail probability P(|r|>4σ_rob) falls
  2.5–3.6× and trimmed kurtosis 1.1–2.2× for *all 10 assets*. Across 6 measures, the
  rank correlation of improvement vs log dollar volume is **flat-to-positive**
  (raw-kurtosis ρ=+0.60 — liquid names improve *more*; n=10, indicative). No measure
  supports "illiquidity ⇒ bigger improvement."
- Raw full-window kurtosis actually **inverts** for Tier I (DOT 54→506, FIL 43→561):
  dollar bars sample *into* the verified 2025-10-10 liquidation cascade (single-bar
  |log r| up to 0.90 vs 0.38 on 1h bars) — more honest about the tradeable path, the
  opposite of noise reduction — and the 5m lake granularity floor binds hardest for
  Tier I (7–15% of their dollar bars are single-5m-bin vs 1.6% BTC).
- **The actual Tier-I data pathology is stale prints**: repeated 5m closes are
  6.7–13.5% for Tier I vs 0.22% for BTC (30–60×). Dollar bars resample the same stale
  price path and do not fix it (return ACF(1) unimproved).
- At the weekly horizon PRISM consumes, volume-clock weeks cut kurtosis for 8/10
  assets but with **no liquidity ordering** (ρ=+0.09) — the transmission premise fails
  upstream.

### 3b.2 Vol estimation → position sizing — the one channel with something real, still immaterial

The 2026-06-27 vol bake-off covered **only BTC/ETH/SOL/LINK/DOGE — zero Tier-I
assets** — and compared model classes, not sampling clocks, so this was a genuine gap.
New study: Parkinson-21d (production analog) vs 5m realized vol vs activity-window RV,
scored on QLIKE against next-week 5m RV (286 Fridays × 18 assets, causal):

- Tiers L and M: exact ties (|t|<0.8). **Tier I: 5m-based estimators win** (ΔQLIKE
  −0.026/−0.037, cluster-by-week t = −1.80/−2.01, favorable in 5 of 6 years, driven by
  FIL t=−2.9, ICP t=−3.2, BCH t=−2.0 — the thinnest names). The PM-shaped
  heterogeneity exists. Honest read after clustering and multiplicity: "not rejected,
  immaterial" rather than "confirmed."
- **The sizing transmission is dead**: weights ∝ 1/vol → median |Δw|/w is 5.4% for
  Tier I vs 4.7% for Tier L — essentially no tier gradient, at the pre-registered
  dead/gray boundary (<5% dead, >10–20% real). ~5% weight changes on the
  smallest-weight, highest-cost assets in a ~0.4-Sharpe strategy cannot move net
  Sharpe measurably.
- The bias hypothesis is **rejected**: Parkinson does not under-estimate Tier-I vol
  (all estimators over-forecast next week by +3–6% log — vol mean-reversion, not range
  compression).
- **Do not wire.** The decisive test, if ever wanted, already has plumbing: one
  pipeline A/B on the `vol_estimator` seam in `src/portfolio/vol_forecast.py` (5m-RV
  for Tier I only), nested WFCV vs frozen baseline, pass = fold-mean net ΔSharpe ≥
  +0.05 with no fold degrading >0.05.

### 3b.3 Data quality / IC attenuation / Phase-2 screen — decisively dead

- Discovery en route: **production `prism.db` already runs Binance-lake closes for
  2021+** (the 2026-06-27 lake swap) — so this channel is closed prospectively
  regardless. The comparison ran against the frozen yfinance baseline
  (`data/prism.db.pre_lake_baseline`).
- Vendor-level noise is tiny even for Tier I: daily-return correlation between sources
  ≥0.992 worst-asset (DOT); implied errors-in-variables **IC attenuation ≤0.8%
  relative** (a true IC of 0.030 measured as ≈0.0298); per-asset IC differences
  ≤0.004; the 18-asset IC ranking has Spearman **0.998** across sources → the Phase-2
  top-8 selection is invariant to data source (proxy-signal analogue, not a full
  screen re-run — see gaps). No yfinance lag (cross-lag correlations symmetric), no
  repeated-close pathology at the daily level.
- Bar-space features: dollar-bar momentum vs calendar momentum on Tier I at weekly
  horizon — both statistically zero, no improvement. Clean null.

### 3b.4 A&L volume-time on the illiquid tier — the direction is now formally closed

The closing ablation from the §4 plan ran with the illiquid-tier lens, on Binance
closes (killing the stale-print objection), all causal, 1-day execution lag.
**Pre-registered criterion (pooled IC <0.01, |t|<1 in all variants) fired**: base,
eq.20 volume-time, eq.18 centering, and combos give pooled 17-alt IC 0.0004–0.0119
with every |t| ≤ 1.0 at h=5 and h=7; Tier I specifically spans −0.012 to +0.015, all
|t|<1. Per-year signs flip everywhere. The volume-time correction — A&L's own
illiquidity adjustment, and the intersection of the PM's two comments — does **not**
revive the signal on illiquid alts (notably, it *does* make the OU fit look cleaner:
96.5% of asset-days pass the b-filter vs 92.8% — cosmetically better mean reversion
carrying zero forward information; the exact trap). **The A&L OU s-score direction is
closed, including its volume-time rescue, including on the illiquid tier.**

**The one genuinely new finding:** the 1-day residual reversal is **real and
concentrates exactly where the PM's intuition pointed** — on clean Binance closes,
lag-0 IC is +0.045 (t≈5.0) in Tier I vs −0.005 (t=−0.4) in liquid alts, positive in
5 of 6 years (gone in 2026H1). It is illiquidity microstructure (close-print bounce /
thin-book inventory), not a data-vendor artifact. It is also cost-doomed by an order
of magnitude: the Tier-I rank portfolio earns ~10%/yr gross (Sharpe 0.28) on 1.32×
daily two-sided turnover → **breakeven cost 2.1 bps per unit traded vs realistic
Tier-I one-way costs of 25–50 bps**; and the honestly-executable lag-1 version decays
to IC 0.014 (t=1.5, null). Real effect, zero deployable EV. ⚠️ Measurement caveat: the
two teams' constructions disagree on magnitude (pooled-panel/90d-beta gives IC 0.016
t≈2.0; per-date-XS/60d-beta gives 0.045 t≈5.0) — reconcile in one script (~30 min)
before quoting either number anywhere external.

### 3b.6 Dollar-clock rebalance gate — CLOSED 2026-07-03 (hypothesis inverted)

The one PnL-touching bar test ran as a pre-registered turnover/cost A/B (not an alpha
claim): baseline regime-conditional price-CUSUM gate vs (B) a BTC dollar-volume clock
and (C) a volume-time hybrid, matched event rates calibrated on 2021–22 only, IS
daily-mode on identical costs/data, in an isolated worktree via a verified
behavior-neutral `rebalance_events_override` hook (bit-exact baseline reproduction
confirmed before any arm ran; adversarial critic reconciled every headline number
against emitted artifacts).

**Turnover anatomy first (valuable on its own):** the baseline rebalances ~60×/yr —
**91% CUSUM-fired, only 7.7% forced by the 14d cap** — with annual turnover Σ|Δw| ≈
30×/yr costing ~1,175 bps/yr ≈ **0.50 Sharpe units** at the flat retail cost model.
Frequency (not per-rebalance churn) is the driver; churn grows sublinearly with the
gap (TO ∝ gap^0.36), so annual turnover ∝ frequency^0.64. Note: the June no-trade
band (7f9cb04) is **live-only** (paper_trading/runner.py); the backtest pipeline has
only the all-or-nothing 0.02 skip (removed 7 of 339 attempts).

**The A/B result — CLOSED on both arms:** the dollar clock **increased** turnover
+23.2% (36.9× vs 30.0×) and degraded gross Sharpe −0.164 (MaxDD −33% → −53%); the
hybrid was a 92.7%-redundant clone of the incumbent (+0.9% turnover, −0.026 gross).
**Mechanism (the real finding):** relative dollar volume mean-reverts to its own
trailing median within weeks, so a volume clock has no regime memory — it degenerates
into a ~4.6-day metronome (forced-cap share 0.2%; rebalances barely conditioned on
movement). In the quiet year 2023 it fired **76 rebalances vs the baseline's 44**.
Volatility clustering — not volume — carries the persistence the hypothesis needed,
which means **the price CUSUM already is the quiet-period gap-stretcher**; pushing the
gate toward a quasi-fixed-interval clock reproduces the historical +0.32
CUSUM-vs-fixed-7d result in mirror image. Turnover endpoints are mechanical
(vintage-robust); Sharpe deltas reported, not claimed.

Loose ends from the critic — **both RESOLVED 2026-07-06 (master `75907c4`)**: the
verified `rebalance_events_override` seam is committed as a permanent test seam with
3 new tests (`tests/test_portfolio/test_rebalance_events_override.py`: hook-present-
but-None bit-exact vs default with `check_exact`; internal-`cusum_events` round-trip
bit-exact; empty override → forced-interval cadence only), and the stale
"15–25 events/yr" claim is corrected in the `cusum.py` docstring, CLAUDE.md/AGENTS.md,
and the wiki portfolio page (re-measured at commit time: ~71/yr at 0.05, ~57/yr at
0.06 n=315, ~42/yr at 0.08, on BTC daily log returns 2021–2026 n=2002). The
`wf_c411ddf2-dc5-3` worktree was removed after byte-identity checks (pipeline file ==
master; its ct.py diff == the main working copy's live uncommitted fix — which remains
uncommitted, untouched).

### 3b.5 Remaining optional closures (from the adversarial review)

- Reconcile the two 1-day-reversal constructions (hygiene, ~30 min).
- Tick-resolution spot-check for the 5m-granularity confound: Binance aggTrades for
  FIL/INJ/ICP, 2022+2025 only; pass = Tier-I trimmed-kurtosis ratio improves ≥1.5×
  over 5m-built bars AND the improvement-vs-liquidity correlation turns negative
  (≤−0.3); else the bar channel is closed at any purchasable resolution.
- Re-run the actual S32 causal point-in-time IC screen over the 15 Phase-2 candidates
  on baseline-vs-lake data; pass = identical top-8 (closes the screen question beyond
  the proxy-signal analogue).
- Note: all liquidity/staleness stats are Binance-global; Phase 2 executes on Kraken
  where books are thinner — the 25–50 bps Tier-I cost hurdle is asserted from the cost
  model, not measured on-venue, and staleness likely *understates* execution reality
  (this biases every verdict above further toward null, not away from it).

---

## 4. Recommended plan (in EV order, all pre-registered)

| # | Experiment | Cost | Pass criterion | Kills / establishes |
|---|---|---|---|---|
| 1 | **Residual-IC test:** causal weekly IC of existing tf/ct/fc net forecasts vs BTC-hedged residual forward returns (rolling 90d β through t−1), per year 2021–2026H1, alongside raw-return IC | ~1 day, one script | Residual IC ≈ raw IC (Pass-2 hints yes) → escalate to #2. Residual IC collapses → direction dies | The entire "more independent bets" program |
| 2 | **Funding-carry quantification** of a persistent BTC-perp hedge leg from `data/lake/perp_funding`, 2021–2026 realized | Few hours | Carry doesn't consume the Grinold gain | Gates #3 |
| 3 | (Only if 1+2 pass) **One** net-of-cost nested-WFCV run of the current pipeline with bets defined in hedged space, incl. realized funding, vs frozen baseline `data/prism.db.pre_lake_baseline` | ~1 session | Fold distribution + bootstrap CI vs baseline | The only number that matters |
| 4 | ~~**A&L closing ablation**~~ **DONE 2026-07-02** (§3b.4): eq.18 + eq.20 + tiers, Binance closes — criterion fired, all \|t\|≤1.0 | — | — | **A&L direction CLOSED**, incl. volume-time, incl. illiquid tier |
| 5 | ~~**Dollar-clock CUSUM A/B**~~ **DONE 2026-07-03 — CLOSED, hypothesis inverted** (§3b.6) | — | — | Dollar clock trades MORE in quiet years (+23% turnover, gross −0.16); price CUSUM is already the better activity clock |
| 6 | **Deck correction:** replace slide-6 "936 near-independent decisions / ceiling 1.5" with ENB 2.6 → ~135 bets/yr → ceiling ≈0.58 ≈ realized Sharpe; add the per-year ENB-shrinkage chart | Hours | — | Converts the weakest slide into the strongest honest story |

Expected outcome across 1–5, stated up front per house rules: **mostly null** — the
honest deliverable is the corrected breadth story, one live question (does book IC
survive residualization at the construction level?), and three documented closures.
Note also: the 2025 holdout is spent; any direction that survives screening has only a
fresh forward window as its final gate — design that before building, not after.

### The deeper implication nobody should dodge

If experiment #1 fails (residual IC collapses), the breadth ceiling of ~0.6 at ENB 2.6
is structural for an 18-asset single-factor crypto universe, and the honest routes to
more independent bets are outside this universe: more assets (but the S32 blanket
25-asset expansion diluted IC), other venues/instruments (funding-rate RV across
exchanges, basis), or other asset classes entirely. A&L's engine was the law of large
numbers over ~200 residuals; no signal cleverness substitutes for the missing names.

---

## 5. Open gaps / honest limitations

- The Pass-3 contradiction (β-hedge overlay *hurt* while Pass-2 residual IC held) is
  unexplained; experiment #1 is designed to resolve it, but until then the Grinold
  multipliers are arithmetic, not evidence.
- ENB is definition-dependent (participation ratio vs equal-correlation N_eff differ
  ~2×); all breadth claims here should quote both or the conservative one.
- OU diagnostic used a single 60d window (deliberately unswept), single-BTC factor,
  yfinance closes; the closing ablation (#4) addresses the last two.
- Survivorship: all 18 names are survivors; dead coins (LUNA/FTT-class) would most
  likely have made the contrarian residual results *worse*, not better.
- Dollar-bar stats rest on BTC plus a contaminated SOL sample; the rolling-threshold
  builder required for production was specified but not built.
- Nothing here attributes the live 2026-H1 failure (~−0.9); rising correlation (raw
  ENB 1.89 in 2026H1) is consistent with it but not shown to explain it.

## Sources

Avellaneda & Lee (2010) QF 10(7):761–782 (PDF read directly); Fil & Kristoufek (2020)
IEEE Access; Jung (2025) SSRN 5263475 (snippet-level); Tadi & Kortchemski (2021);
Yeo & Papanicolaou (2017); Guijarro-Ordóñez, Pelger & Zanotti (Mgmt Sci); Clark (1973);
Ané & Geman (2000) + Murphy & Izzeldin rebuttals; Gillemot, Farmer & Lillo (2006);
Oomen (2006); Easley, López de Prado & O'Hara (2012); Andersen & Bondarenko (2014);
Financial Innovation (2025) s40854-025-00866-w; López de Prado AFML ch.2. Internal:
`docs/research/ic_dispersion_pass{1,2,3}_summary.md`,
`docs/presentation/2026-06-28-factor-neutral-pooled-ml.md`,
`wiki/performance/v4_current.md`, `docs/presentation/interview_battlepack.md`.
