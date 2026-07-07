# Applying the FX relative-value framework to PRISM — deep research synthesis (2026-07-03)

**Context.** Following the quant-PM feedback expansion (2026-07-02 memo), the user proposed
a full FX-style relative-value framework: treat crypto assets as exchange rates between
digital economies; long improving / short deteriorating economies; dollar-neutral +
beta-neutral construction; six feature families — (A) relative/residual momentum,
(B) relative funding carry, (C) basis differential, (D) relative fundamentals (fees,
active addresses, DEX volume, TVL, stablecoin supply, bridges), (E) flow pressure,
(F) token supply pressure/unlocks — combined via z-composite or regression, with explicit
Σw=0 and Σwβ=0 constraints, and optionally economic-category pairs (L1s vs ETH, etc.).

Two multi-agent workflows ran (12 agents total, each batch adversarially critiqued):
the ALT/BTC 1:1 pair-spread program (properties, pre-registered signal grid, pair carry,
FX-analogy literature) and the framework application program (repo data map, two new
on-hand feature families tested, the books-residual-IC gating experiment, architecture
blueprint, external evidence with live API probes). Everything below is gross-of-cost
descriptive research unless stated; all empirics causal with stated lags; all
pre-registered grids reported in full. Analysis scripts live in the session scratchpad.

---

## TL;DR

**The framework is ~80% retread of programs PRISM has already run and killed; the
session's empirical work honestly killed most of what was new; exactly one alpha
component survives (needs-data relative fundamentals, $0, low prior), plus one
overriding meta-finding that outranks all of it: the measurement stack itself cannot
currently adjudicate ICs at the level this program plays at.**

| Framework component | Verdict | Basis |
|---|---|---|
| (A) Relative/residual momentum | **DEAD — retread** | Triple-killed on record (xsmom ablated, residual TSMOM reverted, 7d reversal ablated) + two new proofs: cross-rate ≡ raw at rank level; tf's causal-residual weekly IC is *negative* (−0.032, t −1.8/−2.0) |
| (B) Relative funding carry | **DEAD — already live in fc** | `relative_funding` (fc.py:112) is rank-identical to the alt−BTC differential (BTC = common leg). Per-pair timing null 17/17. One conditional cell: carry *innovation* (IC +0.060, t 4.1) → two-stage orthogonality test, expected kill |
| (C) Perp-basis differential | **DEAD — fresh kill** | Was genuinely new; 8/8 pre-registered cells null (max \|t\|=1.06, n=234–286 wks); ρ vs funding only −0.14, so genuinely uninformative, not redundant |
| (D) Relative fundamentals — on-hand (addr_active) | **DEAD — fresh kill** | 6/6 cells \|t\|≤0.60 on the 12-asset panel; the one positive tilt decomposes into the already-ablated reversal (addr component ≤ 0) |
| (D) Relative fundamentals — needs-data (fees/DEX/TVL/stablecoin) | **ALIVE — the only live alpha lever** | Genuinely new data family; $0 acquisition live-verified (DefiLlama + CM community); no internal test ever; low prior (sibling family null, no external liquid-universe existence proof) |
| (E) Flow pressure | **Mostly dead / fold into D** | Bridges + emissions are 402-paywalled (live-probed); BTC/ETH netflow null; per-chain stablecoin-supply growth (free) joins the D grid |
| (F) Unlocks / supply pressure | **DEAD for this universe** | Best external evidence of any family (Keyrock 16k events, 90% negative) but the effect lives in low-float 2021–24 vintage tokens PRISM's mature universe excludes; PIT unlock history ≈ $300/mo |
| (5/6) Beta-neutral construction of existing books | **PARKED — gate passed, economics failed** | Signal survives causal residualization (fc 91–115%, ct 83–88% @21d) but the surviving prize is 0.01–0.026 weekly IC, all \|t\|<2 — 3–5× below the gross bar that already lost to two-leg costs. No WFCV to be spent |
| (7/14) Pair-specific / category books | **DEAD — retread + fresh kill** | Cross-rate ≡ raw (proof below); the 1:1 spread program returned decisive nulls on properties, signals, carry income; ETH/BTC "reserve pair" test wrong-signed |
| (12/13) Model choices / step-13 template | **DEAD — the 2026-06 ML corpse** | Pooled ridge/GBT on beta-adjusted targets = the factor-neutral pooled-ML null with new column names; this session's Fama-MacBeth gammas sign-incoherent, all \|t\|<0.7 |
| Universe expansion (APT/ARB/OP/SUI/BNB…) | **Not now — survivorship trap** | Hand-picking today's surviving L2s is the bias the framework claims to eliminate; expansion worsens family-D coverage; one hygiene item survives (re-run the Phase-2 screen post-remediation) |
| **META: measurement-stack vintage stability** | **BLOCKS EVERYTHING — do first** | The 2026-06-27 lake swap moved book ICs 2–7× (ct +0.0288 → +0.0042) — larger than every treatment effect measured this session |

Session-wide multiplicity check: across ~80–100 cells computed in the two workflows, the
maximum |t| on any pre-registered primary test was **1.99** — the entire session is
statistically consistent with **zero signal everywhere**. That strengthens the negatives
and forbids chasing any "hint."

---

## 1. Three load-bearing discoveries

### 1.1 Cross-rate ≡ raw: BTC-numeraire re-basing is a mathematical no-op

`r_i − r_BTC` subtracts the same number from every asset on each date; a per-date
constant shift cannot change cross-sectional ranks. Verified empirically to machine
precision in all 24 gate cells: **the XS Spearman IC of any signal against cross-rate
targets is bit-identical to its IC against raw USD targets.** Every version of "compute
the books in BTC terms" or "trade the pair instead of the asset" that reuses existing
signals is dead by identity, not by experiment. Only per-asset-beta residualization can
change anything — and § 1.2 measures what that costs. (Corollary: Pass-2's
"idiosyncratic IC ≈ raw IC" was near-guaranteed for a near-uniform beta cross-section.)

### 1.2 The gating experiment: the signal survives hedging; the prize is too small

The books-residual-IC gate (experiment #1 from the 2026-07-02 plan) ran on real book
panels from `pipeline_v4._compute_books_parallel` with causal rolling 90d betas
(through t−1), on both data vintages, Friday-sampled weekly XS IC vs next-7d returns:

- **fc: PASS everywhere** (residual retains 91–115% of raw IC — carry is slightly *more*
  visible net of market). **ct: PASS at its canonical 21d horizon** (83–88% retained),
  ambiguous at 7d. **tf: consistently negative XS IC** (−0.029 to −0.035 — a trend book's
  anti-ranking at short horizons is the already-ablated reversal; it contributes nothing
  under any neutral construction).
- **Pass-2 vs Pass-3 reconciled.** The signal content survives a tradeable hedge
  (Pass-2 vindicated at the IC level). Pass-3's PnL overlay failed because the trailing
  **beta level is nearly unforecastable** — corr(causal β, realized forward-90d β) was
  −0.05 in 2021 and never exceeded 0.44; mean cross-asset beta drifted 1.10 → 1.66 into
  2025. Rank IC is invariant to hedge-level errors; overlay PnL is directly exposed to
  them, worst exactly in stress transitions (the −0.48 → −1.94 signature). Hedging
  failed as an *estimation problem in the hedge leg*, not because alpha dies in
  residual space.
- **But the surviving prize is 0.01–0.026 weekly XS IC, every cell |NW t| < 2, gross.**
  Calibration: the 2026-06 ML program's gross ICs of 0.054–0.094 *already lost* to
  30–60bps two-leg costs. The books' carry-over IC is 3–5× smaller than that failed
  bar. **A beta-neutral reconstruction of the existing books is constructible but not
  fundable.** The blueprint's "gate passes → run Option A WFCV" is overruled: no
  validation run gets spent on a guaranteed fail.

### 1.3 The meta-finding: the stack can't currently adjudicate 0.03-level ICs

Reproducing the Pass-2 anchor exposed it: the books' daily XS ICs reproduce Pass-2
**only on `data/prism.db.pre_lake_baseline`**. On the current canonical DB the same
constructions give ct +0.0288 → **+0.0042** and fc +0.0157 → **+0.0045**. The
2026-06-27 data-lake swap moved measured book ICs **2–7×** — larger than every
treatment effect measured this session — and it flips which book "looks best" by
vintage. Until this shift is attributed to specific input series and bounded, any
single-vintage IC screen at the 0.01–0.04 level is re-sourcing noise. This finding also
shares a suspect with the **undiagnosed 2026-H1 live OOS failure** (~−0.9 across all
configs), which continues to outrank new-alpha acquisition in urgency.

---

## 2. Fresh kills this session (each was genuinely new before being tested)

1. **ALT/BTC spread as an object** — the 17 cross-rates are random walks with large
   negative drift (13/17 bleed vs BTC since 2021, median −16%/yr; −86%/yr median in
   2025). The "~40d half-life" from AR(1)-on-levels is 100% Kendall bias: a matched
   random-walk null reproduces the real b̂ distribution to the third decimal, with
   exactly 5.0% of real windows beating the null's 5th percentile. ADF, variance
   ratios, Engle-Granger: all at test size. (Levels-analogue of the 07-02 bridge
   artifact — two spurious-mean-reversion artifacts exposed in one week.)
2. **Cross-rate signal grid** — 0 of 14 pre-registered cells reach the Bonferroni bar;
   momentum weakly negative at every horizon (14–91d). The construction comparison
   answers the core question: fixed-1:1 persistent levels vs rolling-beta window-reset
   residual give indistinguishable ICs (+0.021 t 1.17 vs +0.020 t 1.31, rank-corr
   0.53). **The construction was never the reason for the nulls.**
3. **Pair carry as income** — funding-differential income compressed from +11.8%/yr
   (2021) to +2.0–3.4%/yr gross (2024–26); at realistic flip costs, net +0.8% to
   −4.2%/yr on 23–52% spread vol. Strictly dominated by the idle-cash overlay. The
   chronic short-alt-funding trade has been *negative* since 2022.
4. **Perp-basis differential** (family C) — 8/8 cells null, max |t| 1.06; ex-ICP and
   winsorized robustness confirm; correlation to fc's funding signal only −0.14, so
   the null is genuine uninformativeness. Closed.
5. **Relative active-address growth** (family D on-hand) — 6/6 cells |t| ≤ 0.60; the
   activity-vs-price divergence feature's small positive tilt decomposes entirely into
   its embedded price-reversal term (the addr component contributes ≤ 0); the critic
   additionally found a same-close timing flaw that *flattered* even that. Closed.
   (Relative volume growth, a D-proxy: also null, t=0.57.)
6. **ETH/BTC "reserve pair" fundamental test** — wrong-signed (Spearman −0.054, sign
   strategy gross Sharpe −0.25, n=286).

Conditional survivor from the pair program: **carry innovation** (funding shock =
7d mean − expanding mean): gross XS IC +0.060, NW t 4.1, positive 5/6 years — but it
is a per-asset XS funding feature (candidate fc feature, NOT a pair trade), 2026H1 is
already negative, funding dispersion is structurally compressing (ETF/Ethena), and fc
already trades `funding_momentum`. It gets the codified two-stage test: (i) |r|>0.70
orthogonality gate vs `relative_funding`/`funding_momentum` (expected kill); (ii) only
on pass, incremental weekly IC ≥0.03, t≥2.0, ≥4/6 years, 2024+ positive, turnover
≤0.35/wk. A marginal pass is a fail.

---

## 3. What the external evidence says (live-probed 2026-07-03)

- **On-chain fundamentals as XS predictors:** conceptually supported (Cong-Li-Wang
  tokenomics theory; Bhambhwani et al. 2023 — blockchain factors explain ~28% of XS
  variation) but the empirical record is **small-cap and pre/through-2021**. The
  replication literature (IRFA 2024 ×2, Cakici 2024) actively warns crypto XS alphas
  concentrate in micro-caps, short legs, and bull markets, and fade recently. **No
  published study shows relative fees/TVL/address ratios predicting XS returns on a
  liquid top-20 universe post-2021 net of costs.** A clean test on PRISM's universe is
  novel in both directions. (Note: Liu-Tsyvinski-Wu's factors are price-based — do not
  cite it as on-chain support.)
- **Unlocks:** the strongest recent event-study evidence (Keyrock: 16k+ events, 90%
  negative, drift from T−30d; team unlocks worst; ecosystem unlocks positive) — but it
  is a low-float, 2021–24-vintage phenomenon; PRISM's 18 are high-float/mature with
  telegraphed events. PIT unlock history costs ~$300/mo (DefiLlama /emissions returns
  HTTP 402; Tokenomist enterprise). **Skip.**
- **Market-neutral crypto as a business:** VisionTrack MN index ≈ +18.5% (2023, 2024),
  ~+13% (2025) — but the return stream is funding/basis/arb carry that has compressed
  hard (BTC front basis ~25% Feb-2024 → ~4.5% Dec-2025). **No existence proof of
  durable liquid-universe XS factor alpha post-2022 anywhere in print.** PRISM's
  internal nulls are consistent with the published absence.
- **Data sources verified:** DefiLlama free endpoints serve daily chain/protocol fees
  (history from ~2020-12), DEX volume, TVL, per-chain stablecoin supply for ~14–16 of
  the 18 economies; CM community adds TxCnt (12 assets) and FeeTotNtv (8). Bridges and
  emissions endpoints are paywalled (402, verified — correcting the initial inventory
  claim). Both sources are **current-snapshot, not point-in-time** — archive raw pulls
  from day one; any positive carries revision risk.

---

## 4. Architecture blueprint (for the record; execution is conditional)

Key architectural facts established by code reading (verified by the critic):

- **The combiner nets at the forecast level, not the position level** (one blended
  per-asset forecast → one position). A book therefore *cannot* deliver
  beta-neutrality as a portfolio property; neutrality is a **constraint**
  (constructor), relative-value alpha is a **book**. They are orthogonal and composable.
- A cross-sectional alt book is **~93% internally beta-netted** already (BTC hedge leg
  ≈ 6.8% of gross on average, p90 12.8%) because long-alt and short-alt legs carry
  similar betas — the "17 pairs × 3% = 51% BTC short" worry from the pair framing
  largely dissolves under XS construction.
- Dollar+beta-neutral needs ~1.05–1.55× gross for 15% vol (vs mean 0.29× today) — under
  the 2.0× cap on average, near-binding in the current low-residual-vol regime.
- **Option A** (beta-neutral constraints in `compute_target_weights_cvx`, ~200–250 LOC
  incl. tests, causal beta panel helper): mechanically sound, fixes the four specific
  Pass-3 failure modes (hedge inside optimizer, pre-vol-target, RM sees it, costs
  charged) — **parked** by the §1.2 economics. Do not spend a WFCV.
- **Option B** (4th book `rv`, ~500–700 LOC): the only path that fits a genuine new
  alpha family. Hard preconditions: a Rule-6 **spec amendment for the 4th
  SCALAR_MATRIX row before any backtest**; books passed as a parameter (don't mutate
  the locked 3×3 globals — golden regression + paper-trading runner consume them);
  fix the **IC-curation contamination trap** (universe eligibility thresholds on IC
  summed across books — adding a book mechanically loosens curation; curate on the 3
  directional books only); handle the **NaN gate** (addr-based features cover 12/18).
- **Option C** (re-target the whole pipeline to residual returns): **closed
  permanently** — tf's residual IC is negative (deletes the main book) and it re-runs
  the factor-neutral-ML null at architecture scale.
- Universe expansion: APT/ARB/OP/SUI plumbing exists (`PHASE2_ELIGIBILITY`, Kraken PF
  mappings) but they were IC-screened out; BNB/STRK/MKR have zero repo presence and
  BNB likely fails US-retail execution. Expansion also *worsens* family-D coverage.

Data-hygiene flags from the inventory (fix regardless of program): `funding_rate`
~3 weeks stale, `perp_basis` ~1 month stale, `kraken_funding_rate` and
`leverage_ratio` tables **exist but are EMPTY** (fetcher exists for Kraken funding —
one backfill run enables the cross-venue differential cell), DOT is dead in all Coin
Metrics tables after 2022-06-03, `addr_active` has no FeatureStore accessor.

---

## 5. The honest program (ordered, pre-registered, each step can kill the rest)

Run alongside ship-the-books — paper trading continues regardless. Expected outcome of
the alpha wing, stated up front: **null**. Its value is permanent closure at near-zero
cost, or a real finding if the external record's silence is wrong.

| # | Step | Cost | Kill criterion |
|---|---|---|---|
| 1 | **Vintage attribution (no new data).** Diff pre-lake vs current DB inputs to ct/fc; attribute the 2–7× IC shift to specific series; refresh stale funding/basis tables; make dual-vintage reporting mandatory for all future IC screens. Feeds the overdue 2026-H1 live-failure diagnosis, which outranks everything here. | ~1 session | Shift can't be attributed/bounded → the stack cannot adjudicate 0.03-level ICs; **the program stops here** |
| 2 | **Acquire family D at $0.** DefiLlama fees/DEX/TVL/stablecoin + CM TxCnt/FeeTotNtv; fetchers per existing patterns; **archive raw pulls** (forward PIT record). | ~1–2 sessions | Coverage <12/18 economies or <3y usable history |
| 3 | **ONE pre-registered grid, ≤16 cells.** Relative fee/DEX/TVL/stablecoin growth {13w, 26w} × {raw, causal-residual} targets; t+2 availability lag; trade t+1; per-year 2021–26H1; **reported on BOTH data vintages**; Bonferroni bar. | ~1 session | No cell with \|t\|≥bar AND \|IC\|≥0.04 AND sign-consistent ≥4/6 years → **the FX-RV alpha wing closes permanently** |
| 4 | **Only on a step-3 survivor:** rv book via Option B — spec amendment first, single fixed linear z-composite (no fitting), \|ρ\|<0.70 orthogonality vs books, then ONE nested WFCV of 4-book vs frozen 3-book baseline, rv on/off the only diff. | ~1 week | Mean fold OOS ≤ baseline, any stress-cell deterioration, or positive marginal contribution in <3/5 folds |

Side items (cheap, independent): carry-innovation two-stage test (§2; expected kill at
stage 1); Kraken funding backfill + one cross-venue differential cell in the step-3
grid; re-run the Phase-2 "which 8" screen with post-remediation causal PIT curation
(hygiene — the current selection pre-dates the lookahead fix).

**What gets no budget:** Option A WFCV (guaranteed fail at surviving IC levels),
Option C (closed), any pair/category book (closed), any pooled-regression/ML model
layer (closed), unlock data (~10× budget, wrong cohort), the b1-smoothed basis hint
and every other non-pre-registered "hint" (session max |t| 1.99 across ~100 cells).

---

## 6. What survives of the pitch

The framing — *"crypto assets are exchange rates between digital economies; long
improving economies, short deteriorating ones, hedge the market"* — remains a good
pitch, and it now has an honest empirical spine: PRISM measured its breadth ceiling
(ENB 2.6), proved its signals survive hedged space at the rank level, identified
exactly why naive hedging destroyed PnL (unforecastable beta levels), and killed every
free construction-level shortcut with pre-registered tests and calibrated nulls. What
the thesis still lacks — per both our data and the entire published record — is a
demonstrated liquid-universe relative-value alpha source to put inside the
construction. Family D (relative fundamentals) is the last untested candidate
consistent with the "ceiling = data families" diagnosis, it costs $0, and it comes
with a pre-registered kill. That, plus the vintage-attribution fix that everything
else depends on, is the program.

## Sources

Internal: `docs/research/2026-07-02-presentation-feedback-expansion.md` (breadth/A&L
arc), `docs/research/ic_dispersion_pass{2,3}_summary.md`,
`docs/presentation/2026-06-28-factor-neutral-pooled-ml.md`, gate scripts
`residual_ic_gate.py` (+ results JSONs, scratchpad). External (key): Bhambhwani,
Delikouras & Korniotis (JIFMIM 2023); Cong, Li & Wang (RFS 2021); Liu, Tsyvinski & Wu
(JF 2022); Cakici et al. (IRFA 2024); IRFA 2024 anomalies replication; Keyrock "From
Locked to Liquidity" (2024); Binance Research low-float/high-FDV (2024); Kim SSRN
6632838 (2026, preprint); VisionTrack MN index (Galaxy); Fil & Kristoufek (IEEE Access
2020); Avellaneda & Lee (QF 2010) — closed 2026-07-02. Data probes: DefiLlama
(fees/DEX/TVL/stablecoins free; bridges/emissions 402), Coin Metrics community
(AdrActCnt 12, TxCnt 12, FeeTotNtv 8), Tokenomist (enterprise).
