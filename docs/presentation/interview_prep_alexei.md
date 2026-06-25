# Alexei Smirnov 30-min Technical Screen — Code-Grounded Prep

> **⚠️ READ [audit_interview_prep.md](audit_interview_prep.md) FIRST.** An overnight reproduction +
> adversarial audit found the documented headline numbers do **not** reproduce on current data, and
> surfaced a **universe selection lookahead** (the pipeline trades only 11 of 18 assets, chosen by
> end-of-sample IC — `pipeline_v4.py:699-701`). That is now the **#1 thing to volunteer**, and the
> §7/§11 headline numbers below are superseded by the audit's reconciliation table. Everything else in
> this doc still stands.

**Context:** Alexei = ex-Head of Systematic Trading, Balyasny. He watched the video,
read the slides/script, and will dig into the *actual calculations and code*. At most
4 teams advance to the PM round. Classmate's intel: he asks pointed questions and
flags **any obvious errors he sees**; goes into detail on fits / whether you rolled, etc.

**Meta-strategy (most important):** He rewards honesty and catches bluffs instantly.
For every question, the winning structure is:
1. State precisely what the code does (cite the file/formula).
2. If his framing doesn't fit PRISM, say so and reframe — *don't* invent an answer.
3. Volunteer the weakness before he finds it, then give the fix.

PRISM is a **directional regime-conditional multi-book signal router**, NOT an
equity-style beta-neutral stat-arb factor book. Several of his standard questions
(residualization, PCA risk model, Lasso/Ridge) assume the latter. Knowing where the
two worlds diverge is your biggest edge.

---

## ⚠️ FIX / KNOW BEFORE THE INTERVIEW (time-sensitive)

These are documentation-vs-code contradictions that will read as "what else is stale?"
if he opens the file and the docstring disagrees with the code.

1. **Cost sensitivity grid he explicitly asked for does not exist in the form he wants.**
   You have a 0/1/2/3× *multiplier* sweep (Sharpe 1.61→1.37→1.12→0.87), but he asked for
   an **absolute grid "starting at 5 bps and moving up."** Run it before the meeting
   (exact command in §7). This is a layup you can convert into a strength.

2. **`combiner.py` docstring says `ic_shrinkage_lambda = 0.20` is "the production default."**
   The real default everywhere is `0.0` (off). The docstring contradicts both the code
   signature and your S32 finding that *any* shrinkage destroys edge. Fix the docstring.

3. **CLAUDE.md conviction formula is wrong.** It says `|net_forecast|^0.5 × vol_stability^0.2`.
   The code (`conviction.py:112`) computes **`vol_stability^0.2` only** — the magnitude term
   was deliberately removed. Quote the code, not the doc.

4. **CLAUDE.md references `src/portfolio/absorption.py` (the PCA-flavored module). It does
   not exist in the repo.** Do not claim you have an absorption-ratio / PCA diagnostic. You
   don't. (See §9.)

5. **CLAUDE.md describes the old v3 4-book design (TFL/TFS/CTL/CTS) and `PanelSignal`/
   `AssetSignal` protocols.** The live code is **v4 3-book: TF / CT / FC**, and those
   protocol classes don't exist. If you reference the architecture, use the v4 names.

6. **Provenance / reproducibility caveat.** Per your own memory note, the canonical Windows
   data was lost; the Mac re-backfill has gaps. The cost-sensitivity JSON shows the 1×
   Sharpe at **1.37**, not the documented canonical **1.24**. If he asks you to reproduce a
   number live, or asks about your data: be upfront — *"the canonical run is a historical
   record; my current machine reproduces the structure/slope, not the exact level, because
   I lost the original dataset and re-collected with gaps."* Present **shape/robustness**,
   not headline levels, from current data.

---

## THE 11 POINTS

### 1. Cleaning of data outliers

**What the code actually does:** There is **no outlier detection or removal on raw data**
anywhere at ingestion — no winsorization, MAD filter, z-rejection, or clipping on raw
OHLCV / funding / on-chain before SQLite. `store.upsert` is a blind `INSERT OR REPLACE`.
The integrity checks that exist (`integrity.py`: gap report, volume sanity `<1M`, staleness
`<3d`) are **diagnostic-only — invoked by the `data qc` CLI, never gating the pipeline.**

The *only* protection is **downstream tanh saturation** in standardization:
`z = (x − μ)/σ; tanh(z/2)` caps any signal's own value at ±1 (`features.py`,
`signal_processing.py`). Some *derived* quantities are clipped (OI ROC `.clip(-5,5)`,
z-scores `.clip(-3,3)`).

**Gap policy** ("flag >2 days, don't interpolate") is *technically true by omission* — gaps
are detected (`integrity.py:42-84`, `max_gap_days=2`) and there's no interpolation code, but
nothing actively *excludes* a gapped asset either; the gap becomes NaN and is `fillna(0.0)`'d
at the portfolio layer. On-chain MVRV/NUPL is `ffill(limit=5)` (`features.py:286,303`).

**30-sec answer:** *"I don't remove outliers from raw data — I bound their influence. Every
signal is standardized and passed through tanh, which saturates, so a 10σ print and a 4σ
print both map to ~±1 — no single outlier can blow up a position. I have gap detection (>2
calendar days) and volume/staleness checks, but I'll be honest: those are diagnostic, they
don't gate the backtest. The known weakness is that my rolling mean/std are non-robust, so an
outlier still contaminates the moving moments of its neighbors for the window length. The
right fix is a rolling median + MAD before the tanh; I haven't measured the IC impact yet."*

**The trap / his likely follow-up:**
- *"A bad tick on BTC's high, 2× real — walk me through it."* → Flows unfiltered into
  Parkinson vol `ln(H/L)²`, inflates vol → **shrinks** the position (conservative direction),
  but that's luck, not design. No tick-level sanity gate.
- *"Rolling mean/std aren't robust — how do you know one outlier isn't poisoning 21 days?"*
  → Concede it. tanh caps the spike's own value, not its effect on the window's moments.

---

### 2. Cost assumptions for backtests

**What the code does:** Costs live in `src/portfolio/costs.py`, applied at return-accrual in
`pipeline_v4.py`. Model is **linear L1 turnover × per-asset bps**: `Σ |Δw_i| · c_i`
(`costs.py:83-89`). Headline Sharpe is **NET** of transaction cost + funding
(`pipeline_v4.py:413`: `port_ret − txn_cost + funding_pnl`).

Live cost table `DEFAULT_COST_BPS` (`costs.py:34-40`): BTC/ETH **10bps**, SOL/AVAX **25**,
LINK **40**, **all 13 others fall back to 20bps**. Slippage is **folded into the bps**, not a
separate term; no maker/taker split, no size/impact model.

**Funding cost on the short book is included** (`costs.py:92-138`): `|short notional| ×
annualized_funding / periods_per_year`, short-leg only (longs are spot → no funding).

**⚠️ Known error to own proactively:** the richer 18-asset `config.COST_BPS` table
(`config.py:214-224`, alts at 40-60bps) is **dead code — never imported.** So 13 of 18
traded assets are actually costed at the **20bps fallback**, under-costing the Phase-2 alts
by 20-40bps round-trip. The unit test only checks the 5 core assets, so it wasn't caught.

**30-sec answer:** *"Cost is linear in turnover — sum of |Δweight| times a per-asset round-trip
cost that bundles spread, taker fee and slippage. BTC/ETH 10bps, mid-caps 25, smaller alts up
to 40. Headline Sharpe is net of that plus short-leg funding carry. Two honest caveats: it's a
single linear coefficient — no market-impact or size-dependent term, which is only defensible
at my $10-25K AUM where positions are tiny vs perp depth; and I found that my richer per-asset
cost table isn't actually wired in, so my Phase-2 alts are currently costed at a 20bps fallback
rather than the 40-60 they should be. I'd fix that and it would modestly lower the alt
contribution."*

**Follow-ups:** *"Net of what exactly?"* → round-trip txn cost + short funding; NOT separately
net of borrow/margin beyond funding, slippage folded in. *"Maker or taker?"* → single blended
number, implicitly maker-leaning; no enforcement of maker fills.

---

### 3. Sharpe ratio computation

**What the code does — and the gotcha he'll probe:** there are **two different Sharpe
formulas** in the codebase and you should name this yourself.

- **Headline/reporting Sharpe** (`validation/benchmarks.py:157-159`): **geometric**,
  `(CAGR − rf) / ann_vol`, **rf = 5%**, `ann_vol = std × √52`. This is the 1.24.
- **CV/bootstrap/WFCV Sharpe** (`cpcv.py:89`, `bootstrap_ci.py`, `walk_forward.py`):
  **arithmetic**, `mean/std × √52`, **rf = 0**.

They land near each other but are different estimators.

**Annualization — the classic trap, answered cleanly:** **everything uses √52 (weekly), even
"daily mode."** Daily mode marks NAV day-by-day but **re-buckets daily returns into 7-day sums
before any Sharpe is taken** (`pipeline_v4.py:1062-1077`), so there is **no weekly-vs-daily
annualization inconsistency** in the reported number. `√252` appears only for an internal vol
diagnostic, never the headline. ("Daily mode" = NAV mark-to-market + CUSUM rebalance gating,
not the Sharpe sampling frequency.)

**CIs:** stationary bootstrap (Politis-Romano, `block_length=6` weeks, 10k reps,
`bootstrap_ci.py`), reported as a supplementary diagnostic, not a gate.

**30-sec answer:** *"Weekly returns, net of cost, annualized with √52. My reporting Sharpe is
geometric — CAGR minus a 5% risk-free over annualized vol — while my cross-validation paths use
the arithmetic mean/std form with rf=0; they're close but I want to be clear they're two
estimators. Even in daily mode the Sharpe is computed weekly: I aggregate daily returns into
7-day buckets first, so there's no √252-vs-√52 inconsistency. I report a stationary-bootstrap
95% CI alongside the point estimate because a single path is nearly meaningless at ~200 weekly
obs."*

**Follow-up:** *"Geometric or arithmetic, what rf?"* — answer above; note rf=5% in the headline
slightly *understates* it vs the crypto-standard rf=0.

---

### 4. Lookahead bias (his highest-value question — and your best story)

**The headline (own it as a *find-and-fix*):** In S32 you caught a real leak. Daily mode used
`compute_book_ic_weights` (`combiner.py:30`) — a **single full-sample Spearman IC** per
book×asset used to route capital at *every historical date*, i.e. 2024's IC decided 2022's
weights. Its own docstring admits it's an IS diagnostic. You replaced it with
`compute_rolling_book_ic_weights` (`combiner.py:95`): **expanding window, monthly refit
(`refit_freq=21`), causal** — IC at date *t* uses only `[start, t]`, burn-in until 90 obs,
forward-filled between refits. CLAUDE.md quantifies the leak as **+38% inflated IS Sharpe.**

**Be precise about the IC label (he'll test this):** the forward return uses `.shift(-h)` —
that is *intentional, it's the label you're predicting* (`book_diagnostics.py:89-93`:
`rolling(h).sum().shift(-h)` correctly maps the return over `(t, t+h]` back to t). The signal
never sees `t+h`. The leak was *never* the alignment — it was the **windowing of the IC
estimate**. The same IC function is used in both modes; causality comes from the slice you hand
it.

**Other vectors — audited clean:**
- HMM: rolling 504-day window, monthly refit, standardized with **training-window stats only**
  (`hmm.py:252-316`) — causal.
- Signal z-scores: `.shift(1)` before EWMA mean/std (`signal_processing.py:36-39`) — causal.
- Signal shifts: `.shift(21)` past momentum, `.shift(1)` prior close; only forward *targets*
  use `.shift(-h)`. Correct directions.
- Universe: point-in-time, quarterly review ≤ t, per-asset eligibility dates (`universe.py`).
- Portfolio return application: `period_mask = (returns.index > dt)` — strict `>`, no same-bar
  leak (`pipeline_v4.py:397`).

**⚠️ The leak you MUST volunteer (he will find it):** **Walk-forward CV still leaks.** Per
`walk_forward.py:13-16`, the HMM and IC weights are fit over `[train_start, test_end]` per
fold — so the "3/3 positive OOS folds" is **not a clean OOS test**; the regime and IC-routing
models see the test window. The backtest/sizing is OOS but those two fitted components aren't.
Disclose this as a known limitation with a clear fix (refit per-fold on train only).

**30-sec answer:** *"This is the area I worked hardest on. In S32 I caught a real lookahead bug:
my book-routing weights were computed from a full-sample information coefficient, so future IC
was deciding past allocations — it was inflating in-sample Sharpe by about 38%. I replaced it
with an expanding-window IC, refit monthly, causal by construction. I want to be precise that
the forward-return shift in my IC is the label, not a leak — the signal never sees the future;
the bug was purely in how I windowed the IC estimate. My HMM is also rolling with
training-window standardization, signals are shifted correctly, and the universe is
point-in-time. The one place I still leak is walk-forward: I fit the HMM and IC weights over the
full train-plus-test range per fold, so those folds aren't clean OOS — I should refit them
per-fold on train only, and I'd present the 3/3 result with that caveat."*

---

### 5. Feature construction — cross-sectional

**What the code does:** Normalization is a **two-path system** and the distinction is the
whole answer (`signal_processing.py`):
- **`ts_standardize` (time-series, own history):** EWMA z-score over one asset's history,
  `span=252`, with `.shift(1)` (causal). Used for TSMOM, funding levels, etc.
- **`xs_standardize` (cross-sectional):** `panel.sub(mean(axis=1)).div(std(axis=1))` — mean/std
  **across assets at each date**, then clip [−3,3]. This is the classic cross-sectional z-score;
  it **demeans the cross-section**.

**XSMOM** = 21-day log-return panel, cross-sectionally z-scored (`tf.py:114`). **Caveat to
volunteer:** XSMOM's prior weight is **0.0 — it's ablated out** (added cross-book correlation,
near-zero IC). The live cross-sectional features are `btc_leadlag`, `breadth`, `vol_dispersion`.

**Is it dollar/market-neutral? No.** Per-feature XS standardization demeans each *feature*, but
the book output and net portfolio forecast are **not** cross-sectionally demeaned — final step
is per-asset `tanh(composite/2)` then a weighted sum across books. PRISM is **directional,
net-long-biased**, not cross-sectionally neutral. (See §8.)

**30-sec answer:** *"I keep cross-sectional and time-series standardization strictly separate.
Trend and funding-level features are z-scored against each asset's own history with a causal
EWMA; cross-sectional features — relative momentum, breadth, vol dispersion — are z-scored
across assets at each date, which demeans the cross-section. I deliberately don't mix them,
because XS-standardizing a trend signal would strip the common move that IS the signal. One
honesty point: my textbook cross-sectional momentum is actually weighted to zero — it didn't
survive my diversity screen — so the cross-section is carried by BTC lead-lag and breadth, which
are more market-state than pure relative-value."*

**Follow-up:** *"Point-in-time or pooled z-score?"* → point-in-time (`axis=1` per date). *"N=5
early, 18 late — XS std with 5 names is noisy?"* → concede: no min-N guard on `xs_standardize`;
thin cross-section makes the std noisy; universe is point-in-time so no survivorship, but small-N
XS noise is real.

---

### 6. Joining data between datasets — which identifiers

**What the code does:** **No SQL cross-join.** Each source table is queried independently and
joined in pandas by **index alignment (`.reindex`)**. Effective join key = **(symbol, date)**
where `date` is a **UTC-floored ISO string `'YYYY-MM-DD'`**.

**Identifiers — sound:** canonical key is the bare PRISM symbol (`"BTC"`). Per-source maps in
`config.py` translate outbound (`YF_SYMBOL_MAP`, `GATE_SYMBOL_MAP`, `CM_SYMBOL_MAP`,
`KRAKEN_SYMBOL_MAP`), and fetchers **write the canonical symbol back** into the `symbol` column
before storage. Handles real identity traps, e.g. `UNI → UNI7083-USD` (plain `UNI-USD` is a
delisted pre-Uniswap ticker — a genuine survivorship/identity hazard you caught).

**Timezone alignment:** everything is **floored to a UTC calendar day** (`gate.py:33-39`
normalizes Gate's epoch to UTC midnight string; yfinance tz-stripped; CM date-stringified). So
**intraday time is discarded, not reconciled** — fine for a weekly Friday rebalance, would be a
lookahead/staleness risk if you ever went intraday. Portfolio causality is clean (`> dt`).

**⚠️ Known fragility to own:** string-index vs `DatetimeIndex` dtype mismatch is a
**repeatedly-patched silent-failure class.** Documented at `pipeline_v4.py:546-553`: a naive
`t in index` membership check silently returned False for every day because a date-string didn't
equal a `Timestamp`, collapsing regime-conditional CUSUM to unconditional **with no error**.
Patched with explicit `pd.Timestamp` coercion, but the honest takeaway is the index dtype isn't
enforced at a boundary.

**30-sec answer:** *"Everything keys on a canonical asset symbol plus a UTC calendar date. I
normalize each vendor's ticker to a clean symbol — including traps like UNI, where the obvious
ticker is a delisted pre-fork token — and I write the canonical symbol back before storage. The
join itself is pandas index alignment on a UTC-floored date string; I throw away intraday time
rather than reconcile it, which is safe for a weekly rebalance because a forecast at t only earns
returns strictly after t, but would leak if I went intraday. The fragility I'll flag is dtype: I
mix date-strings and Timestamps, and that bit me once — a membership check silently failed and
collapsed my regime-conditional logic to unconditional with no error. I patched it but I should
enforce one canonical index type at the feature boundary and assert it."*

---

### 7. Cost sensitivity grid (5 bps and up) — DONE, results below

**The absolute flat-bps grid he asked for** — generated by
`scripts/presentation/cost_grid_absolute.py` (flat round-trip cost applied uniformly to all 18
assets via `cost_bps_overrides`, holding `combined_e2_bv26` fixed, books computed once). Output
in `docs/presentation/data/cost_grid_absolute.json`:

| flat round-trip | Sharpe | CAGR | MaxDD |
|---|---|---|---|
| 0 bps (frictionless) | 1.607 | 40.4% | −18.7% |
| 5 bps | 1.541 | 38.4% | −18.7% |
| 10 bps | 1.476 | 36.4% | −18.7% |
| 15 bps | 1.410 | 34.5% | −18.7% |
| 20 bps | 1.344 | 32.6% | −18.7% |
| 25 bps | 1.277 | 30.7% | −18.7% |
| 30 bps | 1.211 | 28.8% | −18.9% |
| 40 bps | 1.077 | 25.2% | −19.7% |
| 50 bps | 0.941 | 21.7% | −20.4% |

**Slope ≈ −0.133 Sharpe per +10bps · breakeven (Sharpe→0) ≈ 121 bps.** Sanity check: a flat 20bps
(≈ your production average) gives Sharpe 1.344, consistent with the multiplier sweep's 1× = 1.37.
This is on Mac re-collected data — present the **slope and breakeven**, not the absolute level.

**Why the slope is steeper than the old multiplier sweep's −0.05:** the multiplier scaled the
*tiered* table (BTC/ETH only 10bps), so the average bps moved less per "×". The flat grid moves
*every* asset's cost together, so −0.13/10bps is the honest marginal sensitivity. Both agree on
breakeven ≈ 6× production (~120–138 bps).

**30-sec answer:** *"You asked for an absolute grid rather than a multiplier, so I ran a flat
round-trip cost across all assets from 0 to 50 bps. Sharpe falls about 0.13 per extra 10 bps and
hits zero around 120 bps — roughly six times my ~20 bps production average. At a flat 20 bps I'm
at 1.34, which ties out with my tiered model; at double that I'm still above 1.0. I'd point you at
the slope and the breakeven rather than the level, because this is on a re-collected dataset."*

---

### 8. Residualization — "how did you do it?"

**Plain answer: PRISM does NO factor-model residualization. None.** No regression of a
signal/return on market/sector/size factors with the residual retained. Repo-wide grep: zero
hits for beta-neutralization, market-neutral, or residual regression. **Say this directly — do
not let him assume otherwise.**

**The conflation trap — "BTC lead-lag":** it is the **opposite** of beta-neutralization. It
takes BTC's own 7-day return and **broadcasts it as a long predictor onto every alt** (BTC gets
0) — `tf.py:116-130`. It *adds* BTC's momentum as a feature, it doesn't *remove* BTC's beta.
Be explicit; this is exactly where he might assume residualization.

**The "orthogonality gate" is a SELECTION gate, not residualization.** If a new signal's rolling
IC correlation with an existing one exceeds |0.70|, you **drop the whole signal** (e.g.
`funding_magnitude` removed at r=−0.951, `fc.py:14-17`) — done once, by hand, at design time.
Residualization keeps the orthogonal *component*; your gate keeps or drops the *whole signal*.
Different operations.

**No portfolio-level neutralization** — only caps (gross 2.0×, net ±20%, per-asset ±30%). PRISM
**carries net market (BTC) beta** by design.

**30-sec answer:** *"I should be upfront: I don't residualize in the regression sense, and the
'BTC lead-lag' name is a place people assume I do — it's actually the opposite, I feed BTC's
return in as a predictor for alts rather than hedging it out. The reason is structural: crypto is
dominated by a single factor, BTC, and at a $10-25K retail account with no clean short borrow I'm
not running a beta-neutral book. Instead of residualizing I control redundancy two ways — a
design-time gate that drops a signal if its IC correlation with an existing one exceeds 0.7, and
regime-plus-IC routing that decides which book to trust per asset. The tradeoff I accept is net
BTC beta; I size it with vol-targeting and a stress exposure-scalar, but I don't hedge it
directly. That's a real limitation, not a feature."*

**Follow-up:** *"So you carry beta — how do you control it?"* → no explicit beta target; indirect
via vol-targeting (15% ann.), gross cap 2.0×, regime exposure scalar cutting gross in stress.
Concede no direct hedge.

---

### 9. Risk model assumptions — PCA?

**Plain answer: NO PCA. No factor risk model.** Grep for PCA / eig / sklearn.decomposition /
factor covariance = **zero hits.** **The `absorption.py` module CLAUDE.md describes does not
exist** — do not claim a PCA-flavored diagnostic.

**What the risk model IS** (Carver/AHL-style vol-targeting, `constructor.py`):
- **Position sizing:** `forecast × conviction × vol_target / (vol × div_mult)` where
  `div_mult = √(N / (1 + (N−1)ρ))` — a **correlation-adjusted** diversification divisor (NOT
  bare √N; reduces to √N at ρ=0), with `ρ≈0.5` for crypto.
- **Vol:** Parkinson OHLC estimator, **15% annualized target.**
- **Ledoit-Wolf:** applied to the correlation matrix — but you **only extract one scalar from
  it**, the average off-diagonal correlation, used (a) as ρ in the divisor and (b) as a de-risk
  trigger that scales weights down (floor 0.5×) when avg corr > 0.85. **Not** a covariance for
  mean-variance optimization.
- **Caps:** gross 2.0×, net ±20%, per-asset ±30%. Drawdown convex scaling + circuit breakers
  exist in `risk.py` but are **dormant** (`enable_risk_manager=False`).

**30-sec answer:** *"I have a risk *control* model, not a factor risk model — and I want to be
clear about that distinction. Ex-ante, every position is vol-targeted to a 15% annualized
portfolio target using a Parkinson estimator, with a diversification divisor that's corrected for
crypto's high pairwise correlation rather than the naive √N, plus hard gross, net and per-asset
caps. I use Ledoit-Wolf, but honestly only to get a well-conditioned average correlation out of a
short, noisy window — not a full covariance. What I deliberately don't have is a PCA or
Barra-style factor model: with 18 names that are 0.5-0.8 correlated and 30-60 day windows, one
principal component is just 'crypto beta' and everything below it is unstable, so I shrink to a
scalar instead of pretending to estimate factor structure."*

**Follow-ups:** *"So you don't have a real risk model?"* → use the "control model, not factor
model" framing above. *"Why Ledoit-Wolf if you only take avg correlation?"* → concede it's a
heavy tool for a scalar; it stabilizes the de-risk trigger; a fair next step is a min-variance
overlay using the full shrunk covariance. *"How would you add a factor model?"* → single-factor
BTC-beta first (data says one PC dominates), PCA only if PC2/PC3 prove stable OOS.

---

### 10. What do the Lasso/Ridge parameters mean?

**Plain answer: PRISM uses NO Lasso, Ridge, or ElasticNet — no penalized regression at all,
because it does no return-forecasting regression.** Signals are hand-constructed and combined by
IC-weighted regime routing, not fit. "Lasso vs Ridge" is category-mismatched: there are no
regression coefficients to penalize. **Say that, then pivot to the shrinkage you DO use.**

**The Ridge-analogue you DO use — James-Stein IC shrinkage** (`ic_weighting.py`, ACTIVE):
shrinks **IC-based weights toward uniform**, `w* = (1−λ)·w_raw + λ·(1/N)`, with
**λ=0.30 within-book, λ=0.20 cross-book**, fixed from literature (not tuned on the backtest).
Rationale: 63-day-window IC has SE ~0.03-0.05; shrinking toward 1/N improves OOS stability.
Same bias-variance trade as Ridge — applied to allocation weights, not betas.

**`ic_shrinkage_lambda` (S32, default 0.0 = OFF):** a *second* JS shrinkage on the per-asset
book-routing weights. Defaulted off because **any λ>0 destroys edge** (Sharpe 1.24→0.24 at 0.05).
**Why (be precise — he'll dig):** the routing weights ARE the alpha — the strategy's only edge is
deciding *which book to trust for which asset*. Shrinking them toward uniform 1/3 averages the
three books together, which is mathematically close to deleting the regime/IC conditioning.
Unlike Ridge on a feature matrix (shrink coefficients → bias for variance, usually helps), here
the "coefficients" are the hypothesis itself.

Also: HHI penalty (`constructor.py`, default 0.0, off); a **dormant** L2 logistic
(`bet_sizing.py`, C=1.0, unwired — concede it's built-but-not-in-production if pushed). The
`alpha[1]` in `tf.py` is a **GARCH ARCH coefficient**, not a regularization alpha (and weighted 0).

**30-sec answer:** *"There are no Lasso or Ridge parameters — I don't fit a return-forecasting
regression, so there are no coefficients to penalize. The books are hand-built signals combined by
regime-conditional, IC-weighted routing. Where I do have noisy estimated quantities — the IC
weights that route authority across books and features — I regularize them with James-Stein
shrinkage toward uniform, λ=0.3 within-book and 0.2 cross-book, fixed from literature so I don't
inflate my trial count. There's a second shrinkage knob on the cross-book routing weights that I
ablated to zero, because those weights ARE the alpha — shrinking them to equal-weight literally
averages my three books together and collapses the strategy; Sharpe drops from 1.24 to 0.24 at
λ=0.05."*

**Follow-up:** *"Shrinkage helps everywhere else — it killing you here smells like overfitting."*
→ Strong honest answer: "Fair. The distinction is *what's* shrunk: within-book feature weights are
noisy estimates where uniform is a sane prior, so shrinkage helps; the cross-book routing weights
encode the thesis that regimes have different edges — shrinking them isn't regularizing an
estimator, it's deleting the hypothesis. That said, a cliff that steep (1.24→0.24 at λ=0.05) is
itself a fragility signal I'd want to stress-test before trusting OOS." (Conceding the fragility is
the credible move.)

---

### 11. How did you CV / hyperparameter tuning?

**The validation stack:**
- **CPCV** (`cpcv.py`): N=6 groups, k=2 test → C(6,2)=15 paths, **purge=1, embargo=2** weeks.
  (Honest: purge is thin — 1 week before each test block with a 7-day IC horizon.)
- **PBO** (`pbo.py`): threshold **<0.30** (conservative vs literature 0.50). **Honest: this is a
  home-grown *approximation*, not canonical Bailey-López-de-Prado CSCV** — you randomly bisect the
  15 path-Sharpes 8× with a position-index IS→OOS map, not the C(S,S/2) submatrix construction.
- **DSR** (`dsr.py`): deflates for trial count, `E[max SR] = σ_SR·√(2·ln N)`. **Honest: the CLI
  defaults to `--trials 1` → zero deflation;** the documented n≈147 must be passed manually.
- **WFCV** (`walk_forward.py`): 3 expanding folds — **but leaks HMM/IC fit into test** (see §4).

**⚠️ The central tension he WILL press — answer it head-on:**
- Template weights and signal horizons **are fixed from theory** (`regime/templates.py`, locked).
- **But portfolio-construction hyperparameters WERE swept** in autoresearch — the v5 config is
  literally named `combined_e2_bv26` (a tuned base), and `autoresearch/results.tsv` logs **184
  experiments.** That is real overfitting surface.
- **PBO = 0.375 FAILS your own 0.30 bar** (passes the standard 0.50). CLAUDE.md calls it
  "structural" (bull-IS / bear-OOS regime mismatch). **Don't assert "structural" as settled
  fact** — it's a hypothesis adopted after 27 experiments failed to move it.

**30-sec answer:** *"Two classes of parameters. Template weights, signal horizons and the
shrinkage lambdas are fixed from theory and literature — never tuned on the backtest, deliberately,
to protect the trial count. But my portfolio-construction hyperparameters — vol target, CUSUM
thresholds, rebalance cadence, IC curation — were selected by sweeps in my autoresearch harness,
and I logged on the order of 150-180 experiments. That's genuine overfitting surface, which is
exactly why I run a deflated Sharpe with an explicit trial count and why I treat my failed PBO as a
live concern rather than explaining it away. My PBO is 0.375 against my own 0.30 threshold — it
passes the standard 0.50 bar. I believe it's regime-composition driven, bull in-sample and bear
out-of-sample, but I can't fully rule out overfitting — and that's precisely why this is still
paper trading with zero live capital."*

**Follow-ups:** *"Real CSCV or approximation?"* → approximation, concede it. *"184 experiments but
147 trials — how did you count?"* → the delta is discards and single-signal IC screens vs full
portfolio configs; concede this counting is a judgment call and the weakest link in the overfitting
defense. *"You failed PBO — why are you still here?"* → fail own 0.30, pass standard 0.50;
hypothesize regime mismatch; can't prove it's not overfitting → which is why no live capital.

---

## CHEAT SHEET — file:line citations to drop

| Topic | Cite |
|---|---|
| Standardization / tanh | `signal_processing.py:19` (TS EWMA), `:43` (XS demean) |
| Outlier gap policy | `integrity.py:42-84` (max_gap=2) — diagnostic only |
| Cost model | `costs.py:34-40` (table), `:83-89` (Σ|Δw|·c), `:92-138` (funding) |
| Dead cost table | `config.py:214-224` (never imported) |
| Net Sharpe accrual | `pipeline_v4.py:413` (`port_ret − txn_cost + funding_pnl`) |
| Headline Sharpe (geo, rf=5%) | `benchmarks.py:157-159` |
| CV Sharpe (arith, rf=0) | `cpcv.py:89-93` |
| Daily→weekly bucketing | `pipeline_v4.py:1062-1077` |
| IC lookahead fix | `combiner.py:30` (leaky), `:95` (causal expanding) |
| Fwd-return label | `book_diagnostics.py:89-93` (`rolling(h).sum().shift(-h)`) |
| HMM causal | `hmm.py:252-316` (train-window standardization) |
| No same-bar leak | `pipeline_v4.py:397` (`returns.index > dt`) |
| WFCV leak (disclose) | `walk_forward.py:13-16` |
| XSMOM ablated to 0 | `tf.py:58,114` |
| BTC lead-lag (feature) | `tf.py:116-130` |
| Orthogonality gate | `fc.py:14-17` (drop signal at |r|>0.70) |
| Sizing / divisor | `constructor.py:114-129,191-201` (√(N/(1+(N−1)ρ))) |
| Ledoit-Wolf scalar | `constructor.py:259-378` |
| James-Stein IC shrinkage | `ic_weighting.py` (λ 0.30/0.20) |
| ic_shrinkage_lambda off | `combiner.py:95-274` (default 0.0) |
| Conviction (actual) | `conviction.py:112` (`vol_stability^0.2` only) |
| CPCV purge/embargo | `cpcv.py:64-86` (purge=1, embargo=2) |
| PBO approximation | `pbo.py:48-66` |
| DSR | `dsr.py:70-90` (CLI default trials=1) |

## The three things he's most likely to actually catch
1. **Under-costed alts** (dead `config.COST_BPS` → 20bps fallback). Volunteer it (§2).
2. **CPCV doesn't retrain per fold + PBO isn't real CSCV** (validation deep-dive below). Volunteer it.
3. **PBO fails your own bar** and "structural" is a hypothesis, not proof. Don't oversell (§11).

If you proactively raise these before he digs, you flip your biggest liabilities into evidence of
exactly the disciplined, self-skeptical research mindset he's screening for.

---

## VALIDATION DEEP-DIVE (read this twice — most likely to be probed line-by-line)

I read the actual validation code. Four things matter more than the summary view, and a quant of
his caliber will see them if he opens the files. Each is framed as the honest answer that turns a
potential "gotcha" into a credibility win. The classmate's note — *"fits whether you rolled, he'll
go into detail"* — means **"did you retrain per fold?" is near-certain.** Have this cold.

### A. Your CPCV does NOT retrain per fold — it's subsample stability, not cross-validation

`run_cpcv` (`cpcv.py:283-291`) takes the **already-computed** `weekly_returns` series and computes
Sharpe on each of the 15 test-block index sets. Look at line 288: `for train_idx, test_idx in
splits:` — **`train_idx` is never used.** Nothing is trained on the train fold. So "CPCV 15/15
positive" actually means: *every one of the C(6,2)=15 ways to pick 2 of 6 contiguous time-blocks
has positive Sharpe* — i.e. **no third of your timeline carries the whole result.** That is a real
robustness statement, but it is **weaker than out-of-sample generalization**, because there is no
model being tested on unseen data — the positions were generated once over the full history.

**Honest answer (have this verbatim-ready):** *"I want to be precise about what my CPCV does and
doesn't show. My positions are generated once over the full history, and CPCV then resamples the
realized return stream across all 15 combinations of two-of-six time blocks, with purge and
embargo at the block edges. So '15/15 positive' is a subsample-stability result — no third of my
timeline is responsible for the edge — not a statement that a model retrained on each train fold
generalizes. For true per-fold retraining I rely on my walk-forward, which does re-run the entire
pipeline per fold. I should call my CPCV 'combinatorial subsample stability' rather than imply
it's full nested CV."*

### B. Your PBO routine is NOT canonical CSCV — don't lean on the 0.375

`compute_pbo` (`pbo.py`) is fed `path_sharpes` = the **15 CPCV path-Sharpes of a single config.**
Canonical Bailey-López de Prado CSCV needs an **N-configurations × T-periods performance matrix**
and measures how often the best *in-sample configuration* underperforms OOS — it's about
**selection across competing strategies.** With one config there is nothing to select among. Worse,
the IS→OOS mapping (`pbo.py:59-66`) takes `argmax` of a random 7-element IS subset and indexes the
*same ordinal position* into a different random 7-element OOS subset — those positions correspond
to unrelated paths, so the mapping is meaningless. **PBO=0.375 is essentially measuring the
symmetry/noise of the path-Sharpe distribution, not overfitting.**

**Honest answer:** *"My PBO implementation is a simplification I wouldn't defend as true CSCV. It
operates on one config's CPCV path-Sharpes rather than a matrix of competing configurations, and
its in-sample-to-out-of-sample mapping is a positional heuristic, not a real config correspondence.
So I don't actually lean on the 0.375 as a PBO number — and it fails my own threshold anyway. My
genuine overfitting controls are three: parameters fixed from literature rather than tuned, a
deflated Sharpe with an explicit trial count, and the fact that this is paper-only with zero live
capital. A proper PBO would mean logging the full performance matrix across every configuration I
tried in autoresearch and running canonical CSCV on that — which I haven't built, and should."*

> This is the single highest-leverage honest admission in the whole interview. Saying it *first*,
> unprompted, signals you understand CSCV better than the score does — exactly what he's screening
> for. Claiming "PBO 0.375" as a real number and getting caught is the opposite.

### C. DSR — the deflation rests on two judgment calls; the trial count is the soft spot

`dsr.py`: `E[max SR] = sharpe_std · √(2 ln N_trials)` (line 71), then `DSR = (SR − E[max]) / SE`
with a non-normality-adjusted SE (lines 78-81), `p = 1 − Φ(DSR)`. Two inputs are assumptions, not
measurements: **`n_trials`** (CLI default is `1` → *zero deflation*; the documented n≈147 must be
passed manually) and **`sharpe_std`** (default `1.0`, the dispersion of Sharpe across trials).

**Honest answer:** *"My deflated Sharpe depends on two things I have to assert: the number of
trials and the cross-trial Sharpe dispersion. I logged on the order of 150-180 experiments in
autoresearch, used ~147 as the trial count, and a unit Sharpe-std. At those inputs it passes,
p≈0.004. The honest soft spot is the trial count — the gap between 184 logged experiments and 147
counted trials is discards and single-signal IC screens versus full portfolio configs, and that
classification is a judgment call. If you push n toward 200 it still passes; I re-check DSR before
exceeding 300."*

### D. WFCV — the closest thing to true OOS, with one nuance to state honestly

`run_walk_forward_cv` (`walk_forward.py`) **does** re-run the full pipeline per fold
(`_run_single_fold` calls `run_v4_pipeline` with a FeatureStore scoped to `[train_start,
test_end]`), extracts only test-period returns, and the deck runs it with `combined_e2_bv26`
(`enable_daily_mode=True` → **causal expanding-window IC + causal rolling HMM**). So at each test
date the IC/HMM only used data up to that date — making each fold genuinely sequential.

The nuance: the docstring (`walk_forward.py:13-16`) carries a **leak note** saying HMM/IC are "fit
on the full `[train_start, test_end]` range per fold." That note predates the S32 causal-IC fix and
is now largely conservative — the daily-mode IC is causal. But the FeatureStore *does* span the
full fold range, so a pristine version would scope each fold's store to physically exclude test
data. **Don't claim "perfectly clean OOS"; claim "sequential, causal, near-OOS with one
belt-and-suspenders improvement outstanding."**

**Honest answer:** *"My walk-forward re-runs the entire pipeline per fold on an expanding window
and scores only the unseen test year — and because my IC routing and regime model are both causal,
the values at a test date use only prior data, so it's genuinely sequential. I'll flag one thing:
my own docstring has a leak note from before I made the IC causal, and although the routing is now
causal, the feature store still spans the full fold range. The airtight version scopes each fold's
store to exclude test data outright — I'd treat my folds as near-OOS, not pristine, until I close
that."* (If asked the result: 4/4 folds positive on 18 assets, but **lead with the method honesty,
not the score**, and label the partial 2026 fold as partial.)

### Validation cheat sheet — the chain of honest claims, strongest to weakest
1. **Bootstrap CI** (stationary, 6wk blocks) — clean, in-sample dispersion. Lower bound > 0.4. ✅
2. **WFCV** — sequential, causal, near-OOS; per-fold pipeline refit. Strongest generalization
   evidence. State the FeatureStore-scoping caveat.
3. **CPCV** — combinatorial *subsample* stability (no per-fold retrain). "No third of the timeline
   carries it." Don't call it full CV.
4. **DSR** — passes at n≈147; trial-count classification is a judgment call.
5. **PBO** — simplified, not true CSCV; fails own 0.30 bar; **don't lean on it.** Overfitting
   defense rests on 1-4 plus literature-fixed params plus paper-only status.
