# PRISM Deck — Narration Script (teleprompter)

Voiceover for `PRISM_alpha_research.pdf` (23 pages). **Narrate slides 1–14; slide 15 stays up for Q&A; appendix (16–23) silent.**
≈ 1,850 spoken words. Pace model: ~160 wpm on most slides, with slides 7, 10 and 11 delivered
deliberately slower (~135 wpm — they carry the core mechanism, the headline, and the bear-year
evidence). That finishes ≈ **12:00**, leaving ~1:00 of slack inside the 13:00 speaking budget and a protected
**2:00 for Q&A** in the hard 15-minute slot.
Pace checkpoints: **slide 6 by ~3:30 · slide 10 by ~7:25 · slide 13 by ~10:35 · done by ~12:00.**
(The learned-layer slides now live in the appendix — bring them up in Q&A, not in the talk.)

**Register: formal, first-person research presentation** — measured and precise; numbers read as
ordinary numerals ("a Sharpe ratio of 0.80"). All performance metrics are on arithmetic (simple)
returns, **net of the $1MM size-aware cost model**, in-sample unless I say otherwise; every bitcoin
buy-and-hold comparison is paired with the S&P 500.

**Framing discipline — read this before delivering.** The audience is a handful of quant PMs at top
funds; this is a research showcase and near-pitch — the goal is an interview or offer, and **the
rigor is the pitch**: to this room, an honestly-hedged 0.80 is worth more than an inflated 2.0.
The center of gravity is the *research process*
and the *diversification character*, **not** a Sharpe headline. At ~332 weekly observations the Sharpe
standard error is roughly 0.4, so the strategy's **0.80**, bitcoin's **0.82** and the S&P's **0.85**
are statistically indistinguishable. I do **not** claim to beat the benchmarks on risk-adjusted return.
What is robust is the *character*: near-zero beta, a third of bitcoin's drawdown, and a positive
out-of-sample result through the 2022 bear. Lead with that.

**Anchor numbers (don't flub):** Sharpe **0.80** net of $1MM cost, **0.88** total-economic w/ idle-cash carry (gross 1.03) · BTC **0.82** · SPY
**0.85** · MaxDD **−25%** (BTC −77%) · |β| **< 0.1** full-sample (per-fold noisier, up to 0.17) · n=**332** wk · 25-asset universe (18 traded) · 2020–2026 ·
WFCV **4/5** folds positive, mean **0.66** (2022 **+0.92** vs BTC −1.51; 2026 H1 **−0.05**) ·
bootstrap 95% interval **lies above zero** · CPCV **13/15** · Jensen α **+17.4% / +20.1%** vs BTC/SPY
(p≈0.11, **n.s.**) · Q5−Q1 **+1.30%/7d** (t≈2.96, **sig.**) · **99.8%** idiosyncratic · turnover
**~15× one-way** (~24-day hold) · per-book IC ≈ **0.05**, ρ ≈ **0.10**, ~**1,300** bets/yr, ceiling ≈
**1.8** · ML sleeve ρ ≈ **0.02**, blend **1.00** vs books **0.74**, **3/5** folds.

**Delivery note.** Register is a quantitative researcher stating findings, not a pitch. Avoid
"I'll be honest/transparent/clear that..." framing — just state the finding; state hedges and
caveats directly, without narrating your own candor. Minimize "X, not Y" contrast constructions;
use them only where the contrast itself is the informative content (e.g. "excluded rather than
filled" describes an actual implementation choice), not as a rhetorical closer. The phrase "not a
Sharpe-beating alpha" (or an equivalent) appears exactly once, on slide 10 — do not repeat it
elsewhere in the deck or the script. Detail trimmed from the script for time (84-day MVRV window,
the VWAP execution replay, the cost ladder detail, FF5/PCA variance shares, the ML pipeline stages)
stays on the slides and in the cue-card landmines — give it in Q&A, not in the talk.

**Cues:** `[advance]` = change to this slide · `(pause)` = brief beat · `(slow)` = deliberate pace,
~135 wpm — do not rush these slides. Timestamps are approximate.

---

**[SLIDE 1 · Title]** `~0:00`
My name is Drew Verzino — incoming Baruch MFE, computer science from Georgia Tech. This is PRISM,
a regime-conditional, three-book cryptocurrency long-short strategy I designed, built, and
validated end to end, working alone — data lake to validation suite. I'll cover the thesis it
trades, how it's built, and — for most of the time — how it was tested.

**[SLIDE 2 · The three books]** `~0:20` [advance]
The strategy rests on three documented behavioral edges, one per book. Investors under-react to
confirmed information, so trends persist — the trend book rides them, on about a two-week horizon.
Investors over-react at extremes, in forced selling and in euphoria — the contrarian book fades them,
on a three-week horizon. And leveraged longs pay a funding fee roughly nine days in ten — the carry
book collects it, no directional view, on a one-week horizon. Each is established in the published
literature, cited here and in the appendix — not my discoveries. The contribution is the
regime-routed combination. I measured, rather than assumed, what makes a combination worthwhile: the
average pairwise correlation across the three books is about one-tenth, so they diversify one
another. Each edge is weak alone, and each is strongest in a different market state. PRISM is a diversifier by construction, with near-zero beta
to bitcoin and the S&P.

**[SLIDE 3 · The system, end to end]** `~1:20` [advance]
The whole system in one view: a point-in-time data estate feeds three signal books and a regime
classifier; a combination layer routes each book's view by regime; sizing scales to a constant risk
target; and the output is weekly, roughly dollar-neutral target weights. One invariant holds across
every stage — strict causality: nothing in the pipeline sees information that wasn't available at
the moment of the trade. That constraint is enforced in code at every layer, not reviewed after
the fact. The next two slides open up the first box — the data, and how features
earn their way in.

**[SLIDE 4 · The data estate]** `~2:00` [advance]
The universe is instrument-defined: twenty-five candidates have perpetuals tradable from a US
retail account, and a per-asset information-coefficient screen admits eighteen. From there, every
dataset was collected to satisfy a measurement requirement, and each requirement follows from
a hypothesis the strategy trades. Trend requires evidence that new capital is confirming a move —
prices, open interest, breadth. The contrarian book requires evidence that selling is forced rather
than fundamental — on-chain valuation from Coin Metrics, funding and liquidations from the
exchanges, implied volatility from Deribit. Carry requires the funding cross-section. And execution
required its own collection: a five-minute intraday lake with order-book depth, built in-house,
because realistic cost data at this scale is not commercially available. Twelve free public sources
feed one point-in-time store — gaps excluded rather than repaired, nothing derived persisted, every
ingestion logged and dated. There are known gaps: on-chain coverage reaches twelve of the
eighteen assets, and vendor histories are snapshots rather than archives — both noted in the
appendix inventory.

**[SLIDE 5 · Feature engineering]** `~2:45` [advance]
Feature engineering starts from an uncomfortable fact: three hundred thirty weekly observations
against hundreds of candidate features means spurious discovery is the expected outcome. So every
choice removes a degree of freedom. One normalization everywhere. Lookbacks fixed from the
literature and never searched — a parameter that was never optimized cannot be overfit. Causal by
construction — today's value uses only yesterday's history. And admission runs through gates fixed
in advance — a correlation-penalized information-coefficient screen and an orthogonality gate —
never through whether a feature improves the backtest. A candidate that fails any gate is
rejected and documented with the reason — rejected features are not retried. What survives is
deliberately small: twenty-four features across the three books. The full experiment ledger is in
the repository.

**[SLIDE 6 · Regime classification]** `~3:30` [advance]
The regime layer is a three-state causal Gaussian hidden Markov model. It reads five cross-sectional
features each day — they're listed on the slide — and resolves them into trending, choppy, and
stress. The states aren't hand-labeled: they're ordered by emission variance after each monthly
refit, so labels can't switch, and the posterior is causal. That soft posterior multiplies
a fixed authority matrix — how much say each book gets in each state: trend leads in trends,
contrarian in chop and stress, carry contributes everywhere. The matrix is first-principles and was
never fitted to the backtest, so it doesn't enter the count of parameters searched — and every cell
is still IC-gated; the next slide shows exactly how. As a descriptive check, separate from any fitting: each book's in-sample information
coefficient by regime follows the same ordering as its authority — and the trend book's stress
coefficient is significantly negative, the one significant cell, consistent with its down-weighting.
The matrix predates this check.

**[SLIDE 7 · Combination and sizing]** `~4:35` [advance] (slow)
This is the core of the design. Each book alone is weak — an information coefficient near
five-hundredths. The forecast multiplies three terms: regime authority, demonstrated per-asset
skill, and the book's signal. Authority and skill are causal estimates, and skill is
floored at zero — a book contributes only where the regime assigns it authority and the data has
supported it; a wrong prior gets down-weighted automatically. And because the
terms multiply, any zero — no authority, no demonstrated skill, or no signal — means no position;
conviction requires all three. Three weak books still work because of
the Fundamental Law of Active Management: Sharpe is approximately the information coefficient times
the square root of breadth — thirteen hundred weekly decisions a year put the theoretical ceiling near
one-point-eight if the bets were independent. They are correlated, so the realized gross is
one-point-oh-three. The edge comes from breadth of bets. Sizing
targets a constant risk budget rather than conviction: positions scale by a Parkinson high-low
volatility estimate, the diversification credit is withdrawn through Ledoit-Wolf shrinkage as
correlations rise, and hard caps bound each position and total leverage.

**[SLIDE 8 · Cost model]** `~6:00` [advance]
Every number I show is net of an explicit, calibrated cost model: an exchange fee, half the bid-ask
spread, and a square-root impact term whose coefficient — about 0.54 — I back-solved on a real
Binance order book. Short perpetual legs also pay their funding — three to eight basis points a
week, charged explicitly. Impact grows with order size relative to daily volume, so the Sharpe depends on
the capital deployed: 1.03 frictionless, 0.80 at the one-million-dollar scale I use for the
headline, and near-gross at the retail scale this is designed for. The million-dollar headline is
the conservative basis, and the only lever on cost is turnover — covered next.

**[SLIDE 9 · Optimization layer]** `~6:45` [advance]
The strategy trades on events rather than a fixed calendar: a no-trade band — a CUSUM filter — only
acts once the signal has moved enough to pay for the trade. Turnover is about fifteen times the book
per year one-way — a holding period near twenty-four days — and the quarter-point of Sharpe between gross and
net is the price of that trading. Exposure is also lighter when it should be: about a quarter of the book deployed in stress
versus nearly sixty percent in trends. Reducing turnover through cost-aware optimization is the
clearest efficiency lever on the roadmap.

**[SLIDE 10 · Headline]** `~7:25` [advance] (slow)
Now the headline numbers. Over the full 2020-to-2026 sample — three hundred thirty-two weekly
observations, net of the million-dollar cost model — PRISM's annualized Sharpe is 0.80, against 0.82
for bitcoin and 0.85 for the S&P 500. That 0.80 is the pure trading edge; sweeping idle margin into
short-duration Treasuries brings it to 0.88. Most of that difference is risk-free carry, not alpha,
so I lead with 0.80. At this sample size the standard error on a Sharpe is about four-tenths, so
these three numbers are statistically indistinguishable. (pause) What matters is the character of the return. Its full-sample beta to
both bitcoin and equities is below one-tenth.
Its maximum drawdown is twenty-five percent, against bitcoin's seventy-seven. This is a beta-neutral diversifier earned at a third of bitcoin's
drawdown, not a Sharpe-beating alpha. The curve on the right is the realized daily NAV against both
benchmarks.

**[SLIDE 11 · Out-of-sample walk-forward]** `~8:45` [advance] (slow)
This is the strictest test in the suite. The model is trained only on past data, traded blind on the
following year, and rolled forward. Each fold retrains from scratch, with a purge and embargo
around every boundary so no information leaks across. Across five folds from 2022 through the first half of 2026, four
are positive, with a mean fold Sharpe of 0.66. 2022 is the fold that matters most: an out-of-sample
Sharpe of plus 0.92 in a year bitcoin's was minus 1.5 — the year the diversification property had to
hold — and it did. The failures: the partial 2026 fold is
slightly negative, and in strong bull years the strategy trails bitcoin outright — the direct cost
of not participating in its declines. The point is consistency of sign and behavior in the bear.

**[SLIDE 12 · Predictive statistics]** `~9:45` [advance]
Here's the statistical evidence — what is and isn't significant. The annualized Sharpe of 0.80
carries a Newey-West t-statistic of about 2.0 — right at the edge, and I report it as marginal. The
annualized alpha is positive — roughly seventeen percent versus bitcoin, twenty versus the S&P — but
at a p-value of about 0.11 it is not significant, and the R-squared is essentially zero, so what
edge there is, is alpha rather than beta. The significant result is cross-sectional: the
top-versus-bottom forecast-quintile spread is about 1.3 percent over seven days, t-statistic 2.96,
and the quintile medians rise monotonically — the forecasts rank assets reliably, and the spread
survives bounce-robust targets: on next-open or two-hour-VWAP returns it gets slightly stronger,
not weaker. The distribution
is positively skewed and fat-tailed, so I report weekly value-at-risk and conditional value-at-risk
rather than assume it's Gaussian.

**[SLIDE 13 · Robust across macro regimes]** `~10:35` [advance]
An allocator cares how this behaves across macro environments it never trained on. Conditioning the
weekly return on equity volatility, the dollar, and recession probability, it is net positive in
every bucket and strongest in the stress-adjacent ones; only the rising-real-yield bucket is flat.
The block-bootstrap on the right — ten thousand resamples — puts the full-sample
ninety-five-percent Sharpe interval above zero, and combinatorial purged cross-validation finds
thirteen of fifteen sub-paths profitable. The edge survives resampling, though it's marginal rather
than overwhelming. And the return is ninety-nine-point-eight percent idiosyncratic — equity factors
and the dominant crypto principal component explain almost none of its variance — which is what
matters for holding it alongside a traditional sixty-forty book.

**[SLIDE 14 · Where it goes, and the summary]** `~11:15` [advance]
To close: where this goes. The summary is in the dark band: a capacity-aware, beta-neutral
diversifier — a return comparable to the benchmarks at roughly a third of bitcoin's drawdown,
positive through the 2022 bear. From here the research runs in three directions. First, and
highest-value: richer information. The construction and learned-layer levers are largely exhausted —
the ceiling is set by data, not technique — so options and implied volatility, on-chain flow, and
alternative sources are the frontier. Second: the regime-routed architecture isn't crypto-specific —
it generalizes to other asset classes, instruments, and horizons. Third: sharpen and scale —
cost-aware optimization to cut turnover, factor-neutral construction to lift the bootstrap floor,
a capacity study beyond the headline size — and a learned residual layer, already evaluated and
near-orthogonal to the books, that promotes only if the forward test supports it; the full
evaluation is in the appendix. (pause) The next step is a live paper forward test —
the gate before any capital. Beyond the strategy itself, I hope this showed how I do research:
causal by construction, costed honestly, validated before believed. The full research log and
provenance are in the repository. Thank you — I'm happy to take questions.

**[SLIDE 15 · Thank you]** `~12:00` [advance]
(No script — advance on the final sentence and leave this slide up through Q&A; it shows the
contact line and the appendix pointers.)
