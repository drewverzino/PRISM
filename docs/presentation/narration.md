# PRISM Deck — Narration Script (teleprompter)

Voiceover for `PRISM_alpha_research.pdf` (40 pages). **Narrate slides 1–29; appendix (30–40) silent.**
≈ 2,500 spoken words ≈ **~16 minutes** at the brisk ~150 wpm baseline used for the timestamps below —
this still runs slightly over Alexei's 15-minute target. The backlog slide is now appendix-silent and the two
factor slides are merged; to close the last minute, trim the conditional-performance slide (25) or tighten delivery. (Per-slide timestamps assume ~150 wpm; add ~10–15% at a measured delivery.) **Register: formal, first-person research presentation** — measured and precise;
numbers read as ordinary numerals ("a Sharpe ratio of 0.95"). All performance metrics are on arithmetic (simple) returns; every BTC buy-and-hold comparison is paired with S&P 500 buy-and-hold.
Priority, per the desk that will evaluate it: **most of the time on research hygiene / why the result
can be trusted**, then on what it adds to a team; the mechanical build is kept brief.

**Cues:** `[advance]` = change to this slide · `(pause)` = brief beat. Timestamps are approximate.

---

**[SLIDE 1 · Title]** `~0:00`
My name is Drew Verzino. I am an incoming student in the Baruch MFE program, with an undergraduate background in computer science from Georgia Tech. This is PRISM — a systematic cryptocurrency strategy that I researched, validated, and built into a live trading platform. As part of the Fundamentals of Alpha Research Seminar, I will describe what it trades, how it is constructed, and how rigorously I tested it.

**[SLIDE 2 · Agenda]** `~0:24` [advance]
I have organized this around the two questions a systematic desk would actually ask of this work. First, and most important: can the research be trusted — is the edge real, or an artifact of overfitting and poor hygiene? Second: what would it add to a team? I will spend the majority of my time on the first. The structure is five parts — the strategy, the results, the robustness analysis, the allocator's view, and the live platform.

**[SLIDE 3 · Thesis]** `~0:55` [advance]
The strategy rests on three persistent behavioral tendencies. Investors under-react to news, so trends persist; the trend book exploits this. Investors also over-react at extremes, in panic and in euphoria; the contrarian book takes the other side. And leveraged long positions in crypto pay a recurring fee, called funding, on roughly nine days in ten; the carry book collects it, with no directional view. Crucially, the three books are nearly uncorrelated, so they genuinely diversify one another.

**[SLIDE 4 · Grounded in the literature]** `~1:26` [advance]
Before turning to results, one slide on where these ideas come from. Every behavioral edge the strategy trades, and every method I validate it with, is a documented result in the published literature — momentum and reversal, the carry premium, the regime-dependence of returns, the Fundamental Law that ties weak signals to breadth, and the overfitting controls I will come to. The point is deliberate: the individual edges are established phenomena and the tests are the field's standard tools, so the contribution I am claiming is not a new anomaly — it is the regime-routed combination of known ones. The full citations are in the appendix.

**[SLIDE 5 · System map]** `~2:08` [advance]
This is the full system: market data feeds three signal books and a regime classifier, a combination layer weights each book's view, a construction layer sizes positions to a risk target, and a risk layer governs execution. One constraint holds throughout — no component uses information from the future.

**[SLIDE 6 · Data]** `~2:28` [advance]
The inputs are five families of data — prices, derivatives positioning, on-chain valuation, options, and macro — each with a defined role. Two points of hygiene matter here: the universe is point-in-time with no survivorship bias, and missing data is excluded rather than interpolated, because an interpolated price is a fabricated one.

**[SLIDE 7 · The books]** `~2:49` [advance]
Each book watches distinct signals — the trend book wants confirmation, the contrarian book wants extremes that have begun to reverse, and the carry book wants the richest, most stable funding relative to peers. Which signals survive into the books is itself a disciplined process, and I will return to it shortly.

**[SLIDE 8 · Regime layer]** `~3:10` [advance]
Because markets behave differently across conditions, the strategy first classifies the market state. Two classifiers vote — a transparent rule and a statistical model — with a changepoint detector for abrupt transitions, and their output sets each book's authority through a fixed matrix. The statistical classifier is empirically stable — its state assignments are well-balanced and high-confidence across the full sample, falling back to the transparent rule on the rare degenerate fit. That matrix was specified from first principles and never fitted to the backtest, so it does not enter the count of parameters tested. And it only sets a ceiling: each book's authority is multiplied by its demonstrated skill on each asset, measured causally and floored at zero — so where the data disagrees with the prior, the data wins. The full per-cell rationale is in the appendix.

**[SLIDE 9 · The three states]** `~4:16` [advance]
The three states are interpretable. In trending markets, moves persist and the trend book leads. In choppy markets, moves reverse and the contrarian book leads while carry collects. In stress — March 2020, or the Luna and FTX failures — capitulation is the contrarian book's strongest signal, and the system reduces its trading and de-risks rather than trading through the dislocation.

**[SLIDE 10 · The ensemble]** `~4:40` [advance]
The combination is the core of the design, and the part I consider novel. Each book on its own is weak — its information coefficient is on the order of 0.05, close to useless in isolation. The forecast is their product: regime authority, times demonstrated skill, times the book's signal. The justification is the Fundamental Law of Active Management — the Sharpe ratio is approximately the information coefficient times the square root of breadth — so three weak learners, applied across roughly 936 weekly decisions, reach a level no single signal attains. (pause) What is novel is the routing: rather than fixing the combination weights, the strategy sets each book's authority by the prevailing regime and by its measured skill on each asset — both estimated only from past data. In a stress regime, a strong trend signal is multiplied by a low authority and a small skill weight, so it contributes almost nothing; the wrong book is muted before sizing ever sees it.

**[SLIDE 11 · Construction]** `~5:45` [advance]
Position sizing targets risk rather than conviction: each position is scaled to a constant portfolio risk budget, with volatility estimated from daily ranges. A diversification credit is applied and then withdrawn as assets become correlated. Hard limits bound individual positions and total leverage, net exposure is held near zero, and rebalancing is triggered by a statistical change detector rather than the calendar.

**[SLIDE 12 · Costs]** `~6:10` [advance]
All results are net of costs — ten to sixty basis points per round trip, plus funding on every short position. This sweep re-runs the backtest at scaled cost levels: the cost already borne is about half a Sharpe unit, and at three times the modeled cost the strategy turns negative — I want to be clear that this is a genuinely cost-sensitive strategy, and slippage on the thin alts is the assumption most likely to erode it live.

**[SLIDE 13 · Headline]** `~6:32` [advance]
The headline result is an annualized Sharpe ratio of 0.95 — return per unit of risk, reported on arithmetic returns — against 0.86 for bitcoin buy-and-hold and 0.87 for the S&P 500 over the same period. PRISM edges out both, and earns it at a fraction of bitcoin's volatility. Compound annual growth is twenty percent, with a maximum drawdown of eighteen percent, realized through the 2022 bear market in which bitcoin fell sixty-five percent — and its Calmar, return over drawdown, is the best of the three by a wide margin. (pause) This is the core deliverable — a market-neutral return earned at near-zero beta to both bitcoin and equities, return that comes from diversification rather than market direction. It rests on one in-sample path of roughly three hundred thirty weekly observations, so everything that follows shows how that edge behaves across regimes and out of sample, with the live forward test as the unbiased confirmation.

**[SLIDE 14 · Equity curve]** `~7:10` [advance]
This is the realized equity curve — daily mark-to-market over the full sample, every cost deducted, against both bitcoin and the S&P 500. The headline figures are simply this curve's summary statistics. PRISM compounds more smoothly than either benchmark; the stretch I would point to is 2022: while bitcoin fell roughly sixty-five percent, the strategy held flat to up — the diversification the design exists to provide.

**[SLIDE 15 · Sharpe distribution]** `~7:31` [advance]
And because a single path can mislead, I resample it: ten thousand block-bootstrap draws that preserve the autocorrelation, turning the point estimate into a distribution. The ninety-five-percent interval runs from about 0.37 to 1.54, and it excludes zero. The point is that the Sharpe is a distribution rather than a single fact — and even after de-biasing the sample this way, that interval sits entirely in positive territory.

**[SLIDE 16 · Out of sample]** `~7:52` [advance]
Walk-forward analysis is the strictest test available: the model is trained only on past data, traded blind on the following year, and rolled forward. Across five annual folds, from 2022 through 2026, four are positive, with a mean fold Sharpe of 0.63. The most informative is 2022 — a twenty-three percent return while bitcoin fell sixty-five percent and the S&P fell nineteen; PRISM beat both benchmarks that year. The trade-off is explicit: in bull markets the strategy trails bitcoin, which is the cost of not participating in its declines.

**[SLIDE 17 · Character]** `~8:24` [advance]
The return is alpha, not disguised market exposure. After removing benchmark exposure, the residual is positive against both bitcoin and the S&P 500 across most folds, with a bitcoin beta near zero throughout. The 2026 stub is noisier, which I report rather than suppress. The strategy avoids the sharpest drawdowns and forgoes much of the upside — a diversifier, not a directional vehicle. A full factor decomposition, a few slides on, confirms this: PRISM is uncorrelated to the standard Fama-French equity factors — they explain under one percent of its variance — and its only significant systematic exposure is a small negative beta to bitcoin.

**[SLIDE 18 · Statistics]** `~8:51` [advance]
On predictive power: the top forecast quintile delivers the highest typical next-week return — its median is roughly four times the bottom quintile — and the top-minus-bottom spread, about ninety basis points a week, is statistically significant. The mean weekly return carries a Newey–West t-statistic of about three, robust to the autocorrelation of overlapping returns. Annualized alpha is about fourteen percent against bitcoin and sixteen against the S&P 500, with an R-squared near zero — almost pure alpha. The hit rate is fifty-six percent, above even money and below the sixty-percent overfit line.

**[SLIDE 19 · Signal level]** `~9:29` [advance]
At the level of individual signals, the edge is modest by construction — each book's correlation with subsequent returns is between one and eight hundredths, insufficient on its own. Breadth, across eighteen assets and fifty-two weeks, aggregates these into the ceiling near 1.5. The skill also varies over time, which is precisely why each book's authority is re-estimated monthly rather than fixed once.

**[SLIDE 20 · Turnover]** `~9:54` [advance]
Before the robustness section, one slide on what trading this actually costs, because it is a real limitation. The strategy turns over actively — roughly sixteen times its book per year one-way, a holding period of about three weeks, trading a little over half of net asset value at each rebalance. That is high, and I will be transparent about the price of it: frictionless, the Sharpe would be about 1.48; net of modeled cost it is 0.95 — so costs take roughly half a Sharpe unit, and that drag is already inside every number I have shown. The figure reconciles as a check on itself — the cost drag divided by the turnover implies about forty-eight basis points of average cost, which matches the cost schedule I actually charge. The honest limit is that at three times that cost the edge turns negative, so reducing turnover through cost-aware optimization is on the roadmap.

**[SLIDE 21 · Stability]** `~10:50` [advance]
Now the diagnostics that matter most for trusting the result. The aggregate Sharpe hides two important cuts. First, by regime: decomposing the same result by market state, the strategy is net positive in all three — strongest in trending, where the trend book leads, and still positive through stress, where it de-risks and the contrarian book carries it. It does not depend on one regime. Second, by time: the rolling one-year Sharpe is positive in most windows, though only some clear the half-point planning floor. This is the decomposition I would most want to see as an evaluator, because a strategy that works only in one regime, or only in one favorable stretch, is fragile in exactly the way that fails in live markets.

**[SLIDE 22 · Integrity]** `~11:40` [advance]
These are the checks a desk runs to separate a real edge from a fitted one — and I will report them as they fall, not as I wish them. First, the out-of-sample folds: four of five years positive, a mean fold Sharpe of 0.63, and the most recent partial fold negative — reported fold by fold rather than averaged. Second, the weekly-return autocorrelation is essentially zero, so no smoothing or stale pricing is inflating the Sharpe; the marks are honest. The returns are reported as the fat-tailed series they genuinely are. On implementation: the book is market-neutral and conservatively levered — net exposure near zero and gross within the cap, so the return comes from selection rather than a hidden long.

**[SLIDE 23 · Validation]** `~12:30` [advance]
Then the formal gauntlet — each test attacking a different way a backtest can lie. Combinatorial purged cross-validation: fifteen of fifteen partitions profitable, with a purge and embargo so nothing leaks across the boundary — though I am careful to call that subsample stability, since it resamples the realized stream rather than retraining per fold. Walk-forward: four of five years positive, the 2026 partial fold negative. The block bootstrap places the ninety-five-percent interval between 0.37 and 1.54, excluding zero. The overfitting probability is 0.25, inside the strict bar. (pause) So the scorecard is clean — the purged cross-validation, the overfitting probability, the bootstrap, and four of five walk-forward years, all positive. Reported in full. The one genuinely unbiased estimate from here is the live forward test.

**[SLIDE 24 · Factor decomposition]** `~13:19` [advance]
One last robustness question: is the return a known risk premium in disguise? I regressed it on equity, crypto and macro factors, and modeled the crypto market itself with a principal-component model. The equity factors explain under one percent of it; the single crypto market factor — two-thirds of the panel's variance — accounts for only three-tenths of one percent of PRISM's, and its only systematic exposure is a small negative beta to bitcoin. So the return is roughly ninety-nine percent idiosyncratic, built on the cross-sectional structure inside crypto rather than the market beta that dominates buying and holding. Against equity factors the residual is unexplained crypto return, not a validated alpha — so what I claim here is the diversification.

**[SLIDE 25 · Conditional performance]** `~14:33` [advance]
One more cut an allocator cares about: how the strategy behaves across macro environments it never trained on. Conditioning the weekly return on equity volatility, the dollar, recession probability, and real yields, it is net positive in every bucket — and notably strongest in the stress-adjacent states: high implied volatility, elevated recession odds, falling real yields. That is the diversification property in Ilmanen's sense — it earns most precisely when a traditional sixty-forty book is under pressure, rather than relying on one benign environment to carry the result.

**[SLIDE 26 · PM view]** `~15:09` [advance]
From an allocator's standpoint, the question is the effect on an existing portfolio. A modest allocation to PRISM within a sixty-forty portfolio improves its risk-adjusted return and reduces drawdown — but read the sleeve percentages as illustrative, not a capacity claim; the robust finding is the diversification mechanics, not the level. It is essentially uncorrelated to everything an allocator already holds — about plus a tenth to bitcoin, near-zero to the S&P and to bonds, with an R-squared under one percent in every case. And in bitcoin's six worst weeks, when bitcoin fell twenty to thirty-three percent, PRISM's losses were shallow — a median of about minus three percent — largely uncorrelated drawdowns during dislocations, not gains.

**[SLIDE 27 · The full stack]** `~15:37` [advance]
This brings me to what I would bring to a team. This is not a notebook backtest; I built every layer of it. A data layer ingesting eleven sources with integrity checks; a signal library of roughly thirty vetted signals; the regime model; the portfolio construction; and the entire validation framework you have just seen — built once as reusable infrastructure. And then a live trading platform on top of it: execution, exchange reconciliation with a kill switch, monitoring, and a streaming dashboard. I can take an idea from raw data to live execution, in Python with the performance-critical pieces in C++ — not just produce a backtest.

**[SLIDE 28 · What's next]** `~16:20` [advance]
That establishes the edge; the natural question is where it goes next. The directional result is de-biased and real, but its consistency across regimes is the binding constraint — and that, alongside capital efficiency, is what the next phase targets. On the modeling side: a fitted, regularized combination of the books in place of the heuristic blend, and nonlinear methods for the interaction between the signals and the regime. On construction: neutralizing the residual factor exposure to tighten regime-to-regime consistency, regime-aware volatility management, and cost-aware optimization to bring the turnover down. And on the statistical side, reducing the cross-regime dispersion that the deflated Sharpe and the bootstrap lower bound are most sensitive to, with more breadth and cleaner data. These are the highest-conviction directions from the research program; lower-value overlays were tested and set aside.

**[SLIDE 29 · Close]** `~16:50` [advance]
And the platform to trade it is fully built — execution wired into my own brokerage setup for paper capital, a negative-twenty-five-percent kill switch, monitoring that can page me, and the dashboard shown here. I am not running it at the moment, but everything is in place to put it into a paper forward test whenever I choose — and that forward test would be the one genuinely unbiased estimate of performance, the natural next step before any real capital is ever considered. Thank you. The complete research log and provenance are available in the repository, and I am happy to go into any part in more depth.
