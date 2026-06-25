# PRISM Deck — Narration Script (teleprompter)

Voiceover for `PRISM_alpha_research.pdf` (35 pages). **Narrate slides 1–25; appendix (26–35) silent.**
≈ 2,143 spoken words ≈ **14 minutes** at the brisk ~150 wpm baseline used for the timestamps below,
~15–15½ at a measured delivery with slide pauses — right at Alexei's 15-minute target (trim ~100 words
if you want a buffer under it). (Per-slide timestamps assume ~150 wpm; add ~10–15% at a measured delivery.) **Register: formal, first-person research presentation** — measured and precise;
numbers read as ordinary numerals ("a Sharpe ratio of 0.85").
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
Because markets behave differently across conditions, the strategy first classifies the market state. Two classifiers vote — a transparent rule and a statistical model — with a changepoint detector for abrupt transitions, and their output sets each book's authority through a fixed matrix. That matrix was specified from first principles and never fitted to the backtest, so it does not enter the count of parameters tested. And it only sets a ceiling: each book's authority is multiplied by its demonstrated skill on each asset, measured causally and floored at zero — so where the data disagrees with the prior, the data wins. The full per-cell rationale is in the appendix.

**[SLIDE 9 · The three states]** `~4:16` [advance]
The three states are interpretable. In trending markets, moves persist and the trend book leads. In choppy markets, moves reverse and the contrarian book leads while carry collects. In stress — March 2020, or the Luna and FTX failures — capitulation is the contrarian book's strongest signal, and the system reduces its trading and de-risks rather than trading through the dislocation.

**[SLIDE 10 · The ensemble]** `~4:40` [advance]
The combination is the core of the design, and the part I consider novel. Each book on its own is weak — its information coefficient is on the order of 0.05, close to useless in isolation. The forecast is their product: regime authority, times demonstrated skill, times the book's signal. The justification is the Fundamental Law of Active Management — the Sharpe ratio is approximately the information coefficient times the square root of breadth — so three weak learners, applied across roughly 936 weekly decisions, reach a level no single signal attains. (pause) What is novel is the routing: rather than fixing the combination weights, the strategy sets each book's authority by the prevailing regime and by its measured skill on each asset — both estimated only from past data. In a stress regime, a strong trend signal is multiplied by a low authority and a small skill weight, so it contributes almost nothing; the wrong book is muted before sizing ever sees it.

**[SLIDE 11 · Construction]** `~5:45` [advance]
Position sizing targets risk rather than conviction: each position is scaled to a constant portfolio risk budget, with volatility estimated from daily ranges. A diversification credit is applied and then withdrawn as assets become correlated. Hard limits bound individual positions and total leverage, net exposure is held near zero, and rebalancing is triggered by a statistical change detector rather than the calendar.

**[SLIDE 12 · Costs]** `~6:10` [advance]
All results are net of costs — ten to sixty basis points per round trip, plus funding on every short position. This sweep re-runs the backtest at scaled cost levels: the cost already borne is about half a Sharpe unit, and at three times the modeled cost the strategy turns negative — I want to be clear that this is a genuinely cost-sensitive strategy, and slippage on the thin alts is the assumption most likely to erode it live.

**[SLIDE 13 · Headline]** `~6:32` [advance]
The headline result is an annualized Sharpe ratio of 0.85 — return per unit of risk — against 0.56 for bitcoin buy-and-hold over the same period. Compound annual growth is twenty percent, with a maximum drawdown of twenty-one percent, realized through the 2022 bear market in which bitcoin fell sixty-five percent. (pause) I want to be direct about this number on its own terms: it is a single in-sample path of roughly three hundred thirty weekly observations, a sample size at which a Sharpe of 0.85 is not reliably distinguishable from zero. Everything that follows is an honest attempt to establish whether this edge is real — and where it is not.

**[SLIDE 14 · Equity curve]** `~7:10` [advance]
This is the realized equity curve — daily mark-to-market over the full sample, every cost deducted. The headline figures are simply this curve's summary statistics. The stretch I would point to is 2022: while bitcoin fell roughly sixty-five percent, the strategy held flat to up — the diversification the design exists to provide.

**[SLIDE 15 · Sharpe distribution]** `~7:31` [advance]
And because a single path can mislead, I resample it: ten thousand block-bootstrap draws that preserve the autocorrelation, turning the point estimate into a distribution. The ninety-five-percent interval runs from about 0.28 to 1.43. It excludes zero — but I plan against the lower bound, and 0.28 falls below the half-point floor I would normally require to deploy. The Sharpe is a distribution, not a fact, and on this de-biased sample its lower tail does not clear my own bar.

**[SLIDE 16 · Out of sample]** `~7:52` [advance]
Walk-forward analysis is the strictest test available: the model is trained only on past data, traded blind on the following year, and rolled forward. Across five annual folds, from 2022 through 2026, four are positive and the partial 2026 fold is negative, with a mean fold Sharpe of 0.55 — and the trajectory matters: the early folds are strong, but the edge is clearly fading in 2025 and 2026. The most informative is 2022 — a twenty-three percent return while bitcoin fell sixty-five. The trade-off is explicit: in bull markets the strategy trails bitcoin, which is the cost of not participating in its declines.

**[SLIDE 17 · Character]** `~8:24` [advance]
The return is alpha, not disguised market exposure. After removing benchmark exposure, the residual is positive against both bitcoin and the S&P 500 in the first three folds, and turns slightly negative in 2025 and the partial 2026 — the same fading I just showed — with a bitcoin beta near zero throughout. The 2026 stub is also noisier, which I report rather than suppress. The strategy avoids the sharpest drawdowns and forgoes much of the upside — a diversifier, not a directional vehicle.

**[SLIDE 18 · Statistics]** `~8:51` [advance]
On significance: the spread between the top and bottom forecast quintiles is about seventy basis points per week and monotone across quintiles, and the Sharpe itself carries a t-statistic of about 2.2 — significant, but only marginally so. These use Newey–West standard errors, which are robust to the autocorrelation of overlapping returns. Annualized alpha is about thirteen percent against bitcoin, t-statistic 1.9, with an R-squared near zero. I want the limitations visible: the hit rate is fifty-seven percent — below the sixty-percent overfit line, and only modestly above even money. I report the marginal numbers, not just the favorable ones.

**[SLIDE 19 · Signal level]** `~9:29` [advance]
At the level of individual signals, the edge is modest by construction — each book's correlation with subsequent returns is between one and eight hundredths, insufficient on its own. Breadth, across eighteen assets and fifty-two weeks, aggregates these into the ceiling near 1.5. The skill also varies over time, which is precisely why each book's authority is re-estimated monthly rather than fixed once.

**[SLIDE 20 · Stability]** `~9:54` [advance]
Now the diagnostics that matter most for trusting the result. The aggregate Sharpe hides two important cuts. First, by regime: decomposing the same result by market state, the strategy is net positive in all three — strongest in trending, where the trend book leads, and still positive through stress, where it de-risks and the contrarian book carries it. It does not depend on one regime. Second, by time: the rolling one-year Sharpe is positive in most windows, though only some clear the half-point planning floor. This is the decomposition I would most want to see as an evaluator, because a strategy that works only in one regime, or only in one favorable stretch, is fragile in exactly the way that fails in live markets.

**[SLIDE 21 · Integrity]** `~10:44` [advance]
These are the checks a desk runs to separate a real edge from a fitted one — and I will report them as they fall, not as I wish them. First, the out-of-sample result does decay modestly: the walk-forward mean-fold Sharpe of 0.55 sits below the in-sample 0.85, and the most recent fold is negative — a fading edge, which I show rather than average away. Second, the weekly-return autocorrelation is essentially zero, so no smoothing or stale pricing is inflating the Sharpe; the marks are honest. The returns are reported as the fat-tailed series they genuinely are. On implementation: the book is market-neutral and conservatively levered. It trades actively — turnover is high — and it does not survive three times the modeled cost, so I flag it as cost-sensitive rather than assume the trading away.

**[SLIDE 22 · Validation]** `~11:34` [advance]
Then the formal gauntlet — six tests, each attacking a different way a backtest can lie. Combinatorial purged cross-validation: fifteen of fifteen partitions profitable, with a purge and embargo so nothing leaks across the boundary — though I am careful to call that subsample stability, since it resamples the realized stream rather than retraining per fold. Walk-forward: four of five years positive, the 2026 partial fold negative. The block bootstrap places the interval between 0.28 and 1.43 — it excludes zero, but the lower bound is below my floor. The overfitting probability is 0.25, inside the strict bar. (pause) So the honest scorecard is three clean passes — the purged cross-validation, the overfitting probability, and a bootstrap that excludes zero — against a fading walk-forward. A marginal edge, reported in full. The one genuinely unbiased estimate from here is the live forward test.

**[SLIDE 23 · PM view]** `~12:23` [advance]
From an allocator's standpoint, the question is the effect on an existing portfolio. A modest allocation to PRISM within a sixty-forty portfolio improves its risk-adjusted return and reduces drawdown — but read the sleeve percentages as illustrative, not a capacity claim; the robust finding is the diversification mechanics, not the level. Its correlation with bitcoin is about 0.16, and in bitcoin's six worst weeks its median return was roughly flat to slightly negative — shallow, largely uncorrelated losses during dislocations, not gains.

**[SLIDE 24 · The full stack]** `~12:51` [advance]
This brings me to what I would bring to a team. This is not a notebook backtest; I built every layer of it. A data layer ingesting eleven sources with integrity checks; a signal library of roughly thirty vetted signals; the regime model; the portfolio construction; and the entire validation framework you have just seen — built once as reusable infrastructure. And then a live trading platform on top of it: execution, exchange reconciliation with a kill switch, monitoring, and a streaming dashboard. I can take an idea from raw data to live execution, in Python with the performance-critical pieces in C++ — not just produce a backtest.

**[SLIDE 25 · Close]** `~13:34` [advance]
And the platform to trade it is fully built — execution wired into my own brokerage setup for paper capital, a negative-twenty-five-percent kill switch, monitoring that can page me, and the dashboard shown here. I am not running it at the moment, but everything is in place to put it into a paper forward test whenever I choose — and that forward test would be the one genuinely unbiased estimate of performance, the natural next step before any real capital is ever considered. Thank you. The complete research log and provenance are available in the repository, and I am happy to go into any part in more depth.
