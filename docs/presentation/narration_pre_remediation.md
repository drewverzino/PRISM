# PRISM Deck — Narration Script (teleprompter)

Voiceover for `PRISM_alpha_research.pdf` (35 pages). **Narrate slides 1–25; appendix (26–35) silent.**
≈ 2,143 spoken words ≈ **14 minutes** at the brisk ~150 wpm baseline used for the timestamps below,
~15–15½ at a measured delivery with slide pauses — right at Alexei's 15-minute target (trim ~100 words
if you want a buffer under it). (Per-slide timestamps assume ~150 wpm; add ~10–15% at a measured delivery.) **Register: formal, first-person research presentation** — measured and precise;
numbers read as ordinary numerals ("a Sharpe ratio of 1.37").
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
Because markets behave differently across conditions, the strategy first classifies the market state. Two classifiers vote — a transparent rule and a statistical model — with a changepoint detector for abrupt transitions, and their output sets each book's authority through a fixed matrix. That matrix was specified from first principles and never fitted to the backtest, so it does not enter the count of parameters tested. Two things make that defensible beyond assertion. First, when I once did try to tune it — shifting authority toward the contrarian book on the evidence of decaying trend skill — the overfitting probability doubled, from 0.25 to 0.50, and the cross-validation sub-intervals disagreed on the direction of the change, so I reverted it. Second, the matrix only sets a ceiling: each book's authority is multiplied by its demonstrated skill on each asset, measured causally and floored at zero — so where the data disagrees with the prior, the data wins. The full per-cell rationale is in the appendix.

**[SLIDE 9 · The three states]** `~4:16` [advance]
The three states are interpretable. In trending markets, moves persist and the trend book leads. In choppy markets, moves reverse and the contrarian book leads while carry collects. In stress — March 2020, or the Luna and FTX failures — capitulation is the contrarian book's strongest signal, and the system reduces its trading and de-risks rather than trading through the dislocation.

**[SLIDE 10 · The ensemble]** `~4:40` [advance]
The combination is the core of the design, and the part I consider novel. Each book on its own is weak — its information coefficient is on the order of 0.05, close to useless in isolation. The forecast is their product: regime authority, times demonstrated skill, times the book's signal. The justification is the Fundamental Law of Active Management — the Sharpe ratio is approximately the information coefficient times the square root of breadth — so three weak learners, applied across roughly 936 weekly decisions, reach a level no single signal attains. (pause) What is novel is the routing: rather than fixing the combination weights, the strategy sets each book's authority by the prevailing regime and by its measured skill on each asset — both estimated only from past data. In a stress regime, a strong trend signal is multiplied by a low authority and a small skill weight, so it contributes almost nothing; the wrong book is muted before sizing ever sees it.

**[SLIDE 11 · Construction]** `~5:45` [advance]
Position sizing targets risk rather than conviction: each position is scaled to a constant portfolio risk budget, with volatility estimated from daily ranges. A diversification credit is applied and then withdrawn as assets become correlated. Hard limits bound individual positions and total leverage, net exposure is held near zero, and rebalancing is triggered by a statistical change detector rather than the calendar.

**[SLIDE 12 · Costs]** `~6:10` [advance]
All results are net of costs — ten to forty basis points per round trip, plus funding on every short position. This sweep re-runs the backtest at scaled cost levels: the cost already borne is about a quarter of a Sharpe unit, and at three times the modeled cost the strategy remains clearly profitable.

**[SLIDE 13 · Headline]** `~6:32` [advance]
The headline result is an annualized Sharpe ratio of 1.37 — return per unit of risk — against 0.56 for bitcoin buy-and-hold over the same period. Compound annual growth is thirty-three percent, with a maximum drawdown of nineteen percent, realized through the 2022 bear market in which bitcoin fell sixty-five percent. (pause) This figure warrants caution: it is a single in-sample path of roughly three hundred thirty weekly observations, a sample size at which a Sharpe below one is not reliably distinguishable from zero. Everything that follows is an attempt to establish whether it is real.

**[SLIDE 14 · Equity curve]** `~7:10` [advance]
This is the realized equity curve — daily mark-to-market over the full sample, every cost deducted. The headline figures are simply this curve's summary statistics. The stretch I would point to is 2022: while bitcoin fell roughly sixty-five percent, the strategy held flat to up — the diversification the design exists to provide.

**[SLIDE 15 · Sharpe distribution]** `~7:31` [advance]
And because a single path can mislead, I resample it: ten thousand block-bootstrap draws that preserve the autocorrelation, turning the point estimate into a distribution. The ninety-five-percent interval runs from about 0.66 to 2.08. I plan against the lower bound — 0.66 — not the center; the Sharpe is a distribution, not a fact.

**[SLIDE 16 · Out of sample]** `~7:52` [advance]
Walk-forward analysis is the strictest test available: the model is trained only on past data, traded blind on the following year, and rolled forward. Across five annual folds, from 2022 through 2026, every fold is positive, with a mean fold Sharpe near 1.6. The most informative is 2022 — a thirty-two percent return while bitcoin fell sixty-five. The trade-off is explicit: in bull markets the strategy trails bitcoin, which is the cost of not participating in its declines.

**[SLIDE 17 · Character]** `~8:24` [advance]
The return is alpha, not disguised market exposure. After removing benchmark exposure, the residual is positive against both bitcoin and the S&P 500 in every fold, with a bitcoin beta near zero. One qualification: the twenty-four-week 2026 fold shows a higher, noisier equity beta, which I report rather than suppress. The strategy avoids the sharpest drawdowns and forgoes much of the upside — a diversifier, not a directional vehicle.

**[SLIDE 18 · Statistics]** `~8:51` [advance]
On significance: the spread between the top and bottom forecast quintiles is about seventy basis points per week, with a t-statistic of 2.5, and the Sharpe itself carries a t-statistic of 3.8. These use Newey–West standard errors, which are robust to the autocorrelation of overlapping returns. Annualized alpha is twenty-two percent with an R-squared of two percent — the benchmark explains almost none of it. The limitations stay visible: the hit rate sits just below the sixty-percent level I flag, and the deflated Sharpe fails under more conservative assumptions about the number of trials.

**[SLIDE 19 · Signal level]** `~9:29` [advance]
At the level of individual signals, the edge is modest by construction — each book's correlation with subsequent returns is between one and eight hundredths, insufficient on its own. Breadth, across eighteen assets and fifty-two weeks, aggregates these into the ceiling near 1.5. The skill also varies over time, which is precisely why each book's authority is re-estimated monthly rather than fixed once.

**[SLIDE 20 · Stability]** `~9:54` [advance]
Now the diagnostics that matter most for trusting the result. The aggregate Sharpe hides two important cuts. First, by regime: decomposing the same result by market state, the strategy is net positive in all three — strongest in trending, where the trend book leads, and still positive through stress, where it de-risks and the contrarian book carries it. It does not depend on one regime. Second, by time: the rolling one-year Sharpe is positive in ninety-nine percent of all windows, and above the planning floor in ninety. This is the decomposition I would most want to see as an evaluator, because a strategy that works only in one regime, or only in one favorable stretch, is fragile in exactly the way that fails in live markets.

**[SLIDE 21 · Integrity]** `~10:44` [advance]
These are the checks a desk runs to separate a real edge from a fitted one. First, the out-of-sample result does not decay: the walk-forward mean-fold Sharpe of 1.57 is not lower than the in-sample 1.37 — the opposite of an overfitting signature. Second, the weekly-return autocorrelation is essentially zero, so no smoothing or stale pricing is inflating the Sharpe; the marks are honest. The profit factor is 1.78, and the returns are reported as the fat-tailed series they genuinely are. On implementation: the book is market-neutral and conservatively levered. It does trade actively — turnover is high — but every figure is already net of cost and survives three times the modeled cost, so the trading is paid for, not assumed away.

**[SLIDE 22 · Validation]** `~11:34` [advance]
Then the formal gauntlet — six tests, each attacking a different way a backtest can lie. Combinatorial purged cross-validation: fifteen of fifteen out-of-sample partitions profitable, with a purge and embargo that remove the weeks around each test period so nothing leaks across the boundary. Walk-forward: every year positive. The block bootstrap places the ninety-five-percent confidence interval between 0.66 and 2.08, and I plan against its lower bound. The deflated Sharpe survives a correction for two hundred trials. (pause) The strategy clears all six — but the overfitting probability, at 0.25, clears the strict threshold only narrowly; it is the test I trust least, and I report it as such rather than burying it. The genuinely unbiased estimate from here is the live forward test.

**[SLIDE 23 · PM view]** `~12:23` [advance]
From an allocator's standpoint, the question is the effect on an existing portfolio. A ten-percent allocation to PRISM within a sixty-forty portfolio raises the Sharpe from about 0.73 toward 1.0, and beyond 1.4 at a thirty-percent allocation, while reducing drawdown. Its correlation with bitcoin is about 0.16, and in bitcoin's six worst weeks its median return was about negative 1.6 percent — shallow, largely uncorrelated losses during dislocations, not gains.

**[SLIDE 24 · The full stack]** `~12:51` [advance]
This brings me to what I would bring to a team. This is not a notebook backtest; I built every layer of it. A data layer ingesting eleven sources with integrity checks; a signal library of roughly thirty vetted signals; the regime model; the portfolio construction; and the entire validation framework you have just seen — built once as reusable infrastructure. And then a live trading platform on top of it: execution, exchange reconciliation with a kill switch, monitoring, and a streaming dashboard. I can take an idea from raw data to live execution, in Python with the performance-critical pieces in C++ — not just produce a backtest.

**[SLIDE 25 · Close]** `~13:34` [advance]
And the platform to trade it is fully built — execution wired into my own brokerage setup for paper capital, a negative-twenty-five-percent kill switch, monitoring that can page me, and the dashboard shown here. I am not running it at the moment, but everything is in place to put it into a paper forward test whenever I choose — and that forward test would be the one genuinely unbiased estimate of performance, the natural next step before any real capital is ever considered. Thank you. The complete research log and provenance are available in the repository, and I am happy to go into any part in more depth.
