![PRISM. Annualized walk-forward Sharpe at $1M of simulated capital: 2022 +0.92, 2023 +0.78, 2024 +0.85, 2025 +0.80, and 2026 through July 9 −0.17.](docs/presentation/prism-overview.png)

# Dollar-neutral crypto statistical arbitrage

Can a forecast rank crypto assets well enough to pay for trading them? I built **PRISM** (Probabilistic Regime-Integrated Signal Management) to study that question. It combines momentum, reversal, and funding carry in a long/short portfolio, then tests how the results change with market conditions, portfolio size, and execution assumptions.

**[One-page research note](docs/presentation/PRISM_Research_Note.pdf)** · **[Full presentation](docs/presentation/PRISM_alpha_research.pdf)** · **[Python implementation](src/portfolio/pipeline_v4.py)**

## Research results

| Question | Finding | Evidence |
| --- | --- | --- |
| Do the signals rank assets? | Across 2,395 daily rankings, the highest-ranked fifth beat the lowest by **1.30 percentage points** over the next seven days on average. The Newey–West *t*-statistic was **2.96**. | [Forecast quintiles and alternative entry prices](docs/presentation/data/bounce_targets.json) |
| What survives trading costs? | Over **332 weekly portfolio returns** from February 2020 to June 2026, full-sample Sharpe was **1.03 gross** and **0.80 net** at $1M of simulated capital. Recalculating impact from the volume available in an eight-hour execution window lowered net Sharpe to **0.70**. | [Cost and capacity sweep](docs/presentation/data/cost_sensitivity.json) · [Execution-window study](docs/presentation/data/exec_window_impact_8h.log) |
| Does the result persist in later periods? | **Four of five** expanding-window test periods had positive net Sharpe. Mean fold Sharpe was **0.64**. The partial 2026 fold was **−0.17** through July 9. | [Walk-forward results and dates](docs/presentation/data/wfcv_refresh_20260709.log) |

The forecast test uses overlapping seven-day returns, so its *t*-statistic applies to the ranking spread. The portfolio’s full-sample betas were 0.08 to BTC and 0.06 to SPY. In separate regressions against each benchmark, the alpha estimates had *p* ≈ 0.11. All performance figures are historical simulations.

## From forecast to position

1. **Score each asset.** Three signal families capture trend persistence, reversal after extremes, and differences in perpetual-futures funding rates. [Signal implementations](src/signals/books)
2. **Condition on the market.** A three-state model estimates whether the market is trending, choppy, or stressed. Regime probabilities determine how much influence each signal family gets. Its historical rank correlation with subsequent returns adjusts the weight for each asset. [Regime model](src/regime/hmm.py) · [Forecast combination](src/portfolio/combiner.py)
3. **Size and cost the trades.** The portfolio seeks approximately equal long and short dollar exposure with gross exposure capped at twice NAV. Costs include fees, spread, and square-root market impact calibrated against Binance order-book depth. [Portfolio construction](src/portfolio/constructor.py) · [Empirical cost model](src/data/lake/transaction_cost.py)

## A result that changed the research

An early version used the full sample to decide which signals deserved weight. Recomputing those weights using only the history available at each decision lowered Sharpe from **1.66 to 0.80**. The remaining selection issue is the universe itself: 18 of 25 candidates passed an in-sample screen, and the candidate set omits some failed assets. The walk-forward results should be interpreted with that limitation in mind. [Look-ahead comparison](docs/presentation/data/leak_ablation.json) · [Validation tests](tests/test_validation)

## Run the project

Install with Python 3.10+ from the repository root. This example runs the portfolio cost and risk tests.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,dashboard]"
python -m pytest tests/test_portfolio/test_costs.py tests/test_portfolio/test_risk.py
```

<details>
<summary><strong>Data setup and backtest commands</strong></summary>

Historical market data is fetched separately. Configure the data providers you intend to use in `.env`. The commands below illustrate a shorter backtest window at a different capital setting from the published study.

```bash
cp .env.example .env
python -m src data backfill --start 2022-01-01 --end 2026-01-01
python -m src data qc --symbols BTC ETH SOL AVAX LINK
python -m src portfolio backtest-v4 --nav 20000 --start 2022-01-01 --end 2025-01-01
```

[Design specification](docs/PRISM_spec.md) · [Published run provenance](docs/presentation/NUMBERS_PROVENANCE.md) · [Research log](wiki/index.md)

</details>

Research by **Drew Verzino**, Baruch MFE. [LinkedIn](https://www.linkedin.com/in/drew-verzino/)
