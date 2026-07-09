# PRISM

**Probabilistic Regime-Integrated Signal Management** — a regime-conditional, three-book
cryptocurrency long-short strategy, designed and built end to end by one person, data lake
through validation suite.

Status: research. The paper-trading infrastructure has been running since January 2026, and
the $1MM specification presented here now enters that forward test. Live capital is gated
on its results.

The presentation deck is at
[`docs/presentation/PRISM_alpha_research.pdf`](docs/presentation/PRISM_alpha_research.pdf);
the full design spec is [`docs/PRISM_spec.md`](docs/PRISM_spec.md).

## Headline results

All figures are net of an empirically calibrated $1MM cost model, on arithmetic returns,
over Feb 2020 – Jun 2026 (332 weekly observations, in-sample unless marked otherwise).

| Metric | PRISM | BTC buy-and-hold | S&P 500 |
|---|---|---|---|
| Annualized Sharpe (net) | **0.80** | 0.82 | 0.85 |
| Max drawdown | **−25%** | −77% | — |
| Beta to BTC / S&P (full sample) | **< 0.1** | — | — |

At this sample size the standard error on a Sharpe is roughly 0.4, so the three Sharpes are
statistically indistinguishable. I do not claim to beat the benchmarks on risk-adjusted
return. The claim is the character of the return: near-zero beta, a third of bitcoin's
drawdown, and returns essentially orthogonal to equity factors and the first crypto
principal component (weekly regression R² < 0.01; factor set in the spec).

Out of sample: five expanding-window walk-forward folds, each retrained from scratch with
purge and embargo, four of five positive with a mean fold Sharpe of 0.64. In the 2022 fold,
out-of-sample Sharpe was +0.92 against bitcoin's −1.51 — the one fold that directly tests
the diversification claim. The partial 2026 fold is negative (−0.17 on 28 weeks through
July 9), and the strategy trails bitcoin outright in strong bull years.

The statistically significant result is cross-sectional: the top-versus-bottom
forecast-quintile spread is +1.30% per 7 days (Newey-West t ≈ 2.96), monotone across
quintile medians, and it strengthens under bounce-robust targets (next-open t ≈ 3.16,
2h-VWAP t ≈ 3.44). The time-series Sharpe itself is borderline (t ≈ 2.0) and the annualized
alpha (+17%/+20% vs BTC/S&P) is not significant (p ≈ 0.11).

## How it works

Three signal books, each trading a documented behavioral edge from the published
literature. The edges themselves are standard; the work here is the regime routing, the
IC gating, and the validation harness.

| Book | Edge | Horizon | Anchor literature |
|---|---|---|---|
| Trend (TF) | Under-reaction: trends persist | ~2 weeks | Moskowitz–Ooi–Pedersen 2012 |
| Contrarian (CT) | Over-reaction at extremes: forced selling, euphoria | ~3 weeks | De Bondt–Thaler 1985 |
| Carry (FC) | Leveraged longs pay funding ~9 days in 10 | ~1 week | Koijen et al. 2018 |

A three-state causal Gaussian HMM (trending / choppy / stress) reads five cross-sectional
features daily. Its posterior multiplies a fixed authority matrix (how much say each book
gets in each state). The matrix is first-principles and was never fitted to the backtest;
every cell is still gated by causal per-asset information coefficients, so a wrong prior
de-weights itself.

The net forecast per asset multiplies three terms — regime authority × demonstrated skill
× signal — so any zero means no position. Sizing targets a constant risk budget
(Parkinson volatility, Ledoit–Wolf shrinkage, hard caps: 30% gross per asset,
gross = long + short ≤ 2× NAV, net = long − short ≈ 0). Rebalancing is event-driven
(CUSUM no-trade band): turnover ≈ 15× one-way per year, ~24-day holding period.

**Universe.** Instrument-defined: 25 candidates with perpetual futures tradable from a US
retail account (Coinbase CFM nano perps, Kraken Futures). A per-asset IC screen admits 18
to trading; inside the pipeline, expanding-window causal IC curation re-decides every
book-asset weight weekly and floors it at zero.

**Features.** 24 across the three books (10 TF / 8 CT / 6 FC; 5 of them options-wired and
awaiting chain history). Admission runs through fixed gates, a correlation-penalized IC
screen and an orthogonality gate (reject |IC-corr| > 0.70), never through whether a
feature improves the backtest. Failed candidates are documented with the reason and not
retried; lookbacks are literature-fixed and never searched.

**Costs.** Every reported number is net of fee + ½-spread + square-root impact, with the
impact coefficient (η = 0.543) back-solved from real Binance order-book walks, plus
explicit funding on short perp legs. Cost grows with size: net Sharpe 0.89 at $100K,
0.80 at $1MM (the headline basis), 0.59 at $10MM. Re-charging impact against the volume
of a realistic 8-hour chunked execution window (median 29% of daily volume) gives 0.70;
a VWAP replay over the same window measures execution drift at approximately zero.

## Research discipline

The part of this project I'd defend hardest:

- **Strict causality, enforced in code.** Point-in-time universe (listing-date entry),
  gaps excluded rather than repaired, nothing derived persisted, every feature computed
  from prior-day history only. One universe-selection lookahead was found in an internal
  audit and fixed; the fix roughly halved the headline Sharpe (~1.7 → 0.80). That number
  survived, so it's the one reported.
- **Cost model calibrated from order-book data** — fee + ½-spread + square-root impact,
  fit on an in-house 5-minute intraday lake (12.7M bars, 586M order-book depth records)
  built because realistic crypto cost data at this scale is not commercially available.
- **Validation.** Nested walk-forward with per-fold retraining is the primary gate;
  combinatorial purged CV (13/15 sub-paths profitable) and a 10k-path block bootstrap
  (95% Sharpe interval above zero, thin lower tail) as descriptors. DSR and PBO were
  evaluated and retired as uninformative for this setup — documented, with reasons.
- **The experiment ledger ships with the code.** Killed features and failed levers are in
  the book modules with their reason and their number, and the research log is in
  [`wiki/`](wiki/index.md) and [`docs/research/`](docs/research/).

## Known limitations

- The headline Sharpe is in-sample and marginal (t ≈ 2.0); the OOS estimate is the
  walk-forward fold distribution (4/5 positive, mean 0.64), not a point estimate.
- The candidate set is drawn from names liquid enough to trade today, so mid-sample total
  failures (LUNA, FTT) are absent — residual survivorship bias. Its impact is limited by
  the book being long-short and beta-neutral; whether the short book would have caught
  those collapses is untested.
- The per-asset universe screen was in-sample at selection time; the causal weekly
  re-curation inside the pipeline is the mitigation.
- Backtest performance does not predict live performance. That is why the forward test
  gates any capital.

## Repository layout

```
src/            data → signals → regime → portfolio → validation pipeline
  data/         fetchers, SQLite store, point-in-time feature store, integrity checks
  signals/      the three books (books/tf.py, ct.py, fc.py) + base classes and validation
  regime/       causal HMM, rule-based gate, authority templates
  portfolio/    pipeline_v4 (canonical), combiner, sizing, costs, risk
  validation/   walk-forward (trust anchor), CPCV, regime stability, holdout
  dashboard/    FastAPI + React live paper-trading dashboard
  monitoring/   scheduled health checks with Discord alerts
scripts/        presentation figures, execution-realism studies, cost revalidation
autoresearch/   overnight experiment harness (tiered IC / robustness / portfolio gates)
tests/          pytest suite
docs/           spec, strategy state, research memos, presentation
wiki/           research knowledge base and experiment log
```

## Getting started

Requires Python ≥ 3.10. The repo ships no market data — you backfill your own from the
(mostly free) sources below.

```bash
# install (uv recommended; plain pip works too)
uv pip install -e ".[dev,dashboard]"

# configure keys (FRED is free; CoinGlass and Coinalyze optional — see .env.example)
cp .env.example .env

# run the test suite
uv run pytest tests/ -v

# backfill data, then run the canonical backtest
uv run python -m src data backfill --start 2022-01-01 --end 2026-01-01
uv run python -m src data qc --symbols BTC ETH SOL AVAX LINK
uv run python -m src portfolio backtest-v4 --nav 20000 --start 2022-01-01 --end 2025-01-01

# signal diagnostics and validation
uv run python -m src signals ic-report --book tf
uv run python -m src validate cpcv

# live dashboard (paper trading)
uv run uvicorn src.dashboard.api.main:app --host 127.0.0.1 --port 8000
```

Data sources: yfinance, Binance/Kraken/Gate.io public APIs, Coin Metrics community,
Deribit, Alternative.me, Google Trends, FRED (free key), and optionally CoinGlass
($29/mo tier) — plus the in-house Binance 5-minute lake for execution research.

## Disclaimer

This is a personal research project. Nothing here is investment advice, and past backtest
performance does not predict live performance. No live capital is deployed.

---

Drew Verzino · [drew.verzino@gmail.com](mailto:drew.verzino@gmail.com)
