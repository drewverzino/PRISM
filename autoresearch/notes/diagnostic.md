# PRISM Diagnostic Report

Generated: 2026-04-11T19:08:51
IS period: 2020-01-01 to 2025-01-04
Baseline Sharpe: 1.2464
N weeks: 247

## 1. Vol Utilization

| Metric | Value |
|--------|-------|
| Target vol | 15.0% |
| Realized vol | 15.7% |
| Utilization | 104.9% |

**By regime:**
| Regime | Realized Vol |
|--------|-------------|
| trending | 20.5% |
| choppy | 14.8% |
| stress | 15.4% |

**Sizing chain:**
| Stage | Value |
|-------|-------|
| Mean |net forecast| | 0.2563 |
| Mean conviction | 0.9324 |
| Mean exposure scalar | 0.6354 |
| Mean |weight| per rebal | 0.0579 |
| Granularity killed | 9.4% |
| CUSUM zeroed | 0.0% |

## 2. Drawdown Attribution

| Start | End | Depth | Weeks | Primary Regime | Total Return |
|-------|-----|-------|-------|----------------|-------------|
| 2021-04-30 | 2021-08-20 | -5.1% | 17 | choppy | 4.2% |
| 2021-10-29 | 2022-01-07 | -6.5% | 11 | choppy | 1.9% |
| 2022-03-04 | 2022-04-01 | -5.2% | 5 | choppy | 4.4% |
| 2022-09-23 | 2023-02-24 | -17.6% | 23 | choppy | 0.5% |
| 2023-06-02 | 2023-10-27 | -11.4% | 22 | choppy | -1.8% |
| 2023-12-01 | 2023-12-15 | -8.0% | 3 | trending | 1.2% |
| 2024-04-19 | 2024-10-04 | -5.5% | 25 | choppy | 4.5% |
| 2024-12-13 | 2024-12-27 | -8.1% | 3 | trending | -7.2% |

## 3. Regime PnL Decomposition

| Regime | Sharpe | CAGR | Max DD | % Time | % PnL |
|--------|--------|------|--------|--------|-------|
| trending | 1.22 | 28.5% | -8.0% | 13.4% | 17.1% |
| choppy | 1.17 | 18.8% | -17.6% | 80.6% | 70.9% |
| stress | 2.52 | 47.5% | -3.9% | 6.1% | 12.0% |

## 4. Signal Contribution Per Book (Leave-One-Out)

Baseline Sharpe: 1.2464

| Book | Ablated Sharpe | Marginal Sharpe | Rank |
|------|----------------|-----------------|------|
| TF | 0.7082 | +0.5382 | 1 |
| CT | 1.3080 | -0.0616 | 3 |
| FC | 0.8293 | +0.4171 | 2 |

## 5. IC Natural Horizons

| Book | 1d IC | 3d IC | 7d IC | 14d IC | 28d IC | Peak H | Natural H IC |
|------|--------|--------|--------|--------|--------|--------|-------------|
| TF | -0.0029 | 0.0066 | 0.0227 | 0.0520 | 0.0330 | 14d | 0.0000 |
| CT | 0.0186 | 0.0329 | 0.0536 | 0.0846 | 0.0890 | 28d | 0.0000 |
| FC | 0.0121 | 0.0235 | 0.0432 | 0.0460 | 0.0373 | 14d | 0.0432 |

## 6. Dead Weight Detection

| Book | Marginal Sharpe | Natural H IC | Recommendation |
|------|-----------------|--------------|----------------|
| CT | -0.0616 | 0.0000 | **REMOVE_CANDIDATE** |

## 7. Cross-Book Correlation

**Full-sample mean |Spearman| correlation:**

| Pair | |Corr| |
|------|--------|
| TF|CT | 0.097 |
| TF|FC | 0.098 |
| CT|FC | 0.092 |

**Regime-conditional |Spearman| correlation:**

_trending:_
| Pair | |Corr| |
|------|--------|
| TF|CT | 0.000 |
| TF|FC | 0.000 |
| CT|FC | 0.000 |

_choppy:_
| Pair | |Corr| |
|------|--------|
| TF|CT | 0.000 |
| TF|FC | 0.000 |
| CT|FC | 0.000 |

_stress:_
| Pair | |Corr| |
|------|--------|
| TF|CT | 0.000 |
| TF|FC | 0.000 |
| CT|FC | 0.000 |

_No correlation flags — all pairs below 0.15 threshold._
