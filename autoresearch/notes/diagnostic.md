# PRISM Diagnostic Report

Generated: 2026-04-10T00:25:16
IS period: 2020-01-01 to 2025-01-04
Baseline Sharpe: 0.9369
N weeks: 247

## 1. Vol Utilization

| Metric | Value |
|--------|-------|
| Target vol | 15.0% |
| Realized vol | 19.6% |
| Utilization | 130.4% |

**By regime:**
| Regime | Realized Vol |
|--------|-------------|
| trending | 29.3% |
| choppy | 18.0% |
| stress | 10.2% |

**Sizing chain:**
| Stage | Value |
|-------|-------|
| Mean |net forecast| | 0.2414 |
| Mean conviction | 0.9330 |
| Mean exposure scalar | 0.6420 |
| Mean |weight| per rebal | 0.3423 |
| Granularity killed | 24.8% |
| CUSUM zeroed | 0.0% |

## 2. Drawdown Attribution

| Start | End | Depth | Weeks | Primary Regime | Total Return |
|-------|-----|-------|-------|----------------|-------------|
| 2022-05-06 | 2022-07-08 | -12.8% | 10 | choppy | -1.4% |
| 2022-10-07 | 2022-12-02 | -10.5% | 9 | choppy | 1.3% |
| 2023-01-06 | 2024-02-16 | -21.4% | 59 | choppy | -5.1% |
| 2024-04-12 | 2024-10-04 | -8.8% | 26 | choppy | 0.8% |
| 2024-12-13 | 2024-12-27 | -10.9% | 3 | trending | -9.9% |

## 3. Regime PnL Decomposition

| Regime | Sharpe | CAGR | Max DD | % Time | % PnL |
|--------|--------|------|--------|--------|-------|
| trending | 0.67 | 21.6% | -10.9% | 13.4% | 14.3% |
| choppy | 0.94 | 18.4% | -14.5% | 80.6% | 74.1% |
| stress | 3.42 | 41.9% | -1.9% | 6.1% | 11.6% |

## 4. Signal Contribution Per Book (Leave-One-Out)

Baseline Sharpe: 0.9369

| Book | Ablated Sharpe | Marginal Sharpe | Rank |
|------|----------------|-----------------|------|
| TF | 0.7307 | +0.2062 | 2 |
| CT | 0.7953 | +0.1417 | 3 |
| FC | 0.5861 | +0.3509 | 1 |

## 5. IC Natural Horizons

| Book | 1d IC | 3d IC | 7d IC | 14d IC | 28d IC | Peak H | Natural H IC |
|------|--------|--------|--------|--------|--------|--------|-------------|
| TF | -0.0071 | 0.0013 | 0.0211 | 0.0510 | 0.0283 | 14d | 0.0000 |
| CT | 0.0186 | 0.0329 | 0.0536 | 0.0846 | 0.0890 | 28d | 0.0000 |
| FC | 0.0121 | 0.0235 | 0.0432 | 0.0460 | 0.0373 | 14d | 0.0432 |

## 6. Dead Weight Detection

_No dead weight detected — all books contribute positively._

## 7. Cross-Book Correlation

**Full-sample mean |Spearman| correlation:**

| Pair | |Corr| |
|------|--------|
| TF|CT | 0.092 |
| TF|FC | 0.113 |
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
