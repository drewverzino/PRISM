# PRISM Diagnostic Report

Generated: 2026-04-04T17:35:32
IS period: 2022-01-01 to 2025-03-14
Baseline Sharpe: 0.8392
N weeks: 152

## 1. Vol Utilization

| Metric | Value |
|--------|-------|
| Target vol | 15.0% |
| Realized vol | 19.9% |
| Utilization | 132.4% |

**By regime:**
| Regime | Realized Vol |
|--------|-------------|
| trending | 24.9% |
| choppy | 17.7% |
| stress | 0.0% |

**Sizing chain:**
| Stage | Value |
|-------|-------|
| Mean |net forecast| | 0.2833 |
| Mean conviction | 0.9577 |
| Mean exposure scalar | 0.7705 |
| Mean |weight| per rebal | 0.2756 |
| Granularity killed | 6.3% |
| CUSUM zeroed | 92.3% |

## 2. Drawdown Attribution

| Start | End | Depth | Weeks | Primary Regime | Total Return |
|-------|-----|-------|-------|----------------|-------------|
| 2022-11-07 | 2023-01-02 | -6.6% | 9 | ctl | -5.3% |
| 2023-02-20 | 2023-10-23 | -15.6% | 36 | ctl | 2.7% |
| 2024-07-29 | 2025-03-03 | -18.0% | 32 | ctl | -10.4% |

## 3. Regime PnL Decomposition

| Regime | Sharpe | CAGR | Max DD | % Time | % PnL |
|--------|--------|------|--------|--------|-------|
| trending | 1.49 | 45.2% | -15.0% | 25.0% | 55.9% |
| choppy | 0.55 | 10.3% | -18.3% | 75.0% | 44.1% |
| stress | 0.00 | 0.0% | 0.0% | 0.0% | 0.0% |

## 4. Signal Contribution Per Book (Leave-One-Out)

Baseline Sharpe: 0.8392

| Book | Ablated Sharpe | Marginal Sharpe | Rank |
|------|----------------|-----------------|------|
| TFL | 0.3645 | +0.4747 | 1 |
| TFS | 0.8639 | -0.0247 | 3 |
| CTL | 0.6656 | +0.1735 | 2 |
| CTS | 0.9902 | -0.1510 | 4 |

## 5. IC Natural Horizons

| Book | 1d IC | 3d IC | 7d IC | 14d IC | 28d IC | Peak H | Natural H IC |
|------|--------|--------|--------|--------|--------|--------|-------------|
| TFL | 0.0015 | 0.0334 | 0.0640 | 0.0645 | 0.0651 | 28d | 0.0640 |
| TFS | 0.0507 | 0.0662 | 0.0490 | 0.0284 | -0.0400 | 3d | 0.0662 |
| CTL | 0.0075 | 0.0244 | 0.0246 | 0.0124 | 0.0152 | 7d | 0.0246 |
| CTS | 0.0290 | 0.0321 | 0.0752 | 0.0527 | 0.0973 | 28d | 0.0973 |

## 6. Dead Weight Detection

| Book | Marginal Sharpe | Natural H IC | Recommendation |
|------|-----------------|--------------|----------------|
| TFS | -0.0247 | 0.0662 | **INVESTIGATE** |
| CTS | -0.1510 | 0.0973 | **INVESTIGATE** |

## 7. Cross-Book Correlation

**Full-sample mean |Spearman| correlation:**

| Pair | |Corr| |
|------|--------|
| TFL|TFS | 0.146 |
| TFL|CTL | 0.101 |
| TFL|CTS | 0.050 |
| TFS|CTL | 0.072 |
| TFS|CTS | 0.021 |
| CTL|CTS | 0.076 |

**Regime-conditional |Spearman| correlation:**

_trending:_
| Pair | |Corr| |
|------|--------|
| TFL|TFS | 0.155 ⚠ |
| TFL|CTL | 0.088 |
| TFL|CTS | 0.094 |
| TFS|CTL | 0.162 ⚠ |
| TFS|CTS | 0.064 |
| CTL|CTS | 0.083 |

_choppy:_
| Pair | |Corr| |
|------|--------|
| TFL|TFS | 0.143 |
| TFL|CTL | 0.094 |
| TFL|CTS | 0.065 |
| TFS|CTL | 0.054 |
| TFS|CTS | 0.036 |
| CTL|CTS | 0.082 |

_stress:_
| Pair | |Corr| |
|------|--------|
| TFL|TFS | 0.000 |
| TFL|CTL | 0.000 |
| TFL|CTS | 0.000 |
| TFS|CTL | 0.000 |
| TFS|CTS | 0.000 |
| CTL|CTS | 0.000 |

**Flags (pairs exceeding 0.15 threshold):**
- TRENDING: tfl|tfs = 0.155 > 0.15
- TRENDING: tfs|ctl = 0.162 > 0.15
