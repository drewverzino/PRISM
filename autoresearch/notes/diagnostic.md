# PRISM Diagnostic Report

Generated: 2026-04-04T22:36:56
IS period: 2022-01-01 to 2025-03-14
Baseline Sharpe: 1.3474
N weeks: 152

## 1. Vol Utilization

| Metric | Value |
|--------|-------|
| Target vol | 15.0% |
| Realized vol | 19.6% |
| Utilization | 130.4% |

**By regime:**
| Regime | Realized Vol |
|--------|-------------|
| trending | 24.7% |
| choppy | 17.5% |
| stress | 0.0% |

**Sizing chain:**
| Stage | Value |
|-------|-------|
| Mean |net forecast| | 0.2917 |
| Mean conviction | 0.9577 |
| Mean exposure scalar | 0.8442 |
| Mean |weight| per rebal | 0.3064 |
| Granularity killed | 4.9% |
| CUSUM zeroed | 92.3% |

## 2. Drawdown Attribution

| Start | End | Depth | Weeks | Primary Regime | Total Return |
|-------|-----|-------|-------|----------------|-------------|
| 2022-11-07 | 2023-01-02 | -5.1% | 9 | ctl | -3.3% |
| 2023-02-20 | 2023-10-16 | -14.8% | 35 | ctl | 0.8% |
| 2024-11-04 | 2025-02-24 | -12.2% | 17 | ctl | -0.1% |

## 3. Regime PnL Decomposition

| Regime | Sharpe | CAGR | Max DD | % Time | % PnL |
|--------|--------|------|--------|--------|-------|
| trending | 1.52 | 45.4% | -14.2% | 25.0% | 35.5% |
| choppy | 1.30 | 25.5% | -12.5% | 75.0% | 64.5% |
| stress | 0.00 | 0.0% | 0.0% | 0.0% | 0.0% |

## 4. Signal Contribution Per Book (Leave-One-Out)

Baseline Sharpe: 1.3474

| Book | Ablated Sharpe | Marginal Sharpe | Rank |
|------|----------------|-----------------|------|
| TFL | 1.0422 | +0.3052 | 2 |
| TFS | 1.3825 | -0.0351 | 4 |
| CTL | 1.1333 | +0.2141 | 3 |
| CTS | 1.0410 | +0.3064 | 1 |

## 5. IC Natural Horizons

| Book | 1d IC | 3d IC | 7d IC | 14d IC | 28d IC | Peak H | Natural H IC |
|------|--------|--------|--------|--------|--------|--------|-------------|
| TFL | 0.0031 | 0.0341 | 0.0658 | 0.0659 | 0.0680 | 28d | 0.0658 |
| TFS | 0.0325 | 0.0484 | 0.0248 | 0.0247 | -0.0486 | 28d | 0.0484 |
| CTL | 0.0080 | 0.0247 | 0.0248 | 0.0128 | 0.0151 | 7d | 0.0248 |
| CTS | 0.0338 | 0.0426 | 0.0823 | 0.0591 | 0.0829 | 28d | 0.0829 |

## 6. Dead Weight Detection

| Book | Marginal Sharpe | Natural H IC | Recommendation |
|------|-----------------|--------------|----------------|
| TFS | -0.0351 | 0.0484 | **INVESTIGATE** |

## 7. Cross-Book Correlation

**Full-sample mean |Spearman| correlation:**

| Pair | |Corr| |
|------|--------|
| TFL|TFS | 0.152 ⚠ |
| TFL|CTL | 0.101 |
| TFL|CTS | 0.080 |
| TFS|CTL | 0.062 |
| TFS|CTS | 0.032 |
| CTL|CTS | 0.043 |

**Regime-conditional |Spearman| correlation:**

_trending:_
| Pair | |Corr| |
|------|--------|
| TFL|TFS | 0.167 ⚠ |
| TFL|CTL | 0.091 |
| TFL|CTS | 0.154 ⚠ |
| TFS|CTL | 0.133 |
| TFS|CTS | 0.071 |
| CTL|CTS | 0.099 |

_choppy:_
| Pair | |Corr| |
|------|--------|
| TFL|TFS | 0.146 |
| TFL|CTL | 0.092 |
| TFL|CTS | 0.134 |
| TFS|CTL | 0.055 |
| TFS|CTS | 0.033 |
| CTL|CTS | 0.053 |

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
- FULL_SAMPLE: tfl|tfs = 0.152 > 0.15
- TRENDING: tfl|tfs = 0.167 > 0.15
- TRENDING: tfl|cts = 0.154 > 0.15
