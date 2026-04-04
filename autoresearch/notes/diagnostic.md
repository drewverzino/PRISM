# PRISM Diagnostic Report

Generated: 2026-04-04T23:50:48
IS period: 2022-01-01 to 2025-03-14
Baseline Sharpe: 1.6434
N weeks: 152

## 1. Vol Utilization

| Metric | Value |
|--------|-------|
| Target vol | 15.0% |
| Realized vol | 19.1% |
| Utilization | 127.5% |

**By regime:**
| Regime | Realized Vol |
|--------|-------------|
| trending | 25.1% |
| choppy | 16.6% |
| stress | 0.0% |

**Sizing chain:**
| Stage | Value |
|-------|-------|
| Mean |net forecast| | 0.2934 |
| Mean conviction | 0.9577 |
| Mean exposure scalar | 0.8442 |
| Mean |weight| per rebal | 0.3020 |
| Granularity killed | 5.8% |
| CUSUM zeroed | 92.3% |

## 2. Drawdown Attribution

| Start | End | Depth | Weeks | Primary Regime | Total Return |
|-------|-----|-------|-------|----------------|-------------|
| 2023-02-20 | 2023-10-23 | -14.7% | 36 | ctl | 4.2% |
| 2024-11-04 | 2024-12-30 | -10.5% | 9 | tfl | -3.9% |

## 3. Regime PnL Decomposition

| Regime | Sharpe | CAGR | Max DD | % Time | % PnL |
|--------|--------|------|--------|--------|-------|
| trending | 1.54 | 47.2% | -14.3% | 25.0% | 30.7% |
| choppy | 1.74 | 33.7% | -10.6% | 75.0% | 69.3% |
| stress | 0.00 | 0.0% | 0.0% | 0.0% | 0.0% |

## 4. Signal Contribution Per Book (Leave-One-Out)

Baseline Sharpe: 1.6434

| Book | Ablated Sharpe | Marginal Sharpe | Rank |
|------|----------------|-----------------|------|
| TFL | 1.1134 | +0.5300 | 2 |
| TFS | 1.6764 | -0.0330 | 4 |
| CTL | 1.3791 | +0.2643 | 3 |
| CTS | 1.0865 | +0.5569 | 1 |

## 5. IC Natural Horizons

| Book | 1d IC | 3d IC | 7d IC | 14d IC | 28d IC | Peak H | Natural H IC |
|------|--------|--------|--------|--------|--------|--------|-------------|
| TFL | 0.0050 | 0.0364 | 0.0698 | 0.0685 | 0.0714 | 28d | 0.0698 |
| TFS | 0.0329 | 0.0486 | 0.0252 | 0.0251 | -0.0482 | 3d | 0.0486 |
| CTL | 0.0079 | 0.0248 | 0.0249 | 0.0130 | 0.0149 | 7d | 0.0249 |
| CTS | 0.0311 | 0.0369 | 0.0697 | 0.0645 | 0.1160 | 28d | 0.1160 |

## 6. Dead Weight Detection

| Book | Marginal Sharpe | Natural H IC | Recommendation |
|------|-----------------|--------------|----------------|
| TFS | -0.0330 | 0.0486 | **INVESTIGATE** |

## 7. Cross-Book Correlation

**Full-sample mean |Spearman| correlation:**

| Pair | |Corr| |
|------|--------|
| TFL|TFS | 0.148 |
| TFL|CTL | 0.104 |
| TFL|CTS | 0.110 |
| TFS|CTL | 0.062 |
| TFS|CTS | 0.029 |
| CTL|CTS | 0.057 |

**Regime-conditional |Spearman| correlation:**

_trending:_
| Pair | |Corr| |
|------|--------|
| TFL|TFS | 0.163 ⚠ |
| TFL|CTL | 0.092 |
| TFL|CTS | 0.170 ⚠ |
| TFS|CTL | 0.133 |
| TFS|CTS | 0.040 |
| CTL|CTS | 0.080 |

_choppy:_
| Pair | |Corr| |
|------|--------|
| TFL|TFS | 0.142 |
| TFL|CTL | 0.095 |
| TFL|CTS | 0.173 ⚠ |
| TFS|CTL | 0.055 |
| TFS|CTS | 0.027 |
| CTL|CTS | 0.055 |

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
- TRENDING: tfl|tfs = 0.163 > 0.15
- TRENDING: tfl|cts = 0.170 > 0.15
- CHOPPY: tfl|cts = 0.173 > 0.15
