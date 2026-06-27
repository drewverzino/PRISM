# PRISM — Factor / Idiosyncratic Decomposition (Pass 2)

Config `combined_e2_bv26`, window 2019-11-01..2026-06-13, 18 assets, SIMPLE returns.

> DESCRIPTIVE / in-sample. Return-level metrics use simple returns (exp(log)-1); cross-sectional IC is rank-invariant. The PCA model uses the common-history window ['2021-05-11', '2026-06-13']; the market-beta attribution uses the full-period equal-weight market factor.


## 1. PCA factor structure

- explained variance ratio: [0.663, 0.038, 0.035]
- PC1 loadings all positive (market factor): True

## 2. Overall market attribution

- market beta -0.004 (NW t -1.09), factor R^2 0.002
- total Sharpe 1.04 vs idiosyncratic Sharpe 1.07

## 3. Market-beta by regime (the decisive test)

| regime | market beta | NW t | factor R^2 | total Sharpe | idio Sharpe | n |
|---|---|---|---|---|---|---|
| trending | 0.040 | 0.72 | 0.012 | 1.95 | 1.64 | 478 |
| choppy | -0.004 | -1.12 | 0.003 | 0.80 | 0.82 | 1677 |
| stress | -0.063 | -2.59 | 0.138 | -0.21 | 1.09 | 162 |

## 4. Idiosyncratic cross-sectional IC (market stripped)

| book | raw mean IC | idiosyncratic mean IC | delta |
|---|---|---|---|
| tf | -0.0014 | -0.0026 | -0.0013 |
| ct | 0.0288 | 0.0316 | +0.0028 |
| fc | 0.0157 | 0.0158 | +0.0001 |

![beta by regime](../../analysis/ic_dispersion/figures/beta_by_regime.png)

## Interpretation

_Filled by the researcher: is the stress loss a conditional market beta (→ factor-neutralize in stress), or idiosyncratic (→ different lever)? Does stripping the market change the books' cross-sectional IC?_
