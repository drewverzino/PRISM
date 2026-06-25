# PRISM — IC / ICIR + Dispersion Report (Pass 1)

Config `combined_e2_bv26`, window 2019-11-01..2026-06-13, 18 traded assets; realized arith Sharpe 0.850.

> All statistics are DESCRIPTIVE. Any selection/pruning decision they motivate must be re-validated causally before it affects trading.


## 1. Per-book ICIR (consistency)

| book | mean IC | std IC | ICIR(ann) | NW t | hit rate | n |
|---|---|---|---|---|---|---|
| tf | -0.0014 | 0.2860 | 0.125 | -0.10 | 0.50 | 2395 |
| ct | 0.0288 | 0.2739 | 0.451 | 1.72 | 0.53 | 2274 |
| fc | 0.0157 | 0.2949 | 0.129 | 1.25 | 0.50 | 2289 |

## 2. IC by regime (dispersion localizer)


**tf**

| regime | mean IC | ICIR | NW t | n |
|---|---|---|---|---|
| trending | 0.0358 | 0.123 | 1.24 | 491 |
| choppy | -0.0045 | -0.016 | -0.31 | 1706 |
| stress | -0.1092 | -0.370 | -2.20 | 162 |

**ct**

| regime | mean IC | ICIR | NW t | n |
|---|---|---|---|---|
| trending | -0.0017 | -0.006 | -0.04 | 468 |
| choppy | 0.0315 | 0.118 | 1.72 | 1644 |
| stress | 0.0889 | 0.299 | 1.58 | 162 |

**fc**

| regime | mean IC | ICIR | NW t | n |
|---|---|---|---|---|
| trending | 0.0173 | 0.061 | 0.69 | 468 |
| choppy | 0.0161 | 0.054 | 1.07 | 1659 |
| stress | 0.0063 | 0.022 | 0.16 | 162 |

## 3. IC by year


**tf**: 2019=0.094, 2020=0.004, 2021=-0.048, 2022=0.005, 2023=0.041, 2024=0.009, 2025=-0.006, 2026=-0.066

**ct**: 2020=0.086, 2021=0.033, 2022=-0.022, 2023=-0.008, 2024=0.021, 2025=0.064, 2026=0.052

**fc**: 2020=-0.022, 2021=0.104, 2022=-0.011, 2023=-0.013, 2024=0.017, 2025=0.031, 2026=-0.027


## 4. Path-Sharpe variance vs regime composition

- path-Sharpe mean 0.861, std 0.511 over 15 paths
- regime-mix R^2 = 0.800 (trending coef 6.44, stress coef 1.45)

## 5. Transfer coefficient (signal vs construction)

combined IC 0.0144, realized IR 0.850

| avg corr | breadth | theoretical IR | transfer coef |
|---|---|---|---|
| rho=0.0 | 936 | 0.440 | 1.933 |
| rho=0.3 | 153 | 0.178 | 4.774 |
| rho=0.5 | 99 | 0.143 | 5.958 |

## 6. OLS forecast->return battery (Alexei)

- R^2 0.0029, beta 0.0183 (NW t 8.45), n 40684
- rolling-beta std 0.0192 (coefficient stability)
- Jarque-Bera p 0 (normality); Breusch-Pagan p 0.00264 (homoscedasticity); Ljung-Box p 0, Durbin-Watson 0.94 (serial corr)

## 7. PnL decomposition

- win rate 0.505, avg win 0.0081, avg loss -0.0073, profit factor 1.14
- annualized turnover 31.77, implied hold 11d
- per regime: trending: Sharpe 1.64 (n=478), choppy: Sharpe 0.65 (n=1677), stress: Sharpe -0.58 (n=162)

## Figures

![ICIR](../../analysis/ic_dispersion/figures/icir_per_book.png)
![IC by regime](../../analysis/ic_dispersion/figures/ic_by_regime.png)
![Path Sharpe vs regime](../../analysis/ic_dispersion/figures/path_sharpe_vs_regime.png)

## Implied next intervention

The dispersion is **regime-driven and concentrated in stress** (per-regime Sharpe +1.64 / +0.65 / −0.58; path-Sharpe R²=0.80), where **TF has significantly negative IC** (−0.109, NW t=−2.20). The transfer coefficient >1 says the at-risk exposure is **directional/beta, not cross-sectional selection**. Lever: **Pass 2 factor decomposition** to test whether the stress damage is a time-varying market beta (if so, factor-neutralize in stress to strip the dispersion while keeping the idiosyncratic edge); secondarily, stress de-risking via the existing off-by-default risk machinery evaluated against the dispersion objective — **not** via re-optimizing the locked template weights.

See `docs/research/ic_dispersion_pass1_summary.md` for the full interpretation, caveats, and presentation call.
