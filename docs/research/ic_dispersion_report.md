# PRISM — IC / ICIR + Dispersion Report (Pass 1)

Config `combined_e2_bv26`, window 2019-11-01..2026-06-13, 18 traded assets; realized arith Sharpe 0.952.

> Return convention: simple (exp(log)-1) for level metrics; IC rank-invariant. All return-level metrics (Sharpe, PnL, MCTR, OLS battery, path-Sharpe) use SIMPLE returns; IC/ICIR is rank-invariant. Universe: all 18 assets.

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

- path-Sharpe mean 0.963, std 0.508 over 15 paths
- regime-mix R^2 = 0.817 (trending coef 6.47, stress coef 1.50)

## 5. Transfer coefficient (signal vs construction)

combined IC 0.0144, realized IR 0.952

| avg corr | breadth | theoretical IR | transfer coef |
|---|---|---|---|
| rho=0.0 | 936 | 0.440 | 2.166 |
| rho=0.3 | 153 | 0.178 | 5.350 |
| rho=0.5 | 99 | 0.143 | 6.676 |

## 6. OLS forecast->return battery (Alexei)

- R^2 0.0002, beta 0.0176 (NW t 6.35), n 40684
- rolling-beta std 0.0204 (coefficient stability)
- Jarque-Bera p 0 (normality); Breusch-Pagan p 0.768 (homoscedasticity); Ljung-Box p 3.25e-98, Durbin-Watson 1.92 (serial corr)

## 7. PnL decomposition

- win rate 0.505, avg win 0.0082, avg loss -0.0072, profit factor 1.16
- annualized turnover 31.77, implied hold 11d
- per regime: trending: Sharpe 1.77 (n=478), choppy: Sharpe 0.75 (n=1677), stress: Sharpe -0.48 (n=162)

## Figures

![ICIR](../../analysis/ic_dispersion/figures/icir_per_book.png)
![IC by regime](../../analysis/ic_dispersion/figures/ic_by_regime.png)
![Path Sharpe vs regime](../../analysis/ic_dispersion/figures/path_sharpe_vs_regime.png)

## Implied next intervention

Dispersion is **regime-driven and concentrated in stress** (per-regime Sharpe +1.77 / +0.75 / −0.48; path-Sharpe R²=0.82), where **TF has significantly negative IC** (−0.109, NW t=−2.20). Transfer coefficient >1 ⇒ the at-risk exposure is **directional/beta, not cross-sectional selection**. Lever: **Pass 2 factor decomposition → a causal market-beta hedge** (Pass 2 shows the stress loss is a residual short-market tilt; hedging compresses the regime dispersion). See `docs/research/ic_dispersion_pass1_summary.md` and `..._pass2_summary.md`.
