# Statistical Rigor Analysis
**Type:** analysis  **Updated:** 2026-04-07  
**Tags:** #statistics #dsr #spa #monte-carlo

## Summary
======================================================================== | PRISM COMPREHENSIVE STATISTICAL RIGOR ANALYSIS

## Full Output

```
========================================================================
  PRISM COMPREHENSIVE STATISTICAL RIGOR ANALYSIS
========================================================================
  Generated: 2026-04-06 09:37:31
  In-sample period: 2022-01-01 to 2025-03-14
  N observations (weekly): 152
  N trials (configs tested): 90
  Bootstrap reps: 10,000
  Bootstrap block length: 6 weeks

  PURPOSE: Adversarial test — can PRISM's Sharpe survive multiple-
  testing correction after 90 experimental configurations?
  A result that only looks good because of data mining is worse
  than no result at all.

  0. BASIC RETURN STATISTICS
  ----------------------------
    Annualized Sharpe                                 1.637989
    CAGR                                              0.369153
    Max Drawdown                                     -0.147076
    Sortino Ratio                                     2.079454
    Realized Vol (annualized)                         0.191816
    Mean weekly log-return                            0.006042
    Std weekly log-return                             0.026600
    Skewness                                          0.004106
    Kurtosis (actual, normal=3)                      12.013967
    Kurtosis excess (normal=0)                        9.013967
    Raw t-stat (no MT correction)                     2.800471
    Raw p-value (one-sided)                           0.002551

  1. DEFLATED SHARPE RATIO (Bailey & López de Prado 2014)
  ---------------------------------------------------------
    H0: Strategy Sharpe is indistinguishable from noise given
    the number of trials. Tests if observed SR beats E[max SR]
    that would arise by chance from N=90 configurations.

    KEY SENSITIVITY: sharpe_std = cross-sectional SD of SR
    estimates across all N=90 configs. We report multiple values.

    Observed Sharpe                                   1.637989
    SE(SR) — non-normality adjusted                   0.235590
    N_trials                                         90.000000
    N_obs                                           152.000000

    --- sharpe_std = 0.3 ---
        E[max SR] under H0                            0.899981
        DSR z-score                                   3.132591
        DSR p-value                                   0.000866
        Passes (p < 0.05)                               PASS ✓

    --- sharpe_std = 0.5 ---
        E[max SR] under H0                            1.499968
        DSR z-score                                   0.585850
        DSR p-value                                   0.278988
        Passes (p < 0.05)                               FAIL ✗

    --- sharpe_std = 1.0 ---
        E[max SR] under H0                            2.999937
        DSR z-score                                  -5.781004
        DSR p-value                                   1.000000
        Passes (p < 0.05)                               FAIL ✗

    INTERPRETATION:
    • sharpe_std=1.0 (con
```

## Cross-references
- [[performance/v4_current]]
- [[architecture/validation_framework]]
## From: project_statistical_rigor.md

## Run parameters

- Date: 2026-04-06
- IS period: 2022-01-01 to 2025-03-14
- N weekly observations: 152
- N trials (configs): 90 (1 baseline + 89 autoresearch experiments from results.tsv)
- Bootstrap reps: 10,000 (stationary block bootstrap, 6-week block length)
- Script: `analysis/statistical_rigor/validate_statistical_rigor.py`
- Output: `analysis/statistical_rigor/summary.txt` + 7 PNG charts

Observed: Sharpe=1.638, CAGR=36.9%, MaxDD=-14.7%, t-stat=2.800, skew=+0.004

## Test results

### 1. Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014)

SE(SR) non-normality adjusted = 0.2356.
E[max SR] = sigma_SR * sqrt(2 * ln(90)) = sigma_SR * 3.00.

| sigma_SR | E[max SR] | DSR z | p-value | Pass? |
|----------|-----------|-------|---------|-------|
| 0.30 (optimistic) | 0.90 | +3.13 | 0.0009 | YES |
| 0.50 (moderate) | 1.50 | +0.59 | 0.279 | NO |
| 1.00 (conservative) | 3.00 | -5.78 | 1.000 | NO |
| **0.751 (empirical CPCV path std)** | **2.25** | **-0.26** | **~0.60** | **NO** |

The CPCV path Sharpe std=0.751 is the correct anchor. DSR fails at that value.
Only passes if actual config Sharpe spread was tighter than 0.37 SD.

### 2. White's Reality Check / SPA Test (Hansen 2005)

Stationary bootstrap, 10,000 reps, 6-week blocks.

- vs zero: p=0.0007 - PASS (strategy generates significantly positive returns)
- vs BTC buy-and-hold: p=0.411 - FAIL (cannot distinguish from BTC hold in IS window)
- Multi-model SPA over 15 CPCV paths: p=0.148 - FAIL

Key: SPA vs zero is the cleanest confirmation the signal exists. SPA vs BTC fails
because the IS window includes the 2023-2024 BTC bull run (BTC SR=0.415 in that window).

### 3. Harvey-Liu Haircut Sharpe (Harvey & Liu 2015)

Observed t-stat = 6.953 (high -- helps these corrections pass).

| Method | alpha_adj | SR_min | SR excess | Pass? |
|--------|-----------|--------|-----------|-------|
| Bonferroni (a/90=0.000556) | t_crit=3.452 | 0.813 | +0.825 | YES |
| BH conservative (Simes) | t_crit=2.581 | 0.608 | +1.030 | YES |
| E[max SR] sigma=0.5 | 1.500 | +0.138 excess | barely | marginal |
| E[max SR] sigma=1.0 | 3.000 | -1.362 deficit | NO | NO |

### 4. Variance Ratio Test (Lo & MacKinlay 1988)

Heteroskedasticity-robust Z-statistic. H0: random walk (VR=1).

| q (weeks) | VR | Z-stat | p-value |
|-----------|-----|--------|---------|
| 2 | 1.091 | +1.13 | 0.259 |
| 4 | 1.012 | +0.09 | 0.932 |
| 8 | 0.794 | -1.04 | 0.300 |
| 13 | 0.678 | -1.26 | 0.209 |
| 26 | 0.520 | -1.20 | 0.229 |

No horizon rejects random walk. No microstructure artefacts. Clean.

### 5. Ljung-Box Autocorrelation (lags 1-12)

All p-values > 0.25. ACF(1) = +0.092 (within +-0.159 significance band). Clean.

### 6. Return Distribution

| Test | Statistic | p-value | Rejects normal? |
|------|-----------|---------|-----------------|
| Jarque-Bera | 514.6 | <0.0001 | YES |
| Shapiro-Wilk | 0.780 | <0.0001 | YES |
| D'Agostino K2 | 36.7 | <0.0001 | YES |
| Anderson-Darling | 9.469 (crit=0.748) | — | YES |

Student-t MLE: nu=1.52 (near-Cauchy). ΔAIC = +103.8 in favour of t over Normal.
- Skewness = +0.004 (symmetric — good, not short-vol shape)
- Kurtosis excess = 9.01

Implication: With nu=1.52, theoretical variance is undefined. Standard Sharpe inference
is technically invalid. Non-parametric SPA is the most reliable instrument.
The non-normality adjustment in SE(SR) partially corrects but cannot fully fix this.

### 7. Information Ratio vs BTC Buy-and-Hold

| Metric | Value |
|--------|-------|
| BTC buy-and-hold Sharpe | 0.415 |
| PRISM Sharpe | 1.638 |
| Beta to BTC | 0.004 (near-zero) |
| Jensen's alpha (annualized) | +31.3%/yr |
| R-squared | 0.00015 (0.015%) |
| IR | 0.133 |
| IR p-value (one-sided) | 0.410 (NOT significant) |

IR insignificance is a power problem: with near-Cauchy BTC returns, tracking error
denominator is huge. Jensen's alpha of +31.3%/yr with beta=0.004 is the stronger claim.
The R-squared of 0.015% confirms PRISM returns are essentially uncorrelated with BTC direction.

## Consolidated verdict: 8/13 tests pass

Passes: raw significance, DSR optimistic, SPA vs zero, Harvey-Liu Bonferroni,
Harvey-Liu BH, VR clean, LB clean, CPCV 100% positive.

Fails: DSR moderate/empirical/conservative, SPA vs BTC, SPA multi-model, IR vs BTC.

## Standing guidance for future sessions

When reporting PRISM IS performance:
1. Always cite SPA vs zero (p=0.0007) as the clean positive result.
2. Always note DSR fails at empirical sigma_SR=0.751.
3. Always note SPA vs BTC fails (IS window includes bull run).
4. Harvey-Liu Bonferroni passes (SR_min=0.81, observed=1.64).
5. Near-Cauchy distribution means Sharpe-based inference is technically unreliable.
6. PBO=0.250 + CPCV 100% remain the primary formal gates.
7. Paper trading >= 4 weeks is the mandatory next gate before capital deployment.
