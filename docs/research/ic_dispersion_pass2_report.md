# PRISM — Factor / Idiosyncratic Decomposition (Pass 2)

Config `combined_e2_bv26`, window 2019-11-01..2026-06-13.

> DESCRIPTIVE / in-sample. The PCA model uses the common-history window ['2021-05-11', '2026-06-13']; the market-beta attribution uses the full-period equal-weight market factor.


## 1. PCA factor structure

- explained variance ratio: [0.688, 0.035, 0.033]
- PC1 loadings all positive (market factor): True

## 2. Overall market attribution

- market beta -0.049 (NW t -2.78), factor R^2 0.033
- total Sharpe 0.82 vs idiosyncratic Sharpe 0.87

## 3. Market-beta by regime (the decisive test)

| regime | market beta | NW t | factor R^2 | total Sharpe | idio Sharpe | n |
|---|---|---|---|---|---|---|
| trending | 0.010 | 0.19 | 0.001 | 1.64 | 1.58 | 478 |
| choppy | -0.061 | -3.49 | 0.057 | 0.65 | 0.51 | 1677 |
| stress | -0.084 | -2.57 | 0.187 | -0.58 | 0.42 | 162 |

## 4. Idiosyncratic cross-sectional IC (market stripped)

| book | raw mean IC | idiosyncratic mean IC | delta |
|---|---|---|---|
| tf | -0.0014 | -0.0026 | -0.0013 |
| ct | 0.0288 | 0.0316 | +0.0028 |
| fc | 0.0157 | 0.0158 | +0.0001 |

![beta by regime](../../analysis/ic_dispersion/figures/beta_by_regime.png)

## Interpretation

The stress loss is **NOT** bad idiosyncratic bets and **NOT** a long-into-crashes beta. Idiosyncratic alpha
is **positive in every regime** (stress idio Sharpe +0.42). The stress loss is the strategy's roughly-constant
**short-market tilt** (β=−0.08, a designed consequence of the regime templates) losing money because the
high-vol stress regime is net market-**up** in this sample; the same tilt *helps* in choppy. Beta-hedged vs
raw Sharpe by regime: {1.58, 0.51, +0.42} vs {1.64, 0.65, −0.58} — a market hedge **roughly halves the
cross-regime dispersion (range 2.22→1.16) at a slightly higher overall Sharpe (0.82→0.87).** Stripping the
market barely changes the books' cross-sectional IC (it doesn't mask the cross-sectional signal).

**Lever:** build a *causal* market-beta-hedge overlay (rolling/lagged β, not full-sample) and re-run DSR /
bootstrap-lower / WFCV-10. This is Paleologo factor-neutralization as an overlay — Rule-6 compliant (no
template-weight change). **Caveat:** IS / descriptive; stress n=162; the beta-hedged Sharpes use a full-sample
beta and are an upper bound. See `docs/research/ic_dispersion_pass2_summary.md`.
