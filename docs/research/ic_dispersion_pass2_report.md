# PRISM — Factor / Idiosyncratic Decomposition (Pass 2)

Config `combined_e2_bv26`, window 2019-11-01..2026-06-13, 18 assets, SIMPLE returns.

> DESCRIPTIVE / in-sample. Return-level metrics use simple returns (exp(log)-1); cross-sectional IC is rank-invariant. The PCA model uses the common-history window ['2021-05-11', '2026-06-13']; the market-beta attribution uses the full-period equal-weight market factor.


## 1. PCA factor structure

- explained variance ratio: [0.663, 0.038, 0.035]
- PC1 loadings all positive (market factor): True

## 2. Overall market attribution

- market beta -0.004 (NW t -1.08), factor R^2 0.003
- total Sharpe 0.93 vs idiosyncratic Sharpe 0.97

## 3. Market-beta by regime (the decisive test)

| regime | market beta | NW t | factor R^2 | total Sharpe | idio Sharpe | n |
|---|---|---|---|---|---|---|
| trending | 0.017 | 0.32 | 0.002 | 1.77 | 1.63 | 478 |
| choppy | -0.004 | -1.10 | 0.004 | 0.75 | 0.78 | 1677 |
| stress | -0.077 | -2.65 | 0.187 | -0.48 | 1.05 | 162 |

## 4. Idiosyncratic cross-sectional IC (market stripped)

| book | raw mean IC | idiosyncratic mean IC | delta |
|---|---|---|---|
| tf | -0.0014 | -0.0026 | -0.0013 |
| ct | 0.0288 | 0.0316 | +0.0028 |
| fc | 0.0157 | 0.0158 | +0.0001 |

![beta by regime](../../analysis/ic_dispersion/figures/beta_by_regime.png)

## Interpretation

The stress loss is **NOT** bad idiosyncratic bets and **NOT** a long-into-crashes beta. Idiosyncratic alpha
is **positive in every regime** (stress idio Sharpe +1.05). The stress loss is a **short-market tilt
significant only in stress** (β=−0.077) losing because the high-vol stress regime is net market-**up** here.
Beta-hedged vs raw Sharpe: {1.63, 0.78, +1.05} vs {1.77, 0.75, −0.48} — a market hedge **compresses the
regime-Sharpe range 2.25→0.85 at a higher overall Sharpe (0.93→0.97).** Stripping the market barely changes
the books' cross-sectional IC.

**Lever:** build a *causal* market-beta-hedge overlay (rolling/lagged β) and re-run DSR / bootstrap-lower /
WFCV-10. Paleologo factor-neutralization as an overlay — Rule-6 compliant. **Caveat:** IS; stress n=162; the
β estimate is convention-sensitive (−0.05 log vs −0.004 simple) and the hedged Sharpes use a full-sample β →
optimistic upper bound. See `docs/research/ic_dispersion_pass2_summary.md`.
