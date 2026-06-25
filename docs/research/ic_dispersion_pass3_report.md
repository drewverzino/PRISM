# PRISM — Causal Beta-Hedge Validation (Pass 3)

Config `combined_e2_bv26`, 18 assets, SIMPLE returns. Causal rolling market beta (90d window, 1-period lag).

> Causal β: mean -0.039, range [-0.24, 0.16]. The hedge uses only past data; this is the tradeable test of the Pass-2 idealization. **Hedge trading cost is not modeled** (a short-market crypto hedge largely self-funds via received funding); full cost modeling is follow-up.


## Gate comparison — unhedged vs causally hedged

| gate | unhedged | hedged | target |
|---|---|---|---|
| Realized Sharpe (wk) | 1.001 | 0.858 | — |
| CPCV mean Sharpe | 1.007 | 0.964 | — |
| **CPCV path-Sharpe std** | 0.515 | 0.319 | lower is better |
| CPCV % positive | 15/15 | 15/15 | 15/15 |
| PBO | 0.625 | 0.375 | < 0.30 |
| **Bootstrap CI lower** | 0.378 | 0.380 | > 0.40 |
| **DSR p-value** | 1.000 | 0.776 | < 0.05 |

## Per-regime Sharpe (daily) — does the hedge remove the stress drag?

| regime | unhedged | hedged |
|---|---|---|
| trending | 1.77 | 1.75 |
| choppy | 0.75 | 0.81 |
| stress | -0.48 | -1.94 |

![causal beta](../../analysis/ic_dispersion/figures/causal_beta.png)

## Interpretation

_Filled by the researcher: did the causal hedge move bootstrap-lower / DSR (via a lower CPCV path-Sharpe std)? How much of the Pass-2 idealized benefit survived causality?_
