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

## Interpretation — the hedge FAILS causal validation

The causal hedge compresses the CPCV path-Sharpe std (0.515→0.319) — the dispersion mechanism is real — but
buys it by lowering the mean Sharpe (1.00→0.86), so the two cancel and **the failing gates do not move**
(bootstrap-lower 0.378→0.380, DSR still fails). It makes the **stress regime far worse** (−0.48→−1.94): the
trailing β is stale at regime transitions, so entering stress (net market-up, per Pass 2) the hedge shorts
into the rally and amplifies the loss. **The Pass-2 benefit was a full-sample-β in-sample artifact; it does
not survive causality.** The beta-hedge lever is closed. Honest bottom line: real-but-marginal,
regime-dispersed, paper-only edge. See `docs/research/ic_dispersion_pass3_summary.md`.
