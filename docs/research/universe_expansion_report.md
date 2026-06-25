# PRISM — Universe Expansion Causal Test (18 vs 18+7)

Added a-priori (by liquidity/history, NOT IC): ATOM, TRX, XLM, ETC, HBAR, ALGO, XTZ. Simple returns, identical config, causal IC curation decides which trade.

> **Causal curation kept 7/7 of the new alts: ATOM, TRX, XLM, ETC, HBAR, ALGO, XTZ.** Baseline traded 18/18; expanded traded 25/25.


## Gate comparison

| gate | 18-asset | 18+7 | target |
|---|---|---|---|
| Realized Sharpe (wk) | 0.952 | 0.884 | — |
| CPCV mean Sharpe | 0.963 | 0.825 | — |
| CPCV path-Sharpe std | 0.491 | 0.429 | lower better |
| CPCV % positive | 15/15 | 15/15 | 15/15 |
| PBO | 0.250 | 0.125 | < 0.30 |
| Bootstrap CI lower | 0.366 | 0.252 | > 0.40 |
| DSR p-value | 1.000 | 1.000 | < 0.05 |

## Interpretation — expansion DILUTES; keep the 18

Adding 7 a-priori-selected (liquidity/history, **not** IC) liquid alts **lowered** the realized Sharpe
**0.952 → 0.884** and the CPCV mean **0.963 → 0.825**, and moved the key failing gate the **wrong way**:
**bootstrap-lower 0.366 → 0.252**. DSR still fails. The causal point-in-time curation **kept all 7** (they
clear the 0.08 IC-sum threshold), so this isn't a data-coverage reject — their signal is simply **weaker than
the incumbent 18**, so they dilute the cross-sectional routing rather than add useful breadth. (CPCV
path-Sharpe std fell slightly, 0.491 → 0.429, and PBO "improved" 0.25 → 0.125 — but the mean dilution
dominates and PBO is a noisy, non-canonical diagnostic; neither offsets the Sharpe/bootstrap loss.)

This **re-confirms the documented prior** (blanket 25-asset expansion halved the Sharpe) — now **causally**,
on current data, with a fresh candidate set and the post-remediation curation, so it is not a lookahead
artifact. The Fundamental Law's breadth gain requires the new assets' IC to match the incumbents'; here it
does not — and structurally it can't, because the strongest book (CT) is on-chain BTC/ETH-only, so new alts
feed only the weaker TF/FC books. **The 18-asset IC-screened universe is the sweet spot. Do not expand.**

