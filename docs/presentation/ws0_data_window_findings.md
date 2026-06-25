# WS0 — Backtest window extension: findings

**Date:** 2026-06-24 · Branch: `feature/regime-ic-optimization` · Workstream 0 of the
regime-aware IC-optimization spec. Question: *how far back can the backtest go, and does
more data help the marginal edge?*

## Data coverage (after WS0 backfill)

The `prism.db` was extended backward via the project's `BackfillOrchestrator`
(`prism.db.pre_ws0_backup` preserved). True per-source floors:

| Signal family | Earliest | Feeds |
|---|---|---|
| **Spot** OHLCV (yfinance) | **2014-09-17** (BTC/LTC), 2017-11 (ETH) | TF momentum, breadth, BTC lead-lag |
| **On-chain** MVRV/NUPL (Coin Metrics) | **2011-01-01** (BTC), 2015 (ETH) | CT valuation cycle |
| **Funding** (Gate.io) | **2019-11-18** | CT funding-extreme, FC (entire book), HMM `funding_level` |
| **Open interest** (Gate.io) | **2023-10-11** | TF OI momentum, CT OI exhaustion |

**The funding floor is fundamental, not an API limit:** Gate's funding endpoint paginates to
contract inception, and the BTC USDT-perp launched ~2019 — earlier funding does not exist on
an accessible venue. So the *full* funding/derivatives strategy genuinely cannot run before
~2019, and the complete signal set (incl. OI) only from ~2023.

## Graceful degradation — already works

The pipeline runs on whatever signals exist at each point in time, **without failing on sparse
data**, because the machinery already degrades cleanly:
- Books use NaN-aware composites (a book runs on its available signals, re-normalized).
- `blend_v4` (`src/regime/blender.py:259-261`) falls back to the **rule-based regime gate**
  (spot-derivable, available back to 2014) when the HMM posterior is absent.
- Causal IC routing gives ~0 weight to signals/assets with no history.

The only hard gate was the `START` date passed to the FeatureStore (`2019-11-01`) — which
existed because the *data* did. With the backfill, an extended run from 2015 executes cleanly:
TF active from 2015-01, CT on-chain from 2015-06, FC empty until funding (2019-11).

## Activity guard (`min_active_assets`, `pipeline_v4.py`)

Added a minimum-activity guard: when fewer than `min_active_assets` names carry a position after
the granularity filter, the rebalance holds **cash** (`_cash_held_rebals` tracked in
`sizing_diagnostics`). **Default 1 = strict no-op** (the dense funding-era universe is unaffected
and bit-exact); raise to ~3 to protect the sparse early era from trading on thin, noisy signal.

## The honest result — more data does NOT add alpha

Empirical, `combined_e2_bv26`, causal pipeline:

| Window | Obs | Sharpe |
|---|---|---|
| **2019+ (full funding-era strategy)** | 345 | **~0.85** ✅ — the real edge |
| 2015+ extended, guard ON (min_active=3) | 583 | 0.52 |
| └ pre-2019 sub-period (TF + CT-onchain only) | 238 | **−0.11** (guard holds cash 129×) |
| 2015+ extended, guard OFF | 583 | 0.41 |
| └ pre-2019 sub-period | 238 | −0.49 |

**Conclusion:** extending the backtest to 2015 nearly doubles the sample but **dilutes** the
Sharpe, because the thin early-era strategy (momentum + on-chain, no funding, 2-3 asset breadth)
was unprofitable (−0.49). The activity guard pulls that to near-flat (−0.11) by sitting out when
breadth is absent — a legitimate robustness gain — but it manufactures no alpha. The edge is
**recent and funding/regime-dependent, not a timeless anomaly.**

## What this means for reporting
- **Reported window stays 2019+ (~0.85).** The 2015+ extension is a *labeled diagnostic*, not a
  headline — and a valuable one: it is hard evidence the edge isn't a stale, over-mined anomaly.
- For the interview: *"I extended my backtest to 2015 and found my pre-funding-era thin strategy
  was negative, so I report 2019-onward as my honest window."* That is the rigorous answer to
  "why does your backtest start in 2019?"
