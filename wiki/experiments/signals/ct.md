# CT Book Signal History
**Type:** experiments  **Updated:** 2026-04-07  
**Tags:** #ct #ic #signal #v4 #experiments

## Summary

CT (Contrarian) book — v4 architecture. Replaces CTL + CTS from v3.
IC horizon: **21 trading days**. Estimation window: W=84d.

**Current status:** Day-0 baseline (session 14 migration). No autoresearch experiments run yet.

---

## Book Design

CT answers: *which direction does positioning extreme / valuation cycle favor for this asset?*

10 features spanning on-chain, derivatives, and macro regime signals:

| Feature | Sign convention | Prior weight | Assets |
|---------|-----------------|--------------|--------|
| mvrv_zscore | +z of MVRV frac-diff (504d window) | 1× | BTC/ETH only |
| funding_extreme | -z of 14d avg funding (extreme neg = long) | 1× | All |
| dvol_fear | -z of DVOL (high IV = fear = contrarian long) | 1× | BTC/ETH only |
| liquidation_cascade | +z of 7d liq total (cascade = capitulation) | 1× | All |
| oi_percentile | -z of OI vs 90d percentile (exhaustion = reversal) | 1× | All |
| fear_greed_extreme | -z of Fear & Greed (extreme fear = long) | 1× | All |
| recession_momentum | +z of 30d pct_change in recession prob | 1× | All |
| long_short_extreme | -z of L/S ratio (crowd short = contrarian long) | 1× | All |
| iv_skew_25d | +z of put-call IV skew (steep = fear premium) | 1× | BTC/ETH only |
| pc_oi_ratio | +z of put/call OI ratio (high = hedge demand) | 1× | BTC/ETH only |

BTC/ETH-only features (mvrv_zscore, dvol_fear, iv_skew_25d, pc_oi_ratio) return NaN for alts.

---

## IC History (kept experiments)

| Session | Experiment | Description | IC (21d) |
|---------|-----------|-------------|----------|
| 14 | — | Day-0 baseline (migration, no experiments) | TBD |

*First autoresearch run on v4 will populate this table.*

---

## v3 Predecessor IC History (CTL + CTS, for reference)

| Book | IC range (kept experiments) | Natural horizon |
|------|-----------------------------|-|
| CTL | 0.0232 → 0.0249 | 7d (flat 3-28d, event-driven) |
| CTS | -0.0629 → 0.1160 | 28d (monotone to 28d) |

Key v3 findings carried forward into CT design:
- **Transition gating** (session 3 discovery): level-based signals fire persistently; gate by DIRECTION CHANGE — e.g. MVRV elevated AND 14d declining → fires at bull-to-bear transition
- **MVRV/NUPL redundancy**: NUPL dropped (r=0.997 with MVRV after frac-diff). MVRV only.
- **CTS window 252d** (not 63d): annual context prevents persistent firing in sustained bull runs
- **OI exhaustion replaces leverage crowding** (session 2): event-driven (price at 28d high + OI declining)
- **Signal-agreement modulation** (session 5): CTS suppressed to 40% when opposing net direction of other books

---

## Design Constraints

- Activation pattern from v3: at least 2 of N features must fire above threshold for full signal
- Within-book IC weights: James-Stein shrinkage λ=0.30, floor δ=0.05
- Orthogonality gate: |rolling 63d IC corr| < 0.70 with existing features
- IC horizon 21d reflects CTS's biweekly cadence (strongest IC at 28d in v3; 21d is conservative)
