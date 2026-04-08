# TF Book Signal History
**Type:** experiments  **Updated:** 2026-04-07  
**Tags:** #tf #ic #signal #v4 #experiments

## Summary

TF (Trend Following) book — v4 architecture. Replaces TFL + TFS from v3.
IC horizon: **5 trading days**. Estimation window: W=63d.

**Current status:** Day-0 baseline (session 14 migration). No autoresearch experiments run yet.

---

## Book Design

TF answers: *which direction does trend favor for this asset right now?*

10 features (reduced to 9 after orthogonality gate removed `oi_momentum_alt`):

| Feature | Sign convention | Prior weight | Assets |
|---------|-----------------|--------------|--------|
| tsmom_7d | +z of 7d log return | 2× (long-side) | All |
| tsmom_21d | +z of 21d log return | 2× (long-side) | All |
| tsmom_63d | +z of 63d log return | 2× (long-side) | All |
| oi_momentum | +z of 14d OI pct_change | 2× (long-side) | All |
| xsmom_21d | xs_standardize(21d return panel) | 1× | All |
| btc_leadlag | xs_standardize(BTC 7d return → alts) | 1× | Alts only |
| breadth | xs_standardize(mkt_breadth × sign(14d return)) | 1× | All |
| vol_dispersion | xs_standardize((park_vol / mean_vol) × sign(tsmom_7d)) | 1× | All |
| gex | -z of gex_normalized | 1× | BTC/ETH only |
| options_call_put_volume | +z of 5d rolling CPV ratio | 1× | BTC/ETH only |

Prior weight asymmetry (long-side 2×): Dobrynskaya (2021) shows mean reversion on short side in crypto.

BTC/ETH-only features (gex, options_cpv) return NaN for alts — IC weighting renormalizes.

---

## IC History (kept experiments)

| Session | Experiment | Description | IC (5d) |
|---------|-----------|-------------|---------|
| 14 | — | Day-0 baseline (migration, no experiments) | TBD |

*First autoresearch run on v4 will populate this table.*

---

## v3 Predecessor IC History (TFL, for reference)

TFL IC range across 66+ kept experiments: **0.0672 → 0.0698** (7d horizon).

Key TFL findings carried forward into TF design:
- Autocorrelation-scaled TSMOM (session 5): adaptive blend vs. fixed 7/14/28d
- BTC lead-lag scaling for alts (session 11): +0.0018 IC
- Vol-dispersion regime scaling (session 5): amplifies during cross-asset divergence
- Breadth confirmation scaling: +0.004 IC (single largest TFL improvement)

---

## Design Constraints

- All features normalize to [-1, +1] via `z_score_normalize() → tanh(z/2)`
- Orthogonality gate: |rolling 63d IC corr| < 0.70 with existing features
- Within-book IC weights: James-Stein shrinkage λ=0.30, floor δ=0.05
- No cross-asset averaging — TF produces one score per (date, asset)
