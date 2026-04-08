# TF Book Signal History
**Type:** experiments  **Updated:** 2026-04-08  
**Tags:** #tf #ic #signal #v4 #experiments

## Summary

TF (Trend Following) book — v4 architecture. Replaces TFL + TFS from v3.
IC horizon: **14 trading days** (corrected from 5d in S17-0; natural horizon confirmed by IC decay curve).
Estimation window: W=63d.

**Current status:** Session 17 complete. TF IC at +0.042 (14d). Track 1 exhausted — all
ablation-restore attempts failed at 14d horizon.

---

## Book Design

TF answers: *which direction does trend favor for this asset right now?*

10 features. **Active features (prior_weight > 0):** 7 of 10.

| Feature | Sign convention | Prior weight | Assets | Notes |
|---------|-----------------|--------------|--------|-------|
| tsmom_7d | +z of 7d log return | 2× (long-side) | All | |
| tsmom_21d | +z of 21d log return | 2× (long-side) | All | |
| tsmom_63d | +z of 63d log return | **0.0 (ABLATED S15-4)** | All | Overlaps CT cycle signals at both 5d and 14d horizon; S17-11 retest confirmed |
| oi_momentum | +z of 14d OI pct_change (EWM span=3) | 2× (long-side) | All | Re-enabled S17-1 (14d window = 14d IC horizon); EWM smoothing S17-2 |
| xsmom_21d | xs_standardize(21d return panel) | **0.0 (ABLATED S16-1)** | All | Adds CT|TF corr at both 5d (S16-1) and 14d (S17-10 retest) |
| btc_leadlag | xs_standardize(EWM-3d(BTC 7d return) → alts) | 1× | Alts only | EWM smoothing S17-4; 14d window tested and discarded (S17-12) |
| breadth | xs_standardize(mkt_breadth × sign(14d return)) | 1× | All | |
| vol_dispersion | xs_standardize((park_vol / mean_vol) × sign(tsmom_7d)) | 1× | All | tsmom_7d sign basis confirmed correct (S17-3a, S17-13 retests) |
| gex | -z of gex_normalized | 1× | BTC/ETH only | |
| options_call_put_volume | +z of 5d rolling CPV ratio | 1× | BTC/ETH only | |

Prior weight asymmetry (long-side 2×): Dobrynskaya (2021) shows mean reversion on short side in crypto.

BTC/ETH-only features (gex, options_cpv) return NaN for alts — IC weighting renormalizes.

---

## IC History (kept experiments)

| Session | Experiment | Description | IC (at natural horizon) | Horizon |
|---------|-----------|-------------|------------------------|---------|
| 15 | baseline | Day-0 (v4 migration, session 14) | -0.005 | 5d |
| 15 | s15-4 | Ablation: tsmom_63d prior_weight 2.0→0.0 | **+0.003** | 5d |
| 16 | s16-1 | Ablation: oi_momentum + xsmom_21d (cross-book corr at 5d) | +0.003 | 5d |
| 17 | s17-0 | **IC horizon corrected 5d→14d** (natural horizon; IC decay peaks at 14d) | **+0.038** | 14d |
| 17 | s17-1 | oi_momentum re-enabled (14d window = 14d IC horizon; correct alignment) | +0.040 | 14d |
| 17 | s17-2 | oi_momentum EWM smoothing span=3; clip ±10→±5 | +0.041 | 14d |
| 17 | s17-4 | btc_leadlag 3d EWM smoothing (BTC daily noise before alt assignment) | **+0.042** | 14d |

---

## Discard Summary (notable Signal-1 discards)

| Experiment | Description | Result |
|-----------|-------------|--------|
| s17-3a | vol_dispersion sign: tsmom_7d→tsmom_21d | avg_corr +0.008; discard |
| s17-9 | tsmom_7d 3d EWM smoothing | Composite -0.0003; EWM on accumulated returns = information loss |
| s17-10 | xsmom_21d restore (0.0→1.0) at 14d horizon | TF IC -0.0024; CT|TF corr +0.002; still overlapping |
| s17-11 | tsmom_63d restore (0.0→1.0) at 14d horizon | TF IC -0.011; 63d overlaps CT at 14d (same as 5d) |
| s17-12 | btc_leadlag window 7d→14d | TF IC +0.0003 but corr +0.005; 7d captures lead, 14d = CT overlap |
| s17-13 | vol_dispersion sign: tsmom_7d→tsmom_21d (retest) | TF IC -0.002; corr +0.007; 7d confirmed |

**Track 1 exhausted after S17.** All ablation-restores tested at 14d horizon failed.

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
