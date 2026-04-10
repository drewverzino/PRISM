# TF Book Signal History
**Type:** experiments  **Updated:** 2026-04-10  
**Tags:** #tf #ic #signal #v4 #experiments

## Summary

TF (Trend Following) book — v4 architecture. Replaces TFL + TFS from v3.
IC horizon: **14 trading days** (corrected from 5d in S17-0; natural horizon confirmed by IC decay curve).
Estimation window: W=63d.

**Current status:** Session 21 complete (10-asset universe). TF IC at **+0.052** (14d). Convexity scaler (S20 keep on 5-asset) re-tested on 10-asset universe — net negative (TF IC 0.052→0.050, composite −0.002283) → ablated. DFA Hurst scaler (coeff=0.3) net negative on 10-asset (composite −0.001269) → ablated. All TF scaler stubs are now no-ops. TF additive layer is unchanged from S18.

---

## Book Design

TF answers: *which direction does trend favor for this asset right now?*

10 additive features + scaler layer (S19). **Active additive features (prior_weight > 0):** 7 of 10.

| Feature | Sign convention | Prior weight | Assets | Notes |
|---------|-----------------|--------------|--------|-------|
| tsmom_7d | +z of 7d log return | 2× (long-side) | All | |
| tsmom_21d | +z of EWM(21d log return, span=5) | 2× (long-side) | All | S18-31: EWM span=3; S18-61: span=5 (half-life ~3.6d) |
| tsmom_63d | +z of 63d log return | **0.0 (ABLATED S15-4)** | All | Overlaps CT cycle signals at both 5d and 14d horizon; S17-11 retest confirmed |
| oi_momentum | +z of EWM(pct_change(EWM(OI,3), 14), 10) | 2× (long-side) | All | Re-enabled S17-1; S17-2 post-EWM span=3; S18-85 pre-smooth raw OI span=3; S18-35 post-smooth span=10 |
| xsmom_21d | xs_standardize(21d return panel) | **0.0 (ABLATED S16-1)** | All | Adds CT|TF corr at both 5d (S16-1) and 14d (S17-10 retest) |
| btc_leadlag | xs_standardize(EWM-3d(BTC 7d return) → alts) | 1× | Alts only | EWM smoothing S17-4; 14d window tested and discarded (S17-12) |
| breadth | xs_standardize(mkt_breadth × sign(14d return)) | 1× | All | |
| vol_dispersion | xs_standardize((park_vol / mean_vol) × sign(tsmom_7d)) | 1× | All | tsmom_7d sign basis confirmed correct (S17-3a, S17-13 retests) |
| gex | -z of gex_normalized | 1× | BTC/ETH only | |
| options_call_put_volume | +z of 5d rolling CPV ratio | 1× | BTC/ETH only | |

Prior weight asymmetry (long-side 2×): Dobrynskaya (2021) shows mean reversion on short side in crypto.

BTC/ETH-only features (gex, options_cpv) return NaN for alts — IC weighting renormalizes.

### Scaler Layer (S19 — v2 addendum)

Applied multiplicatively to the IC-weighted additive composite **before** `np.tanh`.
Scalers modulate conviction magnitude without changing the direction the additive signals voted on.
Active scalers are applied unconditionally; stubs are no-ops until their coefficient is set > 0.

| Scaler | Formula | Bounds | Status | Notes |
|--------|---------|--------|--------|-------|
| `adx_scaler` | ADX(14) / 25 | [0.5, 1.5] | **ABLATED S20** (no-op: 1.0) | Composite −0.000758 alone; ablated. Crypto 24/7 may produce structurally lower ADX than session markets. |
| `skewness_scaler` | 1 − 0.3×tanh(skew_z/2) | [0.7, 1.3] | **ABLATED S20** (no-op: 1.0) | Composite −0.000163 alone; ablated. Multiplicative combination with other scalers amplified losses. |
| `convexity_scaler` | 1 + 0.3×tanh(convexity_z/2) | [0.7, 1.3] | **ABLATED S21** (no-op: 1.0) | S20 keep on 5-asset (+0.000794); S21 10-asset retest: TF IC 0.052→0.050, avg_corr +0.005, composite −0.002283. Alts have noisier trend structure; 21d quadratic convexity is less predictive on 10-asset. |
| `autocorr_scaler` | 1 + 0.5×autocorr_20d | [0.5, 1.5] | **ABLATED S20** (`_AUTOCORR_COEFF=0.0`) | Overlaps tsmom_7d and btc_leadlag. |
| `hurst_scaler` | (1 + coeff×(H−0.5)×2).clip(0.5,1.5) | [0.5, 1.5] | **ABLATED S21** (`_HURST_COEFF=0.0`) | DFA (126d window) valid; net −0.001 composite at coeff=0.3. Uninformative in choppy regime (80.6% of IS time, H≈0.5). Possible future: regime-gate to trending-only. |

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
| 17 | s17-4 | btc_leadlag 3d EWM smoothing (BTC daily noise before alt assignment) | +0.042 | 14d |
| 18 | s18-31 | tsmom_21d EWM smoothing span=3 (reduce 21d window noise at 14d eval) | +0.026 composite | 14d |
| 18 | s18-61 | tsmom_21d EWM span 3→5 (half-life ~3.6d; sweet spot for 21d return smoothing) | +0.032 composite | 14d |
| 18 | s18-85 | oi_momentum pre-smooth raw OI (span=3) before pct_change (pre-smoothing > post-smoothing) | +0.036 composite | 14d |
| 18 | s18-33/34/35 | oi_momentum post-EWM progressive: span=3→5→7→10 | **+0.052** | 14d |
| 20 | s20-convexity | convexity_scaler kept on 5-asset universe (+0.000794 composite) | **+0.054** | 14d |
| 21 | s21-universe | 10-asset universe baseline. Convexity and Hurst both net negative → all scalers ablated | **+0.052** | 14d |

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

**S19/S20 scaler triage:**

| Experiment | Description | Result |
|-----------|-------------|--------|
| s20-adx | adx_scaler only (S19 addition) | Composite −0.000758 vs S18; ablated |
| s20-skewness | skewness_scaler only (S19 addition) | Composite −0.000163 vs S18; ablated |
| s20-autocorr | autocorr_scaler `_AUTOCORR_COEFF=0.5` | Composite −0.000404; overlaps tsmom_7d + btc_leadlag |
| s20-hurst | hurst_scaler `_HURST_COEFF=0.4` (R/S method) | 52.5% of H values outside [0,1]; R/S method requires ≥180d window |
| s21-hurst-dfa | hurst_scaler DFA method `_HURST_COEFF=0.3`, window=126d | DFA values valid in [0,1]; composite −0.001269 vs no-Hurst baseline; ablated |
| s21-convexity-10a | convexity_scaler active on 10-asset | TF IC 0.052→0.050, avg_corr +0.005, composite −0.002283; ablated on 10-asset |
| s20-52wk | 52-week high/low TF additive | TF IC −0.010, avg_corr +0.011, composite −0.006752 |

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
