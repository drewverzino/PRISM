# FC Book Signal History
**Type:** experiments  **Updated:** 2026-04-08  
**Tags:** #fc #ic #signal #v4 #experiments

## Summary

FC (Funding Carry) book — v4 architecture. New book with no direct v3 predecessor.
IC horizon: **7 trading days**. Estimation window: W=70d.

**Current status:** Session 18 complete. FC IC at **+0.043** (7d). S18 improvements: VRP frac_diff (d=0.4) for stationarity + clip ±5, funding_momentum double EWM, funding_persistence EWM. FC funding_stability EWM causes PBO regression — reverted and locked.

---

## Book Design

FC answers: *which direction does carry favor for this asset right now?*

9 features (10 designed; `funding_magnitude` removed after orthogonality check: r=-0.951 with
`funding_carry`). **Post-S15 active features (prior_weight > 0):** 6 of 9.

| Feature | Sign convention | Prior weight | Assets | Notes |
|---------|-----------------|--------------|--------|-------|
| funding_carry | -z of 14d avg funding | **0.0 (ABLATED S15-3)** | All | IC=-0.036 at 7d; identical to CT funding_extreme |
| funding_persistence | +z of EWM(persist_frac, span=3) (21d window) | 1× | All | S18-42: EWM smooth before standardization; 21d optimal (S17-3b: 14d discarded; S17-9c: 28d discarded) |
| oi_carry_pressure | -z of (OI_z × sign(funding)) | **0.0 (ABLATED S15-3)** | All | IC=-0.042 at 7d |
| relative_funding | xs_standardize(-funding_14d_panel) | 1× | All | |
| funding_momentum | xs_standardize(EWM(EWM(Δfunding_4wk,3),3)) | 1× | All | S18-15: pre-smooth span=3; S18-70: post-smooth span=3; 28d diff window optimal |
| cme_basis | -z of basis | **0.0 (ABLATED S15-3)** | BTC only | IC=-0.053 at 7d; weekday gaps |
| funding_stability | +z of 1/rolling_std (28d window) | 1× | All | IC=+0.014; derivative indicator — span=252 correct; **EWM LOCKED OUT** (S18-64/65/66: PBO regression at all spans) |
| vrp | frac_diff(DVOL-RealVol, d=0.4).clip(±5), span=504 | 1× | BTC/ETH only | S17-7: span=504; S18-13: frac_diff d=0.4 (stationarity); S18-46: clip ±5 |
| options_term_structure | -z of (near - far IV) | 1× | BTC/ETH only | |

Active features: funding_persistence, relative_funding, funding_momentum, funding_stability, vrp, options_term_structure.
Equal-weight baseline w̄ = 1/6 ≈ 0.167 (over active features). Floor δ=0.05.

---

## Orthogonality Note

`funding_magnitude` (+z of |14d_avg|) was removed during FC design.
IC correlation with `funding_carry`: r = -0.951, exceeding the 0.70 threshold.
`funding_carry` retained (IC +0.058 vs magnitude IC -0.045).
See: `analysis/v4_ic_diagnostics/fc_orthogonality.txt`

---

## IC History (kept experiments)

| Session | Experiment | Description | IC (7d) |
|---------|-----------|-------------|---------|
| 15 | baseline | Day-0 (v4 migration, session 14) | +0.023 |
| 15 | s15-3 | Ablation: funding_carry + oi_carry_pressure + cme_basis (all negative IC) | **+0.042** |
| 17 | s17-7 | vrp normalization span 252→504 (VRP moves in vol cycles; 2yr baseline) | +0.042 (avg_corr -0.002) |
| 18 | s18-13 | VRP frac_diff d=0.4 (fractional differentiation for stationarity; VRP is highly persistent) | +0.024 composite |
| 18 | s18-15 | funding_momentum EWM pre-smooth span=3 before 28d diff | +0.025 composite |
| 18 | s18-42 | funding_persistence EWM span=3 before ts_standardize | +0.028 composite |
| 18 | s18-46 | VRP clip ±5 after frac_diff (extreme VRP outliers during vol regime changes) | +0.028 composite |
| 18 | s18-70 | funding_momentum double EWM (post-smooth span=3 after diff) | **+0.043** |

Note: S17-7 did not change FC IC (+0.042100 ≈ stable) but reduced avg_corr from 0.102 to 0.100.

**S18 PBO diagnostic (FC):** FC funding_stability EWM at any span (3/5/7) adds PBO +0.125 per step. Root cause: stability signal responds to funding regimes; pre-smoothing amplifies IS-specific regime periods. funding_stability EWM is locked out permanently.

---

## Discard Summary (FC window optimization discards)

| Experiment | Description | Result |
|-----------|-------------|--------|
| s17-3b | funding_persistence 21→14d | FC IC +0.042→+0.038; shorter windows hurt FC carry signals |
| s17-8c | funding_stability span 252→504 | FC IC drops; derivative indicators need 1yr baseline, not 2yr |
| s17-9c | funding_persistence 21→28d | FC IC +0.042→+0.033; 21d is optimal (3× IC horizon) |
| s17-10 | funding_momentum diff 28→21 | FC IC +0.042→+0.040; 28d (4-week) optimal for carry regime detection |

**FC Window Invariants (confirmed S17):**
- funding_persistence: 21d (3× IC horizon)
- funding_stability: 28d
- funding_momentum: 28d (4-week carry cycle)
- vrp: span=504 (vol cycle indicator)
- All other FC windows: as originally calibrated — never shorten.

---

## v3 Context

FC has no direct v3 equivalent. Funding carry was present in v3 as:
- TFL-5 (funding carry signal, session 1): avg_corr 0.357→0.346. Modest effect.
- CTS-2 (funding decline gating): IC -0.011→+0.022 (transition gating applied)

The v4 FC book elevates funding carry from a supporting signal to a dedicated book,
with orthogonal carry-specific features (persistence, stability, VRP, term structure)
that were not tested in v3. This is the primary area of unexplored research space.

---

## Design Constraints

- All features normalize to [-1, +1] via `z_score_normalize() → tanh(z/2)`
- Orthogonality gate: |rolling 63d IC corr| < 0.70 with existing features
- Within-book IC weights: James-Stein shrinkage λ=0.30, floor δ=0.05
- No directional prior asymmetry (unlike TF) — carry can favor long or short equally
- **Cycle indicators** (vrp): span=504 EWM baseline
- **Derivative/stability indicators** (funding_stability): span=252 EWM baseline
