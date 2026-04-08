# FC Book Signal History
**Type:** experiments  **Updated:** 2026-04-07  
**Tags:** #fc #ic #signal #v4 #experiments

## Summary

FC (Funding Carry) book — v4 architecture. New book with no direct v3 predecessor.
IC horizon: **7 trading days**. Estimation window: W=70d.

**Current status:** Day-0 baseline (session 14 migration). No autoresearch experiments run yet.

---

## Book Design

FC answers: *which direction does carry favor for this asset right now?*

9 features (10 designed; `funding_magnitude` removed after orthogonality check: r=-0.951 with
`funding_carry`, correlation > 0.70 threshold, lower IC so removed).
All prior weights = 1.0 (symmetric carry, no long/short directional bias).

| Feature | Sign convention | Assets |
|---------|-----------------|--------|
| funding_carry | -z of 14d avg funding (neg avg → long earns carry) | All |
| funding_persistence | +z of persist_frac (stable sign → durable carry) | All |
| oi_carry_pressure | -z of (OI_z × sign(funding)) (high OI + pos funding = short carry) | All |
| relative_funding | xs_standardize(-funding_14d_panel) (most-neg-funding = best long) | All |
| funding_momentum | xs_standardize(Δfunding_4wk_panel) (rising funding = building short carry) | All |
| cme_basis | -z of basis (contango = institutional short carry) | BTC only |
| funding_stability | +z of 1/rolling_std (stable carry = reliable signal) | All |
| vrp | +z of (DVOL - RealVol) (high VRP = options-enriched carry) | BTC/ETH only |
| options_term_structure | -z of (near - far IV) (normal term structure = durable carry) | BTC/ETH only |

BTC-only: cme_basis. BTC/ETH-only: vrp, options_term_structure. NaN for alts handled by IC weighting.

Equal-weight baseline w̄ = 1/9 ≈ 0.111. Floor δ=0.05.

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
| 14 | — | Day-0 baseline (migration, no experiments) | TBD |

*First autoresearch run on v4 will populate this table.*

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
