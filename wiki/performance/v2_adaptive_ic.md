# PRISM v2 — Adaptive IC-Weighted Signal Gating
**Type:** performance  **Updated:** 2026-04-07  
**Tags:** #v2 #config #adaptive-ic #carver #level3

## Summary
Book-level IC gating via Carver (2015) forecast combination. Monthly refit (21d), 63-day lagged Spearman IC. Components with IC ≤ 0.02 gated off. 8 new signals (2 per book). PBO improved 0.250 → 0.125 (best robustness to that point). Frozen in `configs/v2_adaptive_ic/`.

## Findings

| Metric | v2 Result | vs v1 |
|--------|-----------|-------|
| CPCV mean SR | 1.328 | — |
| PBO | **0.125** | 0.250 → 0.125 |
| MaxDD | -22.6% | worse |
| Sharpe | 1.239 | worse |
| CAGR | +27.6% | worse |
| Decay slope | -0.372 SR/yr | improved |
| Params | 13/25 | unchanged |

### Level 3 IC Gating (component weights within books)
- Carver (2015) forecast combination applied inside each signal book
- Monthly refit (every 21 trading days)
- 63-day lagged Spearman IC vs book-specific forward returns: TFL 7d, TFS 3d, CTL 7d, CTS 28d
- IC is LAGGED: at time t, uses signals from [t-70, t-7] paired with returns from [t-63, t]. No lookahead.
- Components with IC ≤ 0.02 gated off until next refit
- Unequal prior weights: original components 2×, new components 1×
- CTS: gate-then-min (gate off bad components before min-of-components blend)

### 8 New Signals
- TFL: fear_greed momentum, google_trends momentum
- TFS: DXY momentum (macro), breadth deterioration (fear_greed)
- CTL: DVOL fear spike, extreme fear_greed
- CTS: DVOL vol decline, google_trends decline

### Key Finding
v2 improved PBO from 0.250 → 0.125 (best robustness ever) but Sharpe/CAGR declined vs v1.
The robustness improvement is structural — more diversified signal set provides better OOS stability.

## Cross-references
- [[performance/v1_original]]
- [[performance/v3_horizon_ic]]
- [[performance/v4_current]]
- [[architecture/signal_books]]
