# PRISM v1 — Original Config
**Type:** performance  **Updated:** 2026-04-07  
**Tags:** #v1 #config #baseline #performance

## Summary
Pre-IC-gating baseline. Monolithic TSMOM signal (no horizon split). Static component weights. 321-week extended period. PBO 0.250, Sharpe 1.568. Used as benchmark for all subsequent configs.

## Findings

| Metric | v1 Result |
|--------|-----------|
| CPCV mean SR | — |
| PBO | 0.250 |
| MaxDD | -18.5% |
| Sharpe | 1.568 |
| CAGR | +31.5% |
| Decay slope | -0.475 SR/yr |
| Params | 13/25 |

- Frozen in `configs/v1_original/`
- Session improvements applied before v1 snapshot: sessions 1-6 autoresearch (89 experiments, 29 kept)
- Signal-agreement modulation: ACTIVE
- Adaptive IC gating: NOT active
- Horizon IC blend: NOT active
- Adaptive vol target: NOT active

## Cross-references
- [[performance/v2_adaptive_ic]]
- [[performance/v4_current]]
- [[architecture/signal_books]]
