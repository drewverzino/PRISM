# Config v3 — Level 1 Adaptive Horizon IC Gating

**Frozen:** 2026-04-06
**Status:** Active config. Extends v2 with sub-horizon IC gating inside TFL-1.
**Derived from:** v2 + Level 1 hierarchy analysis

## Key Change from v2

**TSMOM horizon split:** The single "tsmom" component in TFL `_BASE_WEIGHTS`
is split into three independent entries ("tsmom_7d", "tsmom_14d", "tsmom_28d")
so `_adaptive_blend()` can gate each horizon by trailing Spearman IC.

- Prior weights preserve Han, Kang & Ryu (2024): 0.25 / 0.35 / 0.40
- Total TSMOM budget unchanged: `_W_ORIG` (2/12)
- IC gating uses same infrastructure: 63d window, 7d horizon, 0.02 threshold
- Zero new parameters. Zero changes to `_adaptive_blend()`.
- `_tfl_tsmom()` returns `tuple[Series, Series, Series]` instead of `Series`

## Motivation

Decay diagnosis showed:
- 7d IC: +0.075 → +0.076 (stable)
- 14d IC: +0.177 → +0.092 (decaying, slope -0.019/yr, p=0.002)
- 28d IC: +0.124 → -0.015 (crossed zero)

Under v2, 28d retained 40% weight despite negative IC because Level 3
gating treated "tsmom" as a monolith. Level 1 gating fixes this: the 28d
sub-component gets zeroed when its IC falls below 0.02, and its weight
redistributes to 7d and 14d automatically.

## Files Changed (vs v2)
- books/tfl.py — TSMOM split + `_BASE_WEIGHTS` updated (9 entries, was 7)
- books/tfs.py, ctl.py, cts.py — unchanged from v2
- regime/templates.py — unchanged from v1/v2

## Parameter Budget
13/25 (unchanged from v2)
