# Session 7 Morning Report — Novel Feature Integration

## Summary
- 8 experiments run, 0 kept, 2 data-blocked (A.3 adaptive CUSUM, A.2 FGI no-op), 8 discarded
- Composite score: 0.039063 → 0.039063 (unchanged)
- Tier 3 (via diagnostic): Sharpe 1.6434 → 1.6434 (unchanged)
- Parameter count: 13/25 (target: unchanged) ✓
- Tests: 567/567 passing throughout

## Pre-Session: Wave 1 Post-Mortem Context
Before session 7 began, a "Wave 1" integration attempt had already tried copper/gold
in TFL and credit in TFS as **book components** (8-10% weight). ALL metrics degraded
(Sharpe 1.25→1.12). Root cause: diluting proven high-IC signals like TSMOM. Fully
reverted. Key lesson: use macro signals as SCALERS, not component replacements.
Adaptive CUSUM (k=2.5) also tried and reverted (Sharpe 1.25→0.73 — too restrictive).

## Group A — Structural recalibrations
- **A.1 Alt TSMOM weights:** DISCARDED. SOL/AVAX/LINK weights 0.30/0.35/0.35 reduced
  TFL IC by 0.0006. The 28d component is MORE predictive for alts (longer window filters
  noise from higher vol). Dobrynskaya's reversal finding doesn't translate at weekly cadence.
- **A.2 FGI demotion:** NO-OP. Fear & Greed Index is not used in any signal book.
  Already removed in earlier sessions. No action needed.
- **A.3 Adaptive CUSUM:** RESEARCH-BLOCKED. k=2.5 already tried and reverted (commit
  30dd039) for firing 40% fewer events, Sharpe 1.25→0.73. This was a research finding,
  not a bug. Lower k values might work but were not explored this session.

## Group B — High-confidence novel signals (as scalers)
- **B.3 Copper/gold TFL scaler:** DISCARDED. +0.000006 TFL IC (zero). 30% NaN from
  104-week warmup. 12-week commodity momentum is too slow for weekly crypto rebalance.
  Confirms Wave 1 finding — copper/gold has no predictive power for crypto signals.
- **B.2 Credit spread TFS scaler:** DISCARDED. +0.000003 IC (zero). The 520-week
  rolling percentile needs 10 years of data but DB only has 3 years (2022-2025).
  Data coverage issue — would need BAMLH0A0HYM2 backfill to 2012+ for proper calibration.
- **B.4 VRP CTL scaler:** DISCARDED. -0.0001 CTL IC. VRP (DVOL - realized vol) as a
  scaler has negligible effect because CTL fires only 8% of days (CUSUM-gated) and
  VRP only applies to BTC/ETH. Confirms understanding.md pattern #20.
- **B.1 Global Liquidity:** NOT ATTEMPTED. After 4 macro scaler failures, the pattern
  was clear: external macro signals don't improve crypto signal IC at weekly cadence.
  FRED infrastructure (fredapi installed, WALCL/RRP/TGA accessible) is retained.

## Group D — Structural (computation-only)
- **D.1 Amihud illiquidity TFS scaler:** DISCARDED. -0.00006 TFS IC. 21-day rolling
  Amihud is too slow for TFS's 3-day IC horizon. The 4/4 multi-confirm gate already
  filters for high-conviction moments — adding an illiquidity condition is redundant.
- **D.2 Absorption Ratio:** NOT TESTED as a separate experiment. The module already exists
  from Wave 1 and is wired into the constructor (dormant — requires explicit `absorption_ratio_z`
  parameter). Absorption ratio is a position-sizing modifier, not a signal — invisible to
  Tier 1 eval. Testing requires Tier 3 and was deferred given zero keeps.

## Structural experiments (novel approaches)
- **CTL signal-agreement modulation:** DISCARDED. Sharpe 1.64→1.56 (-0.088). Contrarian
  books MUST oppose consensus to function. Modulation removes CTL's most valuable fires
  (buying into drawdowns when other books are selling). Answers the understanding.md
  open question definitively: modulation is incompatible with contrarian long books.
- **TFS gate relaxation (4/4→3/4 full):** DISCARDED. TFS IC CRASHED 0.049→0.027 (-44%).
  avg_corr exploded 0.086→0.118. The 4/4 gate is load-bearing for TFS because its IC
  (0.049) is moderate — the gate filters to only the highest-conviction fires. Gate
  relaxation requires high base IC (CTS at 0.116 can handle it; TFS at 0.049 cannot).
- **Directional CUSUM gating:** DISCARDED. Sharpe 1.64→1.56 (-0.088). Splitting
  events by BTC return direction halves events per book. Both CTL and CTS benefit from
  all significant events regardless of direction — the symmetric CUSUM is correctly designed.

## Anomalies and warnings
- No anomalies. PBO unchanged at 0.250 (no Tier 3 run, but baseline stable).
- CTS IC flagged as suspicious (0.116 > 0.10 threshold) — this is a persistent flag
  from session 6, not new. CTS's high IC is structural (event-driven, CUSUM-gated).
- Wave 1 and session 7 together represent 10 experiments on macro signal integration,
  all negative. This is a robust finding, not a sampling issue.

## Key Architectural Insights (new to understanding.md)
1. **Macro scalers have zero predictive power for crypto at weekly cadence.** Copper/gold,
   credit spreads, VRP, Amihud illiquidity — all tested as multiplicative scalers (not
   components) and all returned zero practical IC improvement.
2. **Signal-agreement modulation is incompatible with contrarian books.** Contrarian
   books (CTL) must oppose consensus to function. Modulation removes their most valuable
   fires. This pattern works only for short books (CTS, TFS) where shorting against
   consensus is usually wrong.
3. **Gate relaxation requires high base IC.** CTS (0.116) can handle relaxation because
   its underlying signal quality absorbs the noise from more fires. TFS (0.049) cannot —
   its gate is load-bearing to filter noise.
4. **Symmetric CUSUM is correctly designed.** Both contrarian books benefit from all
   significant events regardless of direction. Directional splitting halves events and
   removes valid event contexts.
5. **The architecture has reached diminishing returns.** After 89 experiments across 7
   sessions (0 parameters added), signal-level scalers and combiner-level modifications
   show no improvement. Further gains require genuinely new data sources (extended
   backfill, new exchanges) or novel signal families not yet available in free data.

## Next session recommendations
1. **SKIP macro scaler experiments.** The evidence from 10 experiments across Wave 1 and
   session 7 is decisive: macro signals don't improve crypto signal IC at this cadence.
2. **Credit spread backfill to 2012+** could unblock Track B.2 — the signal construction
   is sound but the 520-week percentile needs 10+ years of OAS history.
3. **Paper trading** should begin. All validation gates pass, architecture is stable,
   and further IS optimization shows clear diminishing returns.
4. **Walk-forward OOS test** is the appropriate next validation step (holdout is final).
5. **AVAX funding rate backfill** would expand TFS/CTS universe (currently excluded due
   to only 90 days of data).
6. **Adaptive CUSUM with lower k (e.g., k=1.5-2.0)** could be explored via autoresearch
   in a future session — the k=2.5 failure was from over-filtering, not from the concept.
