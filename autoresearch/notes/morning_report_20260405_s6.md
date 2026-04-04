# Overnight Autoresearch Report — 2026-04-05 (Session 6)

## Session Summary
- **Branch:** autoresearch/20260404-2100
- **Experiments:** 17 run, 4 kept, 13 discarded
- **Stop reason:** Research agenda Tier A exhausted, Tier B experiments producing
  diminishing returns. Session produced one major breakthrough (CTS gate relaxation).

## Score Progression
- Start composite: 0.031740
- End composite: 0.039063
- Net change: +0.007323 (+23.1%)

## IC Breakdown (start vs. end)
| Book | Start IC | End IC | Delta |
|------|----------|--------|-------|
| TFL | 0.066 | 0.070 | +0.004 |
| TFS | 0.048 | 0.049 | +0.001 |
| CTL | 0.025 | 0.025 | +0.000 |
| CTS | 0.083 | 0.116 | +0.033 |

## Tier 3 Comparison (start vs. end)
| Metric | Start | End | Delta |
|--------|-------|-----|-------|
| Sharpe | 1.412 | 1.643 | +0.231 |
| CAGR | 31.0% | 36.9% | +5.9pp |
| MaxDD | -14.6% | -14.7% | -0.1pp |
| Calmar | 2.129 | 2.510 | +0.381 |
| Sortino | 1.742 | 2.079 | +0.337 |
| PBO | 0.375 | 0.250 | -0.125 (improved!) |
| CPCV mean | 1.473 | 1.712 | +0.239 |
| portfolio_score | 1.736 | 2.047 | +0.311 |

## Full Pipeline IS Backtest (with risk layers)
- Sharpe: 0.96 -> 1.33 (+0.37)
- CAGR: 15.8% -> 23.6% (+7.8pp)
- MaxDD: -14.0% -> -13.9%
- $20K -> $44K over 194 weeks

## Experiments Summary
| # | Track | Type | Status | Score | Description |
|---|-------|------|--------|-------|-------------|
| 75 | 2 | single | discard | 0.035 | F&G asymmetric gating |
| 76 | 2 | single | discard | 0.032 | DVOL VRP replaces VIX |
| 77 | 1 | single | keep | 0.033 | TFL breadth scaling (+0.004 IC) |
| 78 | 1 | single | keep | 0.033 | TFS autocorr scaling (+0.0002 IC) |
| 79 | 8 | single | keep | 0.033 | CTL vol TS inversion (+0.0001 IC) |
| 80 | 12 | single | discard | 0.032 | CTS momentum context |
| 81 | 1 | single | discard | 0.033 | TFL-3 OI acceleration |
| 82 | 11 | single | discard | 0.033 | CTL ETH/BTC scaling |
| 83 | 1 | single | discard | 0.018 | TFS 2/4 gate (massive fail) |
| 84 | 12 | single | discard | 0.033 | TFL OI-funding interaction |
| 85 | 4 | single | discard | 0.033 | target_scale 0.50->0.40 |
| 86 | 10 | single | discard | 0.033 | dd_full_exit (eval invisible) |
| 87 | 1 | single | **KEEP** | **0.039** | **CTS gate 3/4->2/4 (BREAKTHROUGH)** |
| 88 | 1 | single | discard | 0.039 | CTL gate 2/4->1/4 |
| 89 | 1 | single | discard | 0.037 | CTS weighted-avg blend |
| 90 | 14 | single | discard | 0.039 | CTL signal-agreement modulation |
| 91 | 7 | ablation | discard | 0.025 | TFS ablation (PBO fails) |

## Key Findings
1. **CTS gate relaxation (3/4->2/4) + signal-agreement modulation = synergistic
   breakthrough.** Session 5 tested gate relaxation alone (failed, overfit). Session 5
   also added modulation. Session 6 re-tested with modulation active = Sharpe +0.231,
   PBO improved 0.375->0.250. The two features enable each other.

2. **All 4 books are load-bearing for PBO.** Both TFS ablation (exp 91) and CTS
   ablation (session 5 exp 66) cause PBO to jump from 0.250 to 0.375-0.500.
   No book can be removed without destroying OOS robustness.

3. **Signal-level scalers produce diminishing returns.** The 3 kept scalers (breadth,
   autocorr, vol TS) total +0.001 composite. The architecture is saturated at the
   signal level.

4. **CTL modulation is counterproductive.** CTL's value IS the contrarian entry
   against consensus. Signal-agreement modulation (suppress when opposing) removes
   CTL's purpose entirely. Only applicable to SHORT books that create long-short
   cancellation (CTS, TFS).

5. **PBO 0.375 was pre-existing.** The checkpoint said 0.250 but eval gave 0.375
   for pre-session-6 code. CTS gate relaxation brought it to 0.250.

6. **Full pipeline IS Sharpe 1.33** — exceeds the 0.6-1.2 target range. With PBO at
   0.250 and zero added parameters, this may be legitimate. Deserves careful
   monitoring during paper trading.

## Failure Patterns (new in session 6)
1. F&G gating: activation gate relaxation based on sentiment dilutes IC
2. DVOL VRP: crypto-native VRP doesn't beat equity VIX for CTL
3. Momentum context scaling creates TFL|CTS correlation
4. OI acceleration (2nd derivative) is noisier than 1st derivative
5. OI-funding agreement scaling: disagreement costs > agreement gains
6. target_scale reduction: strategy benefits from above-target vol
7. CTL gate relaxation: needs modulation protection (not available for CTL)
8. CTL modulation: removes CTL's contrarian purpose
9. Min-of-components is correct for CTS (weighted avg dilutes)
10. Short book ablation fails PBO (both TFS and CTS)

## Parameter Budget
13/25 used. Zero parameters added in session 6.
Zero parameters added across 81 experiments (6 sessions).

## Recommended Next Actions
1. **CLAUDE.md update needed:** CTS activation gate is now 2/4 (was 3/4). Update
   the "Known technical decisions" section.
2. **Paper trading readiness:** Full pipeline Sharpe 1.33 with PBO 0.250 suggests
   the strategy is ready for paper trading validation (next phase per spec).
3. **AVAX funding rate backfill:** If CoinGlass provides >1 year of AVAX data, CTS
   expansion to AVAX is the next structural improvement.
4. **Walk-forward OOS test:** Still needed for temporal validation (CPCV is shuffled,
   not chronological). This should be done before paper trading.
5. **Monitor CTS IC 0.116:** Above the 0.10 plausibility threshold. May be genuine
   (28d horizon + relaxed gate) but deserves skepticism until walk-forward confirms.
