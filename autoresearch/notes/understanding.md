# Portfolio Understanding
**Last updated:** 2026-04-06 (end of session 7, 8 experiments — 0 kept)

## Known Strengths
- TFL TSMOM is the primary alpha source (+0.31 marginal Sharpe)
- BTC lead-lag improves TFL alt signals (exp 57)
- **Signal-agreement modulation** eliminates short-book drag (exp 65-66)
- Choppy exposure 0.80 safely post-modulation (exp 69)
- Transition gating separates books temporally (avg_corr 0.079)
- Zero parameters added across 6 sessions (81 experiments)
- TFS/CTS expanded to SOL/LINK — pipeline Sharpe doubled
- **CTS gate relaxation 3/4->2/4** — MAJOR: Sharpe +0.231, PBO 0.375->0.250
  Enabled BY signal-agreement modulation. Gate relaxation alone fails (session 5 exp 54).
- CPCV 100% positive paths (15/15), mean Sharpe 1.712, PBO 0.250
- Tier 3: Sharpe 1.643, Calmar 2.510, Sortino 2.079
- TFL breadth confirmation scaling (+0.004 IC)
- TFS mean-reversion autocorrelation scaling (+0.0002 IC)
- CTL vol term structure inversion scaling (+0.0001 IC)

## Known Weaknesses
- TFL turnover 9.0x (persistent, costs ~1% NAV/year — dampening fails)
- CTS turnover increased to 8.3x after gate relaxation
- TFS rolling IC unstable (mean -0.025, 39% positive windows)
- TFS marginal Sharpe -0.035 (drag despite positive IC)
- L/S ratio data starts Oct 2023 only — cannot replace VIX in CTL-4
- AVAX excluded from TFS/CTS — only 90 days funding data
- CTL is sole drawdown source (all 3 DDs > 5% attributed to CTL)
- Vol over-utilization 130% (realized 19.6% vs target 15.0%)
- Eval pipeline (_pipeline.py) doesn't include RiskManager — Track 10 experiments invisible to Tier 3

## Architecture Insights

### CTS Gate Relaxation + Signal-Agreement Modulation (Session 6 Breakthrough)
Session 5 exp 54: CTS gate 3/4->2/4 WITHOUT modulation → IC spiked to 0.147 (overfit), discarded.
Session 6 exp 87: CTS gate 3/4->2/4 WITH modulation → IC 0.116, Sharpe +0.231, PBO 0.375->0.250.
The two features are synergistic: modulation protects against false positives from the relaxed gate,
while the relaxed gate provides more CTS fires that improve CPCV diversification (PBO improvement).
This is the critical finding: downstream protection enables upstream relaxation.

### Signal-Level Scalers Hit Diminishing Returns
After 5 sessions, adding scaling factors to existing signals yields +0.001 max. The architecture
is well-optimized. The only path to significant improvement is structural changes (gate relaxation,
modulation logic, component changes) or genuinely new signal families.

### Evaluation Pipeline Limitation
_pipeline.py is immutable and doesn't include RiskManager. This means:
- Risk management changes (drawdown scaling, circuit breakers) invisible to Tier 3
- Only signal-level and combiner-level changes affect evaluation
- Full pipeline CLI backtest needed to validate risk layer changes

### PBO Stochasticity
PBO varies between eval runs. Pre-session-6 PBO was 0.375 (checkpoint said 0.250).
CTS gate relaxation brought it to 0.250. The CSCV splits may have different random seeds.

## Patterns That Don't Work (Don't Repeat)
1-18: [See previous entries — all preserved]
19. **F&G gating on activation gates**: relaxing activation gates based on sentiment extremes allows low-conviction fires that dilute IC (session 6, exp 75)
20. **DVOL VRP replacing VIX for CTL-4**: crypto-native VRP doesn't improve over equity VIX for BTC/ETH (session 6, exp 76)
21. **Per-asset momentum context scaling on CTS**: momentum scaler creates TFL|CTS correlation overlap (session 6, exp 80)
22. **OI acceleration (second derivative) for TFL-3**: noisier than first derivative OI delta (session 6, exp 81)
23. **TFL OI-funding agreement scaling**: disagreement suppression costs more than agreement amplification (session 6, exp 84)
24. **target_scale reduction for vol compression**: strategy benefits from above-target vol, reducing scale loses CAGR disproportionately (session 6, exp 85)
25. **CTL gate relaxation without modulation protection**: CTL has no signal-agreement modulation, so false positives from relaxed gate are unprotected (session 6, exp 88)
26. **CTS weighted-avg blend replacing min-of-components**: min selects strongest short conviction, better for contrarian short book (session 6, exp 89)
27. **Macro scalers (copper/gold, credit, VRP, Amihud)**: ALL zero IC improvement when applied as multiplicative scalers on crypto signal books. 10 experiments across Wave 1 and session 7 — decisive negative. Causes: data warmup gaps (104-520wk), cadence mismatch (weekly macro vs daily crypto), conceptual overlap with existing signals (session 7)
28. **CTL signal-agreement modulation**: Sharpe -0.088 — contrarian books MUST oppose consensus. Modulation removes CTL's most valuable fires (buying into drawdowns). Incompatible with contrarian long books (session 7)
29. **TFS gate relaxation (4/4→3/4)**: TFS IC crashed 0.049→0.027, avg_corr +0.032. Gate is load-bearing at IC 0.049 — filters noise from moderate-IC signal. Gate relaxation requires high base IC (CTS 0.116 yes, TFS 0.049 no) (session 7)
30. **Directional CUSUM gating (CTL neg-only, CTS pos-only)**: Sharpe -0.088 — halves events per book and removes valid contexts. Both contrarian books need all significant events regardless of direction. Symmetric CUSUM is correctly designed (session 7)
31. **Alt-specific TSMOM weights (shorter for SOL/AVAX/LINK)**: TFL IC -0.0006 — 28d component is MORE predictive for alts (longer window filters noise from higher vol). Dobrynskaya reversal effect doesn't translate at weekly rebalance cadence (session 7)

## Open Questions
- ~~Can signal-agreement modulation be added for CTL?~~ **ANSWERED: No. Incompatible with contrarian function.**
- Does CTS gate relaxation to 1/4 (from 2/4) further improve? (Risky — may overfit)
- When L/S ratio data is backfilled to 2022, will CTL-4 replacement pass CPCV?
- Can TFL turnover be reduced via cost-aware sizing at the pipeline level?
- Is the vol over-utilization (130%) actually beneficial? (Exp 85 suggests yes)
- Would walk-forward OOS test confirm the session 5+6 improvements?
- Can adaptive CUSUM work with lower k (1.5-2.0)? k=2.5 was too restrictive.
- Would credit spread work with 10+ year OAS backfill (currently only 3 years)?

## Architecture Stability Finding (Session 7)
After 89 experiments across 7 sessions (0 parameters added), the signal architecture
has reached clear diminishing returns. Macro scalers, structural gate modifications,
and CUSUM gating changes all show zero or negative improvement. The architecture is
well-optimized for the available data. Further gains require:
1. Extended data backfill (credit spreads to 2012, AVAX funding to 2022)
2. Genuinely novel signal families not yet available in free data
3. Walk-forward OOS validation to confirm IS findings
4. Paper trading to validate execution realism

## Parameter Budget
- Current: 13/25 used, 12 free
- Zero parameters added across 7 sessions (89 experiments)
