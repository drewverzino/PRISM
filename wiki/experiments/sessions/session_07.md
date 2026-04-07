# Autoresearch Session 7
**Type:** experiments  **Updated:** 2026-04-07  
**Tags:** #session #autoresearch #session7

## Summary
8 experiments run, 0 kept, 8 discarded. - 8 experiments run, 0 kept, 2 data-blocked (A.3 adaptive CUSUM, A.2 FGI no-op), 8 discarded

## IC Metrics at Session End

| Book | IC |
|------|----|
| TFL  | 0.069803 |
| TFS  | 0.048590 |
| CTL  | 0.024928 |
| CTS  | 0.115994 |
| Composite | 0.039063 |

## Experiments

### Kept (0)

No experiments kept this session.

### Discarded (8)

| Description | Track | Rationale |
|-------------|-------|-----------|
| Alt TSMOM weight rebalance (0.30/0.35/0.35 for SOL/AVAX/LINK): TFL IC -0.0006, 28d component better for alts (longer = less noise) | A1 | Dobrynskaya reversal theory doesn't hold at this cadence |
| Copper/gold ratio as TFL scaler: zero effect (+0.000006 IC), 30% NaN from 104-wk warmup, 12-wk momentum too slow for weekly crypto | B3 | Wave 1 confirmed: macro signals don't improve crypto signal IC |
| Credit spread HY OAS as TFS scaler: zero effect, 520-wk percentile window requires 10yr data but DB only has 3yr (undercalibrated) | B2 | Data coverage issue — needs BAMLH0A0HYM2 backfill to 2012 |
| VRP (DVOL-RV) as CTL scaler: CTL IC -0.0001, negligible effect — CTL fires 8% of days and VRP only on BTC/ETH | B4 | Pattern #20 confirmed: VRP doesn't add value in any form |
| Amihud illiquidity as TFS scaler: TFS IC -0.00006, 21d rolling too slow for 3d IC horizon, 4/4 gate already selects conviction | D1 | Different timescale mismatch — Amihud monthly vs TFS 3d |
| CTL signal-agreement modulation (combiner): Sharpe 1.64->1.56, contrarian books MUST oppose consensus to function | C1 | Answers open question: modulation incompatible with contrarian books |
| TFS gate relaxation 4/4->3/4 full: TFS IC CRASHED 0.049->0.027, avg_corr +0.032 — gate is load-bearing at IC 0.049 | A4 | Gate relaxation requires high IC (CTS 0.116 yes, TFS 0.049 no) |
| Directional CUSUM gating (CTL neg-only, CTS pos-only): Sharpe 1.64->1.56, halves events per book and removes valid contexts | C2 | Symmetric CUSUM is correctly designed — both books need all events |

## Morning Report (excerpt)

```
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
  not a bug. Lower k values might work but were not explored thi
```

## Cross-references
- [[experiments/signals/tfl]]
- [[experiments/signals/tfs]]
- [[experiments/signals/ctl]]
- [[experiments/signals/cts]]
- [[performance/v4_current]]
## From: project_autoresearch_v2.md

Autoresearch v2 implemented on 2026-04-04. Key changes from v1:

- **Evaluation function:** `mean_ic - 0.5*avg_corr` at 7d → book-specific IC horizons ({tfl:7, tfs:3, ctl:7, cts:28}) with 0.3 penalty, plus portfolio_score = (sharpe×sortino×calmar)^(1/3) × cpcv_pct
- **Research loop:** 3-phase (Orient → Research → Consolidate) replacing tight keep/discard loop
- **15 tracks** (was 6): Signal (1,2,8,11,12), Data (3), Portfolio (4,5,6,9,10), Methods (7,13,14,15)
- **Tiered permissions:** A (autonomous), B (Tier 3 gate), C (Tier 3 + written rationale for template weights)
- **Diagnostic toolkit:** `diagnose.py` with 7 analyses (vol utilization, drawdown attribution, regime P&L, signal contribution, IC horizons, dead weight, correlation)
- **Cross-session continuity:** `understanding.md` living document
- **Veto gates:** PBO < 0.30, no single book IC < 0, avg_corr < 0.20, vol in [0.08, 0.22], MaxDD > -40%

**Why:** Drew felt autoresearch had plateaued after 50 experiments across 4 sessions. All signal tracks exhausted. Key bottleneck was narrow search space + wrong eval function + greedy single-step search.

**Session 5 validation:** The v2 framework's diagnostic-first approach correctly identified CTS's negative marginal Sharpe as the primary weakness, which led directly to the signal-agreement modulation breakthrough (Track 14, Tier B). This was a portfolio-level innovation that the v1 system (signal-level only) would never have discovered.

**How to apply:** When running autoresearch sessions, the agent follows `autoresearch/program.md` v2 instructions. diagnose.py runs first (Phase 0), builds agenda, then research cycles target specific diagnosed weaknesses.

**Session 7 finding (2026-04-06):** Architecture reached diminishing returns. 8 experiments, 0 kept. Macro scalers (copper/gold, credit, VRP, Amihud) all zero IC effect. CTL modulation hurts (contrarian books must oppose consensus). TFS gate relaxation crashes IC (load-bearing at IC 0.049). Total: 89 experiments across 7 sessions, 0 parameters added. Next steps: walk-forward OOS, paper trading, data backfill for blocked tracks.

## From: project_deep_research_remediation.md

## Session Results (2026-04-06)

Deep research report generated 28 recommendations across 8 sections. 6 priorities
selected and tested. All evaluated on the 321-week extended period (2019-11 to 2026-04)
with v2_adaptive_ic config. 13 commits delivered (infrastructure + cost fix).

### Signal Changes Tested (ALL REJECTED on 321-week extended period)

| # | Change | TFL IC | Sharpe (321wk) | PBO | Verdict |
|---|--------|--------|----------------|-----|---------|
| 1 | Adaptive horizon blend (autocorr-weighted 7/14/28d) | -0.001 | N/A | 0.375* | REJECTED |
| 2 | Idiosyncratic TSMOM (BTC-beta strip, 60d rolling) | **-0.012** | -0.008 | — | REJECTED (IC drop) |
| 3 | Volume-weighted TSMOM (V/avgV weighted rets) | +0.011 | **-0.072** | 0.125 | REJECTED (degrades on extended) |
| 4 | OI crowding scaler on TFS (z-scored OI growth) | 0 | +0.002 | — | NEUTRAL (zero effect) |

*P1 was evaluated on 208wk before the start-date fix; 321wk evaluation was not re-run
after PBO baseline was confirmed stable at 0.125 on the extended period.

### Key Empirical Findings

1. **Crypto alt momentum IS BTC beta.** Stripping BTC common factor from alt returns via
   60d rolling beta REMOVES the strongest momentum signal. Alt TSMOM IC dropped -0.012.
   This is the OPPOSITE of equity idiosyncratic momentum (Blitz et al. 2011) because
   crypto alts trend BECAUSE BTC trends — the common factor IS the signal.

2. **Volume-weighted TSMOM is period-dependent.** Improved on 208 weeks (post-2022, +0.011
   TFL IC, +0.012 Sharpe) but degraded on 321 weeks (-0.072 Sharpe, -3.9pp MaxDD). During
   2019-2021 bull run, volume spikes amplify already-strong momentum, then amplify losses
   when momentum breaks in 2022. The amplification is asymmetric across market regimes.

3. **TFS 4/4 multi-confirm gate absorbs OI information.** Adding an OI crowding scaler
   produced zero measurable effect because the gate already ensures high-conviction entries
   where OI expansion is implicitly confirmed by the 4 core signals agreeing.

4. **Architecture is definitively at diminishing returns.** After 7 autoresearch sessions
   (89 experiments), Wave 1 macro integration (10 experiments), universe expansion (6 configs),
   deep research remediation (4 signal changes), v4 signal decay session (5 additional
   changes) = 114+ experiments total, zero signal modifications have improved the strategy
   without degrading PBO or Sharpe on the extended period. The adaptive IC gating
   framework is the correct and sufficient response to TFL decay.

### v4 Session Additional Experiments (2026-04-07, ALL REVERTED)

| # | Change | CPCV Impact | Verdict |
|---|--------|-------------|---------|
| 5 | IC refit 21d→63d (all books) | -0.359 | Crypto IC too volatile for 63d refit |
| 6 | Signal-level vol-managed TSMOM | (part of #5) | Dampens trending signals |
| 7 | CTREND-lite replacing XSMOM | -0.214 | IC gating already zeros XSMOM; volume XS is noise at K=5 |
| 8 | BTC-beta stripping (idiosyncratic TSMOM) | -0.015 | BTC momentum IS TFL alpha |
| 9 | Portfolio-level TFL vol mgmt (B&SC) | -0.032 | Carver normalization already handles |

Key finding: the correct response to signal decay is NOT better signals — it's exposure
management. The Choppy scalar reduction (0.80→0.60) was the most effective change because
it reduces bet size during the regime where signal quality is lowest.

### Infrastructure Delivered (13 commits)

1. **Benchmark validation suite** — `src/validation/benchmarks.py` (8 commits)
   - 103 active portfolio management metrics (27 standalone x 3 strategies + 11 active x 2 benchmarks)
   - `validate benchmark` CLI subcommand
   - `validate full` includes benchmark as diagnostic step
   - Tier 3 evaluator emits benchmark summary in output block
   - 19 unit tests in `tests/test_benchmarks.py`

2. **Adaptive rebalance threshold** — `src/cli.py` + `autoresearch/evaluate_portfolio.py` (1 commit)
   - Skip rebalance when max |weight delta| < 2% across all assets
   - CLAUDE.md spec compliance fix (specified but never implemented)
   - Sharpe +0.006 from pure cost savings, no signal change
   - Applied to both CLI and Tier 3 pipeline runners

3. **CLI start date fix** — `src/cli.py` (1 commit)
   - Changed default from 2022-01-01 to 2019-11-01 (extended period)
   - Resolves PBO instability on 208-week period (0.375 → 0.125 on 321 weeks)

### PBO Period Sensitivity (resolved)

The PBO "baseline drift" from 0.250 to 0.375 was caused by the CLI default start date
of 2022-01-01, which gave only 208 weekly observations. On the correct 321-week extended
period, PBO is stable at 0.125 as documented. With only 15 CPCV paths and 8 CSCV
sub-matrices, PBO requires >250 weekly observations for stable estimates.

**Why:** Always run validation on the extended period (start=2019-11-01). The 208-week
period produces noisy PBO. This is now the CLI default.

## From: project_v4_session.md

## Two-part session (2026-04-07)

### Part 1: Exposure scalar + regime + initial decay fixes

**4 changes KEPT:**
1. Choppy exposure scalar 0.80→0.60 (Kelly criterion, CPCV +0.013)
2. HMM transition probability early warning (operationally neutral, +1 param)
3. BOCPD supplementary alarm (operationally neutral, +1 param)
4. Adaptive TSMOM horizon blend (autocorr-weighted priors, CPCV +0.014)

**2 changes REVERTED:**
- IC refit 21d→63d: CPCV 1.405→1.046. Crypto IC changes too fast; 21d refit
  with 63d estimation window is already correct.
- Signal-level vol-managed TSMOM: dampens signals in trending regimes. B&SC
  should apply at PORTFOLIO RETURN level, not signal level.

Cumulative: CPCV 1.405→1.425, PBO 0.125, IS Sharpe 1.330→1.143, 15/25 params.

### Part 2: Direct signal decay fixes

**ALL 3 REVERTED:**

| Fix | Expected | Actual | Root cause of failure |
|-----|----------|--------|----------------------|
| CTREND-lite for TFL-2 | +0.10-0.15 SR | CPCV -0.214 | IC gating already zeros XSMOM; replacement introduced noise |
| BTC-beta stripping | +0.10-0.18 SR | CPCV -0.015 | BTC-correlated momentum IS the TFL alpha source |
| Portfolio vol mgmt (B&SC) | +0.05-0.10 SR | CPCV -0.032 | Carver normalization already equalizes; double-dampening |

### Definitive signal decay conclusion

After 114+ experiments (7 autoresearch sessions + Wave 1 + universe expansion + deep
research + this session), zero signal-level modifications have improved PRISM since
session 7. The adaptive IC gating framework (Levels 1+3+5) is the correct and
sufficient response to TFL TSMOM decay (-0.012 IC/yr).

The decay slope (-0.354 SR/yr) is a structural market property:
- Crypto momentum premium compressed post-2022 as institutional capital entered
- Q3/4 2023-2024 period concentration inflates the early Sharpe
- The IC gating adapts by zeroing bad horizons/components — no further signal work helps

**The correct response to signal decay is NOT better signals — it's exposure management.**
The Choppy scalar reduction (0.80→0.60) was the single most effective change because it
reduces bet size during the regime that dominates (76% Choppy) when signal quality is lower.
