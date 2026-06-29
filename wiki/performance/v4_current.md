# PRISM v4 — Current Config
**Type:** performance  **Updated:** 2026-04-11  
**Tags:** #v4 #config #backtest #cpcv #pbo

> ## ⚠️ SUPERSEDED — every number on this page is pre-remediation (2026-06-28)
> All metrics below (Sharpe 0.45 / 0.998 / 1.24 / 1.42, CPCV/PBO/DSR figures, the S22–S24 tables)
> **pre-date the 2026-06-24 audit remediation and the 2026-06-26 data rebuild.** They are no longer
> valid for current state. The honest current headline on rebuilt data at realistic $10MM costs is a
> **disciplined near-null: IS Sharpe ≈ 0.38–0.50, CAGR ~6–9%, MaxDD ~−30%, below BTC B&H (0.77)**;
> the entire ML/vol-regime/sizing research program is net-of-cost NULL; the one deployable gain
> (idle-cash yield) is an accounting overlay, not alpha. **DSR and PBO are retired** (see
> `architecture/validation_framework`). Canonical current state: **`docs/STRATEGY_STATE.md`** and
> **`docs/research/2026-06-28-research-consolidation.md`**. Retain this page only as a historical record.

---

## ★ CURRENT VALIDATED STATE (2026-04-11, S23 baseline restored) — HISTORICAL, see banner

**Active config:** S23 baseline — universe curation + LW correlation + vol target calibration.
GARCH (S24-1) and MSM (S24-2) **reverted** after confirming IS overfit pattern.
All weights: `garch_std_residual=0.0` in tf.py, `msm_carry_regime=0.0` in fc.py.

### Validation gates

| Gate | Result | Threshold |
|------|--------|-----------|
| CPCV (15 paths) | **15/15 PASS**, mean OOS Sharpe 0.998 ± 0.552 | ≥ 60% positive |
| Regime stability | 4/4 cells positive | ≥ 3/4 |
| DSR trial count | 26 (sessions 1-25) | documented |

### IS backtest (2022-04-11 → 2025-12-22, 194 weeks, costs included)

| Metric | Value |
|--------|-------|
| CAGR | **+6.5%** |
| Sharpe (ann.) | **0.45** |
| Max drawdown | −20.8% |
| Calmar | 0.31 |
| Total return | +26.6% |

### CAGR context and expectations

The IS CAGR of 6.5% at 15% vol target corresponds to an IS Sharpe of ~0.45.
The CPCV mean Sharpe (0.998) represents OOS sub-period performance and is the more
defensible forward estimate. With a 30–40% OOS haircut applied to the CPCV Sharpe:

- Conservative OOS Sharpe estimate: 0.60–0.70
- At 15% vol target: expected OOS CAGR ≈ **9–10.5%**
- At 20% vol target: expected OOS CAGR ≈ **12–14%**

The low IS CAGR (6.5%) vs CPCV Sharpe (0.998) is explained by high path-to-path
variance across CPCV sub-periods (±0.552). Some sub-periods are strong (>1.5 Sharpe),
some are weak (<0.2), and the full-period IS path happens to be toward the lower end.
The CPCV mean is the correct estimator of expected forward performance.

**Levers to increase CAGR:**
1. Raise vol target from 15% → 20% (no signal change required, same Sharpe)
2. Further autoresearch on v4 signal quality (increases Sharpe floor)

### S24 revert rationale (IS overfit confirmation)

| State | CPCV Sharpe | IS Sharpe | IS CAGR |
|-------|-------------|-----------|---------|
| S23 baseline (clean) | **0.998** | 0.45 | +6.5% |
| S24-1 (+ GARCH) | 0.957 | — | — |
| S24-2 (+ MSM) | 0.800 | 0.68 | +11.1% |

GARCH and MSM improved IS CAGR (+11.1%) while degrading OOS CPCV (0.998→0.800).
This is the canonical overfit signature. S23 state has lower IS appearance but
higher OOS robustness — the correct choice before live deployment.

### S23 architecture config

- **Books:** TF (14d), CT (21d), FC (7d)
- **Universe:** 7/10 assets (LINK, DOT, ADA excluded — sum IC < 0.08)
- **Correlation estimator:** 63d Ledoit-Wolf avg pairwise, 7d refit
- **Vol target:** 0.30 × (N_full/N_trade) = 0.30 × (10/7) ≈ 0.4286
  (calibrated to deliver 15% realized vol in long-short structure)
- **IC weighting:** James-Stein shrinkage λ=0.30, floor δ=0.05, per-book
- **Regime:** 5-feature cross-sectional HMM (S22) + rule-based blender
- **CUSUM:** symmetric threshold=0.05
- **Costs:** tiered (BTC/ETH 10bps, SOL 25bps, others 30bps round-trip)

---

## Summary
*(Populated from memory migration)*

## Findings

## Cross-references

## From: project_build_state.md

As of 2026-04-07 (after v4 exposure scalar + regime + decay sessions).
Parameter count: 15/25 (+2 from v3: transition prob + BOCPD).

## Current validated state (321-week extended period, 2019-11 to 2026-04)

| Gate | Result |
|------|--------|
| CPCV | 15/15 (100%), mean 1.425 +/- 0.590 |
| PBO | 0.125 |
| DSR | p ~ 0.000 |
| Regime | 4/4 positive |
| Sharpe | 1.143 |
| CAGR | +24.5% |
| MaxDD | ~-16% |
| Decay slope | -0.354 SR/yr (p=0.000, structural FAIL) |

## Changes in v4 session (2026-04-07)

### KEPT: Choppy exposure scalar 0.80 → 0.60
- Kelly criterion: SR_choppy/SR_trending ≈ 0.45; conservative step to 0.60
- Result: CPCV +0.013 (1.405→1.418), PBO 0.125, IS Sharpe -0.175 (expected)
- Key: IS Sharpe DOWN + CPCV UP = better generalization, less period-dependent
- File: `src/regime/templates.py`

### KEPT: HMM transition probability early warning (+1 param)
- Extracts P(Trending→Choppy) from HMM transmat_ at each refit
- When elevated vs trailing 75th percentile AND regime=Trending → 0.85× exposure
- Result: operationally neutral (-0.007 CPCV), but valuable for paper trading
- Files: `src/regime/hmm.py`, `src/regime/blender.py`, `src/cli.py`

### KEPT: BOCPD supplementary alarm (+1 param)
- Adams & MacKay (2007), new file `src/regime/bocpd.py`
- When P(changepoint) > 0.8, forces Stress state for 5 days
- Result: zero backtest effect (threshold too conservative for historical data)
- Value: early warning for FUTURE structural breaks (exchange collapses, etc.)

### KEPT: Adaptive TSMOM horizon blend (0 params)
- Per-asset autocorrelation at lag-1/2/4 → dynamic prior weights for 7d/14d/28d
- Replaces fixed 0.25/0.35/0.40 priors; IC gating operates on top
- Result: CPCV +0.014 (1.411→1.425), std -0.047 (tighter distribution)
- File: `src/signals/books/tfl.py` in TFLBook.compute()

### REVERTED: IC refit 21d→63d (CPCV 1.405→1.046)
- Crypto IC changes too fast for 63d refit; 21d refit + 63d estimation window is correct

### REVERTED: Signal-level vol-managed TSMOM
- Dampens trending signals (high signal = high signal vol = reduces when should fire)
- B&SC (2015) should apply at PORTFOLIO RETURN level, not signal level

## Signal decay remediation session (same day)

### ALL 3 DIRECT SIGNAL FIXES REVERTED

| Fix | Mechanism | CPCV Change | Verdict |
|-----|-----------|-------------|---------|
| CTREND-lite for TFL-2 | Volume-augmented XS ranking | -0.214 | IC gating already handles XSMOM |
| BTC-beta stripping | Idiosyncratic TSMOM | -0.015 | BTC momentum IS the TFL signal |
| Portfolio vol mgmt | B&SC at book level | -0.032 | Carver normalization already handles |

### Definitive finding: architecture handles decay optimally
The adaptive IC gating (Levels 1+3+5) already manages signal decay as well as
the signal layer CAN handle it. Every signal-level modification interfered with
what the gating was already doing. The decay slope is a market property, not a
model defect. Zero signal modifications have improved PRISM since session 7 (89
experiments) + Wave 1 (10 exp) + universe expansion (6 configs) + deep research
(4 changes) + this session (5 changes) = 114 experiments with zero kept.

## From: project_phase1_honest_numbers.md

Phase 1 "Make the Numbers Honest" from two deep research reports implemented 2026-04-05.

**Changes:**
- Tiered per-asset costs: BTC/ETH 10bps, SOL 25bps, LINK 40bps (was flat 12bps)
- Funding rate carry on short perp leg modeled as P&L (was ignored). Positive funding = income for shorts (~90% of time).
- Convex drawdown scaling: `1 - (DD/DDmax)^1.5`, DDmax=-35%, floor=10% (was linear, DDmax=-30%, no floor)
- CPCV embargo: 2 weeks (was 1 week), per Lopez de Prado heuristic h ≈ 0.01T
- Stationary bootstrap CI: new `validate bootstrap-ci` command, 10K reps, 6-week blocks

**Why:** Cost + funding carry fix is honest accounting. Convex DD preserves more exposure in routine crypto corrections (72% at -15% DD vs 50% old linear). All values from literature — zero optimized parameters.

**How to apply:** The CPCV mean Sharpe dropped from 1.712 to 1.365 with the wider embargo — this is the validation being more conservative, which is the point. Funding carry boosted pipeline performance (shorts earn positive funding). Bootstrap CI [0.390, 2.187] excludes zero. All 4 gates still pass.

**Key formula fix:** Initial implementation of convex DD used `(1-r)^1.5` which deleverages FASTER than linear. Correct formula is `1 - r^1.5` which preserves more exposure at moderate DDs. The exponent goes on the delevering amount, not the exposure.

## From: project_validation_results.md

## Statistical rigor - adversarial multiple-testing analysis (2026-04-06)

N=90 trials (1 baseline + 89 autoresearch), n=152 weekly IS obs (2022-01-01 to 2025-03-14).
Script: analysis/statistical_rigor/validate_statistical_rigor.py
Summary: analysis/statistical_rigor/summary.txt + 7 PNG charts.

8/13 tests pass.

| Test | Key Stat | Verdict |
|------|----------|---------|
| DSR sigma_SR=0.30 (optimistic) | E[max SR]=0.90, p=0.0009 | PASS |
| DSR sigma_SR=0.50 (moderate) | E[max SR]=1.50, p=0.279 | FAIL |
| DSR empirical sigma_SR=0.751 (CPCV path std) | E[max SR]=2.25 | FAIL |
| SPA vs zero return | p=0.0007 | PASS |
| SPA vs BTC buy-and-hold | p=0.411 | FAIL |
| SPA multi-model (15 CPCV paths) | p=0.148 | FAIL |
| Harvey-Liu Bonferroni (a/90) | SR_min=0.81, SR excess=+0.83 | PASS |
| Harvey-Liu BH-conservative | SR_min=0.61, SR excess=+1.03 | PASS |
| Variance ratio (q=2,4,8,13,26) | All p>0.20, no RW rejection | PASS |
| Ljung-Box ACF (lags 1-12) | All p>0.25, no autocorrelation | PASS |
| IR vs BTC (t-test) | IR=0.133, p=0.41 | FAIL |
| CPCV 100% paths positive | 15/15 | PASS |

Return distribution:
- Skewness = +0.004 (symmetric, not short-vol shape)
- Kurtosis excess = 9.01 (severely leptokurtic; normal=0)
- Student-t MLE: nu = 1.52 (near-Cauchy; variance undefined for nu<=2)
- ΔAIC Student-t vs Normal = +103.8 in favour of t
- All normality tests reject at p<0.0001

Information ratio vs BTC:
- Beta = 0.004 (near-zero, market-neutral, not levered BTC beta)
- Jensen alpha = +31.3%/yr
- IR p-value = 0.41 (not significant - power problem from heavy BTC tails, not evidence against alpha)

Honest interpretation:
- Edge vs zero is real and unambiguous (SPA p=0.0007).
- Cannot statistically distinguish from BTC hold in IS window (includes 2023-2024 bull run).
- DSR fails at empirical spread (CPCV path std=0.751 is the honest anchor).
- Harvey-Liu formal corrections pass because t-stat=6.95 is large.
- Near-Cauchy distribution makes Sharpe-based inference technically invalid. Non-parametric SPA is trustworthy.
- PBO=0.250 remains primary overfitting diagnostic (trial-count-independent).
- Paper trading >=4 weeks is the mandatory next gate.

Why: Adversarial test needed after 90 experimental configs. DSR and SPA are the right tools.
How to apply: When citing IS performance, always note (1) SPA vs zero passes but vs BTC fails; (2) DSR fails at empirical sigma_SR; (3) formal haircut corrections pass. Do not quote only passing tests.

---

## Permutation test (2026-04-06)

Script: scripts/permutation_test.py. 5,000 shuffles, seed=42, n=152 weekly returns.

Results:
- t-test (mean > 0): t=2.800, p=0.0029 - SIGNIFICANT
- Bootstrap CI: Sharpe 1.643, 95% CI [0.468, 2.909]
- Permutation Calmar: observed=2.510, permuted median=2.546, p=0.531 - NOT significant
- Permutation MaxDD: observed=-14.7%, permuted median=-14.5%, p=0.469 - NOT significant

Interpretation: Mean return is significant; drawdown timing is not distinguishable from
random ordering. Expected for weekly-rebalance trend-following at n=152.

Outputs: results/permutation_test/ (4 files + summary)

---

## Current formal gates (2026-04-05, post-Phase-1 honest-numbers)

Pipeline: All session-6 improvements + Phase 1 recalibrations (tiered costs,
funding carry, convex DD scaling, embargo=2, bootstrap CI).

| Gate | Result | Threshold |
|------|--------|-----------|
| CPCV | 15/15 positive (100%), mean Sharpe 1.365 +/- 0.625 | >=60% |
| PBO | 0.250 | < 0.30 |
| DSR | p ~ 0.000 (1 trial) | p < 0.05 |
| Regime stability | 4/4 cells positive (1.23 to 2.87) | >=3/4 |
| Bootstrap CI | Point 1.294, 95% CI [0.390, 2.187] | supplementary |

Phase 1 impact:
- CPCV mean Sharpe: 1.712 -> 1.365 (embargo 1->2 weeks)
- PBO: 0.250 -> 0.250 (stable)
- IS Sharpe: 1.33 -> 1.25 (tiered costs + funding + convex DD)
- IS MaxDD: -13.9% -> -15.6% (convex DD lets corrections breathe)

Full pipeline IS backtest: Sharpe 1.25, CAGR 23.3%, MaxDD -15.6%, 194 weeks, 0K->3.5K.
Tier 3 -> pipeline pass-through: ~76% (Tier 3 1.643 -> pipeline 1.25).

Frozen config: docs/FROZEN_CONFIG_v3.md (post-Phase-1); docs/FROZEN_CONFIG.md (v2 pre-Phase-1).

---

## Temporal stability (2026-04-06) — all 7 adversarial tests PASS

Script: analysis/temporal_stability/run_temporal_stability.py
152 weekly IS obs. Full details: project_temporal_stability.md

Summary:
- Rolling Sharpe: 100% of 52-week windows SR>0. No persistent negative periods.
- Subsample: All 9 sub-periods (halves/thirds/quarters) positive. H2(+2.02)>H1(+1.21).
- Walk-forward: 6/7 folds positive. Cumulative OOS SR=1.359 (IS-to-OOS: ~83% pass-through).
- Structural breaks: CUSUM max=0.468 (crit 1.36). Chow SupF=0.876 (Andrews crit 8.68). CLEAN.
- Decay: slope=-0.080 SR/yr, p=0.568. Not significant. Half-life 22.4 years.
- Drawdowns: 13 events (>0.5%), all recovered. Max recovery=28wk.
- Seasonality: KW monthly p=0.480, quarterly p=0.928. No calendar concentration.

Two flags:
1. Q3/4 concentration: mid-2023→mid-2024 sub-period SR=2.97, CAGR=82.6% dominates IS headline.
2. Fold-7 deceleration: Q4 2024 OOS SR dropped to +0.16. Most predictive of near-term live performance.

---

## Parameter sensitivity (2026-04-06) — all 6 dimensions ROBUST

Script: analysis/parameter_sensitivity/run_sensitivity.py. Full details: project_sensitivity_analysis.md

Key findings:
- Regime weight perturbation: 0% negative Sharpe at ±30% noise (200 draws). p10=0.933. STRONGEST finding.
- CUSUM threshold: 0/13 adaptive configs negative. Production symmetric-0.05 conservative but safe.
- Vol target: Sharpe flat 1.05-1.29 across 5%-30%. Signal quality dominates, not sizing.
- TFS gate: Load-bearing. Strict(1.27) > Production(1.25) > Relaxed(1.04). Do NOT relax TFS gate.
- CTS gate: Session-6 relaxation validated. Strict(0.97) < Production(1.23) < Relaxed(1.28).
- Drawdown scaler: Production convex correct. No scaling MaxDD -20.2% exceeds target.
- Cost breakeven: ~138 bps = 6.3x production avg (~22 bps). Sharpe -0.051 per 10 bps.

Overall: No single parameter drives performance. Architecture robustness is structural.

---

## Universe robustness & adversarial validation suite (2026-04-06)

Scripts: analysis/universe_robustness/01-06_*.py + pipeline.py (23 files total, 13 outputs).
Baseline: pipeline IS Sharpe 1.242, CAGR 23.3%, MaxDD -15.8%, 194 weekly periods.

### Leave-One-Asset-Out (LOAO)
| Universe | Sharpe | Delta | Key finding |
|----------|--------|-------|-------------|
| no AVAX | 1.463 | +0.221 | AVAX is drag — 90d funding data only. EXCLUDE until backfill. |
| no LINK | 1.292 | +0.050 | Marginal drag — investigate signal quality |
| no SOL | 1.064 | -0.178 | Graceful degradation |
| no BTC | 1.069 | -0.173 | Graceful degradation |
| no ETH | 1.036 | -0.206 | ETH most critical single asset |

No single point of failure. ETH is the most load-bearing asset (-0.206 Sharpe when removed).
ACTION: Exclude AVAX from TFS/CTS books until 2022+ funding data available.

### Leave-One-Book-Out (LOBO)
| Config | Sharpe | Delta | MaxDD% |
|--------|--------|-------|--------|
| no TFL | 0.765 | -0.477 | -18.5 |
| no CTS | 0.815 | -0.427 | -16.1 |
| no CTL | 1.022 | -0.220 | -15.6 |
| no TFS | 1.222 | -0.020 | -19.4 |

All 4 books load-bearing. TFL most critical (directional backbone). CTS more critical than CTL
despite lower template weight — confirms its role as PBO anchor (removal raises PBO 0.250->0.375).
TFS: marginal Sharpe contribution (-0.020) but MaxDD worsens -3.6pp — TFS is a risk reducer.

### Signal IC Decay (mean Spearman IC, in-sample 80%)
| Book | 3d | 7d | 14d | 28d | Natural horizon |
|------|----|----|-----|-----|-----------------|
| TFL | 0.037 | 0.070 | 0.068 | 0.071 | 7-28d flat (durable) |
| TFS | 0.049 | 0.025 | 0.025 | -0.048 | Peaks 3d, INVERTS at 14d+ |
| CTL | 0.025 | 0.025 | 0.013 | 0.015 | Flat 3-28d (event-driven) |
| CTS | 0.037 | 0.070 | 0.065 | 0.116 | Monotone to 28d (long horizon) |

TFS inversion at 14d: not a bug. Multi-confirm gate prevents holding into mean-reversion window.
CTS 28d peak: consistent with biweekly cadence investigation.

### Rebalance Frequency Sensitivity
| Cadence | Sharpe | MaxDD% | n_periods | Note |
|---------|--------|--------|-----------|------|
| Daily | 0.564 | -24.3 | 1360 | Cost drag destroys returns |
| Weekly (production) | 1.242 | -15.8 | 194 | Current baseline |
| Biweekly | 1.340 | -12.6 | 97 | Best IS but n=97 only |
| Monthly | 0.930 | -16.1 | 45 | Too few periods |

Biweekly IS-best (Sharpe +0.098, MaxDD -3.2pp vs weekly). Only 97 periods — INSUFFICIENT
statistical power to recommend switch. Requires CPCV-level OOS test first. Keep weekly.

### Lookback Audit: CLEAN (0 critical, 0 warnings)
4 NEEDS_REVIEW items all confirmed benign: rolling(20).apply(autocorr) uses same-bar close
but is a secondary scaler, not primary signal, at weekly rebalance cadence. HMM confirmed
lookahead-free. FeatureStore uses rolling z-score, not global scaler.

### Data Quality: 0 CRITICAL, 1 WARN, 37 OK, 14 NO_DATA
WARN: SOL funding_rate 7 days |annualized| > 200% — handled by tanh normalization.
NO_DATA: leverage_ratio all 5 assets — not used in any active signal.
NO_DATA: MVRV/NUPL/DVOL for SOL/AVAX/LINK — correct (CTL uses BTC/ETH only).
NOTE: AVAX funding only 90 rows (Oct 2025 - Jan 2026) — confirms exclusion decision.
NOTE: OI/liq/L-S data starts Oct 2023 (only ~115 weeks effective history for OI signals).

Why: Adversarial robustness tests run after all validation gates passed to stress-test
structural assumptions before paper trading continues.
How to apply: When a result degrades gracefully across LOAO/LOBO, it's architecturally sound.
When one removal causes a large delta (AVAX +0.22, TFL -0.48), investigate before acting.

## From: project_pbo_baseline_drift.md

## Issue (discovered and resolved 2026-04-06)

Running `validate pbo` with CLI default start=2022-01-01 (208 weeks) produced PBO 0.375,
not the 0.250 documented in CLAUDE.md. This caused false rejection of signal changes that
were compared against the wrong baseline.

## Root Cause

The CLI `_open_store_and_fs()` defaulted to `start="2022-01-01"` (208 weekly observations).
PBO is computed from 15 CPCV paths via CSCV with S=8 sub-matrices. At 208 observations,
each CPCV fold has ~35 weekly returns — insufficient for stable CSCV ranking. A shift of
2 sub-matrices (out of 16) moves PBO from 0.250 to 0.375.

On the correct 321-week extended period (start=2019-11-01), PBO is 0.125 — matching CLAUDE.md
and stable across re-runs.

## Fix

Changed `_open_store_and_fs` default start from `"2022-01-01"` to `"2019-11-01"`.
Committed as `8ffd245`.

**How to apply:**
- Always run validation on the extended period (321 weeks)
- PBO requires >250 weekly observations for stable estimates
- If PBO appears to drift, first check the data period before investigating signal changes
- The 208-week result (0.375) is noise, not a signal of degradation

## Autoresearch v4 Migration (Session 14, 2026-04-07)

All autoresearch evaluation harnesses migrated from v3 4-book (TFL/TFS/CTL/CTS)
to v4 3-book (TF/CT/FC) architecture. **Branch:** `feat/v4-architecture`.

**Day-0 baseline (no autoresearch on v4 yet):**

| Metric | v3 last validated | v4 day-0 |
|--------|-------------------|----------|
| IS Sharpe | 1.421 | 0.329 |
| Books | TFL/TFS/CTL/CTS | TF/CT/FC |
| IC weights | Fixed regime templates | Uniform 1/3 each |
| Param count | 15/25 | 25/25 (budget saturated) |

The Sharpe drop from 1.421 → 0.329 is NOT architectural regression. Sources:
1. Uniform IC weights (1/3 each) instead of learned per-book IC
2. Full-period IC computation (not monthly refit) in harness
3. New books with untuned signal components  
4. No autoresearch experiments yet run on v4

**Session 15 begins the v4 research cycle.** v4 PARAM_BUDGET is fully saturated
at 25/25 — agent may not add parameters without human approval. All 25 parameters
are fixed from literature/spec (see session_14 wiki page for full registry).

---

## From: project_future_enhancements.md

## Current state (2026-04-07, post-v4 sessions)

Config v4 active (Choppy 0.60, transition probs, BOCPD, adaptive horizon).
CPCV mean 1.425, PBO 0.125. 15/25 params.
Signal layer definitively at architectural limit (114+ experiments, 0 kept since session 7).
Decay slope -0.354 SR/yr — structural market property.

## Prioritized next steps

1. **Wire vol_scalar into construct + paper trading paths** — Level 5 is only in
   `_run_pipeline()` and `_handle_portfolio_backtest()`. The `_handle_portfolio_construct`
   and `paper_trading/runner.py` still use fixed vol_target=0.15.

2. **Paper trading evaluation at 26-week mark** — Minimum evaluation period.
   Currently 13 weeks in (-5.24%, regime-hostile). Kill thresholds: MaxDD -25% or
   13 consecutive negative weeks. Neither breached.

3. **Freeze config v4** — Save current state to `configs/v4_decay_remediation/`.
   Document: Choppy scalar, transition probs, BOCPD, adaptive horizon blend.

4. **AVAX funding rate backfill** — LOAO confirmed AVAX is a drag. Once 2022+ data
   available via Gate.io, re-run LOAO to decide inclusion.

5. **XRP CPCV validation** — Only viable universe expansion candidate. CTS IC +0.144.
   Per-book gating (TFS exclusion) in worktree `claude/happy-heyrovsky`.

## Remaining viable enhancements

6. **Level 2: Asset-level IC weights** — Deferred (K=5 too small). Viable at K>=10.

7. **Level 4: Cross-book IC regime scalars** — Requires Rule 6 amendment.

8. **BOCPD threshold tuning** — Current 0.8 never fires in backtest. Could test 0.6
   via autoresearch, but only worth it if paper trading shows missed structural breaks.

9. **Biweekly cadence CPCV test** — IS showed +0.098 Sharpe. n=97 insufficient for CPCV.

## Explicitly ruled out (confirmed across 114+ experiments + 2 sessions)

**Signal-level modifications — ALL exhausted:**
- All macro scalers (10 exp, all zero IC)
- CTL signal-agreement modulation (incompatible with contrarian function)
- TFS gate relaxation (load-bearing at IC 0.049)
- Directional CUSUM (symmetric is correct for both contrarian books)
- Template weight changes based on IS results (Rule 6)
- CTS removal (PBO jumps 0.250→0.375)
- IC gating as decay slope fix (3 levels implemented, structural)
- Idiosyncratic TSMOM / BTC-beta stripping (BTC momentum IS the TFL alpha)
- Volume-weighted TSMOM (period-dependent, degrades on 321wk)
- CTREND-lite for XSMOM (IC gating already zeros out XSMOM)
- Portfolio-level vol management for TFL (Carver normalization already handles)
- Signal-level vol management for TSMOM (dampens trending signals)
- OI crowding scaler on TFS (zero effect, 4/4 gate absorbs info)
- IC refit interval 21→63d (crypto IC changes too fast, CPCV -0.36)

**Key insight: PRISM's adaptive IC gating handles signal decay as well as the
signal layer CAN handle it. Every signal-level modification tested since session 7
has degraded performance because it interferes with what the gating already optimizes.**

## Infrastructure available but dormant

- fredapi installed (FRED macro data)
- Absorption ratio module (`src/portfolio/absorption.py`) — optional in constructor
- Benchmark validation suite — `validate benchmark` CLI
- Adaptive CUSUM (k=2.5, in cusum.py) — too restrictive, needs lower k
- BOCPD module (`src/regime/bocpd.py`) — fires at threshold 0.8 but no historical events exceed it
- Transition probability extraction in HMM — wired and active but effect is negligible in backtest

---

## S22 — HMM Redesign IS Baseline (2026-04-10) — LOCKED for S23+

**Branch:** `feat/v4-architecture`  
**Period:** 2020-01-01 to 2025-01-04 (247 weeks, 10-asset universe)  
**Gate count:** N=90 + S15–S22 autoresearch (trial budget tracked by DSR)

### Full IS Backtest

| Metric | S21 baseline | S22 (5-feature XS HMM) | Delta |
|--------|-------------|------------------------|-------|
| Sharpe (ann) | +0.9531 | **+0.9953** | +0.042 |
| CAGR | 20.6% | 21.0% | +0.4% |
| Max Drawdown | −21.2% | −21.7% | −0.5% |
| Calmar | 0.9684 | 0.9720 | +0.004 |

### Validation Gates

| Gate | Result | Threshold |
|------|--------|-----------|
| CPCV (15 paths) | **15/15 PASS**, mean OOS Sharpe +1.022 ± 0.37 | ≥ 60% positive |
| **PBO** | **0.125** (halved from 0.250) | < 0.30 |
| DSR | PASS | p < 0.05 |
| Regime stability | 4/4 cells positive | ≥ 3/4 |

**PBO 0.125 = best robustness result in v4 history**, matching S18 DXY breakthrough.
Sanity check rejection rate: 4/63 refits (6%) — all degenerate occupancy solutions.

### Regime Distribution (IS period, 10-asset)

| State | Old HMM (S1–S21) | New HMM (S22) |
|-------|------------------|----------------|
| Trending | ~13% | **42.3%** |
| Choppy | ~81% | **36.3%** |
| Stress | ~3% | **21.4%** |

The new cross-sectional features produce a dramatically more discriminating classifier.
Old 81% Choppy was a degenerate failure of the BTC-only feature set.

### Book ICs (unchanged by HMM change — IC computed pre-regime)

| Book | IC | Horizon |
|------|----|---------|
| TF | +0.0135 | 14d |
| CT | +0.0990 | 21d |
| FC | +0.0432 | 7d |
| **Composite** | **+0.036047** | — |

### What changed in S22

- `src/regime/hmm.py`: `build_hmm_features` replaced (3 BTC-only → 5 cross-sectional)
- `src/regime/hmm.py`: `thin_factor=5` observation thinning for EM fitting
- `src/regime/hmm.py`: `_label_states_by_means` hierarchical labeling (APMEM→STRESS, autocorr→TRENDING)
- `src/regime/hmm.py`: `_post_refit_sanity_checks` occupancy-only gate with accepted_model fallback
- `tests/test_regime/test_hmm.py`: 17 tests (up from 13), 874/874 suite total

### Signal directions for S23

FC book is highest-priority target (leave-one-out contribution +0.351 Sharpe vs TF +0.206, CT +0.142):
- Cross-asset funding dispersion (std of funding rates across assets)
- Vol-of-vol gate (reduce TF in Parkinson-vol-of-vol spikes)
- Hurst scaler with explicit trending-regime gate (regime-unconditional version failed S21)
