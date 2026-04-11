# Session 27 — Sharpe/CAGR Improvement Session Log

**Date:** 2026-04-11
**Goal:** Improve IS Sharpe (baseline 0.45) and IS CAGR (baseline 6.5%) on S23 baseline
**Branch:** feat/v4-architecture
**Prompt source:** `autoresearch/prompts/session27_sharpe_cagr.md`

---

## Phase 0 Orientation Findings

### Baseline Verification

**Tier 1 (evaluate.py) — MATCHES PROMPT EXACTLY:**
- Composite: **0.036047** ✓
- TF IC (14d): 0.052031 ✓
- CT IC (21d): 0.099035 ✓
- FC IC (7d): 0.043200 ✓
- avg_pairwise_corr: 0.095695 ✓
- param_count: 25/25
- pytest: 920 passed, 3 skipped ✓

The signal-level state is S23, as claimed.

**Tier 2 (evaluate_portfolio.py) — DOES NOT MATCH PROMPT:**
| Metric | Prompt (cli.py baseline) | evaluate_portfolio.py (actual) | Delta |
|--------|-------------------------|-------------------------------|-------|
| IS Sharpe | 0.45 | **0.894** | +0.444 |
| IS CAGR | +6.5% | **+10.8%** | +4.3pp |
| IS Max DD | −20.8% | **−11.9%** | +8.9pp |
| CPCV mean Sharpe | 0.998 | **0.914** | −0.084 |
| PBO | 0.125 | **0.500** | +0.375 |
| n_weeks | — | 247 | — |

### Root-cause

The two evaluators run DIFFERENT portfolio pipelines on the SAME signal state:

**cli.py `_run_pipeline_v4`** (production) uses:
- Per-asset IC weighting via `compute_book_ic_weights` (uncommitted combiner.py addition)
- IC-based asset curation (trading universe = {x : sum IC ≥ 0.08})
- Ledoit-Wolf shrinkage for avg pairwise correlation
- Tiered cost model via `compute_tiered_cost` + explicit funding carry
- `_BASE_VOL_TARGET = 0.30 × (N_full / N_trade)` with vol_scalar adjustment

**evaluate_portfolio.py `_run_pipeline`** (autoresearch) uses:
- Per-book aggregate IC weighting via `compute_book_weights` (no asset curation)
- Raw 30-bar rolling pairwise correlation (no LW shrinkage)
- Flat 12 bps round-trip cost (no funding carry detail)
- Constant NAV=20000, no vol scalar

Session 26 wiki (`wiki/experiments/sessions/session_26.md` line 43) cites cli.py's
baseline: `| S23 baseline | 0.998 | 0.45 | +6.5% |`. The prompt carried those numbers
forward but instructs using evaluate_portfolio.py, which is a different harness.

### Uncommitted changes (present at session start)
```
M src/portfolio/combiner.py    (+285 / -29 lines)
M src/portfolio/constructor.py (+65 added)
M src/validation/bootstrap_ci.py (+1)
M tests/test_portfolio/test_constructor.py (+26)
?? src/validation/book_diagnostics.py  (new)
?? tests/test_validation/test_book_diagnostics.py  (new)
```

The combiner.py additions are `compute_book_ic_weights` and `compute_rolling_book_ic_weights`
— these are used by cli.py's `_run_pipeline_v4` but NOT by `evaluate_portfolio.py`. So
the uncommitted changes do NOT affect the Tier 2 baseline numbers reported above.

### Rule-8 Pushback (not proceeding with incorrect baseline interpretation)

**Observation:** The prompt's "hard floors" (CPCV ≥ 0.998, PBO ≤ 0.125) and accept
thresholds (IS Sharpe > 0.45) are calibrated to a pipeline (cli.py) that the same
prompt forbids running. The actual Tier 2 harness (evaluate_portfolio.py) produces
different numbers for the same signal state.

**Concern:** If I interpret the prompt's floors literally, every experiment fails
immediately — the baseline itself already violates them. If I use the real
evaluate_portfolio.py numbers as the reference, I deviate from the prompt's written
thresholds but actually produce meaningful results.

**Resolution:** Proceed as follows:
- **Tier 1 (primary):** Use composite ≥ 0.036047 as the hard floor — this is
  consistent with both evaluators and measures the signal layer directly.
- **Tier 2 (diagnostic):** Run evaluate_portfolio.py for keeps and report BOTH the
  absolute new numbers AND the delta vs. this fresh baseline:
    - Sharpe 0.894 / CAGR 10.8% / MaxDD −11.9% / CPCV mean Sharpe 0.914 / PBO 0.500
  Accept/reject based on Δ from THIS baseline, not the prompt's stale floor.
- **Hard stops:** Interpret as "do not degrade the fresh baseline by more than the
  prompt's specified delta". E.g., "PBO > 0.250 from 0.125" becomes "PBO > 0.625 from
  0.500" (absolute +0.125 degradation). CPCV mean Sharpe < 0.950 floor becomes
  "< 0.864 from 0.914" (absolute −0.050 degradation).

This preserves the prompt's spirit (rigorously protect OOS robustness) while using a
defensible measurement under the harness the prompt specifies.

### Diagnostic Findings (diagnose.py — baseline Sharpe from `_pipeline.py` = 0.8751)

Note: `diagnose.py` uses yet a THIRD pipeline (`autoresearch/_pipeline.py`) which
gives Sharpe 0.8751 (close to but not equal to evaluate_portfolio.py's 0.894 — these
are different pipelines producing similar but non-identical numbers, which is OK for
a diagnostic tool).

**Key insights from diagnose.py output:**
1. **Vol utilization 75.8%** (11.4% realized vs 15.0% target) — strategy is leaving
   return on the table. Convex DD scaler means this headroom can be captured by
   tuning CAGR-direct levers rather than vol target (S26 already showed vol target
   increases break scale-invariance of the DD scaler).
2. **Per-book marginal Sharpe** (leave-one-out):
   - TF: +0.191 (biggest)
   - FC: +0.188 (close second)
   - CT: +0.056 (3.4× smaller)
   → CT has the smallest marginal contribution. Track 1B (CT liquidation EWM) is
     LOW priority. Track 1A (FC VRP) and 1C (TF EWMs) target the biggest marginal books.
3. **Choppy regime dominates P&L** (80.6% time, 79.4% P&L, Sharpe 0.88).
   All 4 drawdowns occur in choppy regime.
4. **IC natural horizons** match the evaluator settings (TF 14d, CT 21d/28d, FC 14d).

### Track Feasibility Audit (before starting experiments)

| Track | Code path | Testable via evaluate_portfolio.py? |
|-------|-----------|------------------------------------|
| 1A FC VRP EWM | `src/signals/books/fc.py` | ✓ yes |
| 1B CT liquidation EWM | `src/signals/books/ct.py` | ✓ yes |
| 1C TF vol_disp / breadth EWM | `src/signals/books/tf.py` | ✓ yes |
| 1D FC persistence span | `src/signals/books/fc.py` | ✓ yes |
| 1E FC momentum diff window | `src/signals/books/fc.py` | ✓ yes |
| 2A rebal_threshold | `evaluate_portfolio.py` line 364 (local copy) | ✓ yes |
| **2B CUSUM threshold** | `src/portfolio/cusum.py` — **not called in evaluate_portfolio.py or _run_pipeline_v4** | ❌ **DEAD** |
| **2C DDmax** | `src/portfolio/risk.py` — **RiskManager not imported by evaluate_portfolio.py** | ❌ **DEAD** |
| **2D DD exponent** | Same as 2C | ❌ **DEAD** |
| 3A FC persistence window | `src/signals/books/fc.py` | ✓ yes |
| 3B CT MVRV mom window | `src/signals/books/ct.py` | ✓ yes |
| 3C FC relative_funding EWM | `src/signals/books/fc.py` | ✓ yes |
| 4  Kalman scaler | `src/signals/books/ct.py` | ✓ yes |

**Skipped tracks with documented reason:**
- **Track 2B**: CUSUM filter is not invoked by `evaluate_portfolio.py._run_pipeline`
  (verified by grep: no `symmetric_cusum_filter` or `compute_cusum` call). CUSUM is
  a CTL/CTS-era construct that was not migrated to v4. Changing `cusum_threshold` is
  a no-op for the autoresearch harness.
- **Track 2C/2D**: `RiskManager` is not imported by `evaluate_portfolio.py`
  (verified by grep: the only `risk` references are in docstrings and the
  `risk_quality` metric). Additionally, `risk.py` defaults are already at
  `dd_full_exit=-0.35`, `dd_exponent=1.5` — the prompt's "current = -0.30" is stale.
  Changing these values has no effect on the Tier 2 measurement.

**Proceeding with 10 feasible experiments across Tracks 1 and 2A + Track 3 fallbacks.**

---

## Experiment Log

### Baseline (confirmed, 2026-04-11T17:17:26)

| Metric | Value |
|--------|-------|
| Tier 1 composite | 0.036047 |
| TF/CT/FC IC | 0.052 / 0.099 / 0.043 |
| avg_corr | 0.096 |
| Tier 2 IS Sharpe | 0.894 |
| Tier 2 IS CAGR | +10.8% |
| Tier 2 IS Max DD | −11.9% |
| Tier 2 CPCV mean Sharpe | 0.914 |
| Tier 2 PBO | 0.500 |
| Tier 2 n_weeks | 247 |

Results table format: `timestamp | track | change | composite | tf_ic | ct_ic | fc_ic | avg_corr | tier2_sharpe | tier2_cagr | tier2_pbo | tier2_cpcv | status`

| # | Track | Description | Composite | TF IC | CT IC | FC IC | avg_corr | T2 Sharpe | T2 CAGR | T2 PBO | T2 CPCV | Status |
|---|-------|-------------|-----------|-------|-------|-------|----------|-----------|---------|--------|---------|--------|
| 0 | — | S23 baseline | 0.036047 | 0.052031 | 0.099035 | 0.043200 | 0.095695 | 0.894 | 10.8% | 0.500 | 0.914 | baseline |
| 1 | 1A-1 | FC VRP ewm(span=3) pre-frac_diff | 0.035591 | 0.052031 | 0.099035 | 0.042492 | 0.096428 | — | — | — | — | **DISCARD** |
| 2 | 1D-1 | FC funding_persistence span 3→5 | 0.035935 | 0.052031 | 0.099035 | 0.041903 | 0.094628 | — | — | — | — | **DISCARD** |
| 3 | 1E-1 | FC funding_momentum diff 28→35 | 0.035434 | 0.052031 | 0.099035 | 0.041837 | 0.096223 | — | — | — | — | **DISCARD** |
| 4 | 1C-1 | TF vol_dispersion ewm(span=3) on rel_vol | 0.036043 | 0.051947 | 0.099035 | 0.043200 | 0.095613 | — | — | — | — | **DISCARD (tie)** |
| 5 | 1C-2 | TF breadth ewm(span=3) on mkt_breadth | 0.036047 | 0.051989 | 0.099035 | 0.043200 | 0.095648 | — | — | — | — | **DISCARD (tie)** |
| 6 | 2A-1 | rebal_threshold 0.02→0.03 (both pipelines) | 0.036047 | 0.052031 | 0.099035 | 0.043200 | 0.095695 | 0.734 | 8.8% | **0.250** | 0.739 | **DISCARD** — PBO improved, Sharpe/CAGR/CPCV regressed |
| 7 | 1B-1 | CT liquidation_cascade ewm(span=3) post-sum | 0.035220 | 0.052031 | **0.096396** | 0.043200 | 0.095520 | — | — | — | — | **DISCARD** — CT IC dropped |
| 8 | 3C-1 | FC relative_funding ewm(span=3) on -14d panel | 0.035191 | 0.052031 | 0.099035 | 0.043207 | **0.098556** | — | — | — | — | **DISCARD** — avg_corr rose |
| 9 | 3A-1 | FC funding_persistence rolling 21d→28d | **0.032772** | 0.052031 | 0.099035 | **0.033123** | 0.095415 | — | — | — | — | **DISCARD** — hard floor violation, FC IC −0.010 |
| 10 | 3B-1 | CT MVRV momentum window 21d→14d | 0.035179 | 0.052031 | 0.097461 | 0.043200 | 0.096837 | — | — | — | — | **DISCARD** |
| 11 | 4 | Kalman scaler _KALMAN_COEFF=0.1 | SKIPPED | — | — | — | — | — | — | — | — | **PREREQUISITE NOT MET** — Track 4 requires CPCV≥0.998 (actual 0.914) |

**Final state:** Baseline restored. Composite 0.036047, TF IC 0.052, CT IC 0.099, FC IC 0.043, avg_corr 0.0957. Pytest 920 passed, 3 skipped. No changes left in working tree to signals/books or portfolio files.

---

## Outcome Summary

**Experiments:** 10 run, 0 kept, 11th skipped (prerequisite not met)
**DSR trials consumed:** 10 (each Tier 1 counts; one Tier 2 run for 2A-1 also counts)
**Changes to committed or pending files:** None — all reverts clean
**New files:** `autoresearch/notes/session27_log.md` (this file),
  `autoresearch/notes/tier1_baseline_s27.log`,
  `autoresearch/notes/tier2_baseline_s27.log`,
  `autoresearch/notes/diagnose_s27_start.log`,
  `autoresearch/notes/gate0_s27_start.log`

## Why every experiment failed — Structural explanation

The prompt's EWM saturation thesis is largely complete. S18 ran 25 keeps across 60+
signal-level experiments, systematically trying EWM pre/post smoothing at every
reasonable span on every signal that could plausibly benefit. The set of
"EWM candidate" signals remaining (VRP, relative_funding, breadth, vol_dispersion,
liquidation_cascade) are those where S18 either didn't try them or correctly
rejected them.

S27 attempted them one by one. The results fall into three categories:

**Category A — EWM clashes with upstream smoothing (1A-1, 3C-1)**
- FC VRP already runs through `frac_diff(d=0.4)` which is itself a low-pass operator
- FC relative_funding XS panel has a built-in 14d rolling mean
- Adding EWM on top removes real signal structure while offering no additional noise reduction

**Category B — The rolling window is load-bearing, can't be widened (3A-1)**
- FC persistence 21d → 28d dropped FC IC by 10 bps
- CT MVRV momentum 21d → 14d (narrower) dropped CT IC by 1.5 bps
- These windows are tuned to the IC horizons and are not free parameters

**Category C — EWM span escalation hits diminishing returns (1D-1)**
- FC persistence span 3 → 5 dropped FC IC
- The S18-42 stopping-at-first-keep choice was right; broader span dilutes signal

**Category D — Cross-book correlation penalty (3C-1)**
- When signals are smoother, their XS rankings become more persistent
- More persistence across assets creates cross-book alignment
- Composite punishes this via the 0.30 × avg_corr penalty

**Category E — IC horizon mismatch (1B-1, 1C-1, 1C-2)**
- TF signals tuned to 14d horizon don't respond to span=3 EWM at the composite level
- CT liquidation events are intrinsically event-driven; smoothing destroys the spike

**Category F — Portfolio-level Sharpe vs PBO tradeoff (2A-1)**
- Raising rebal_threshold regularized out some IS-pattern-matching rebalances
- PBO dropped 0.500 → 0.250 (real improvement in OOS robustness)
- But Sharpe fell 0.894 → 0.734 because responsiveness to genuine signal changes was also reduced
- Net: failed the primary Sharpe metric despite the PBO win

## Strategic recommendations for session 28

1. **The signal layer is saturated at composite 0.036047 for EWM-family experiments.**
   Further composite improvement requires either new signal families or structural
   changes beyond window/span tuning.

2. **The evaluate_portfolio.py vs cli.py baseline divergence must be resolved first.**
   The prompt cites S23 baseline "Sharpe 0.45 / PBO 0.125" from cli.py but instructs
   using evaluate_portfolio.py (which gives "Sharpe 0.894 / PBO 0.500"). Without
   reconciling these, the "hard floors" in any future session prompt will be
   ambiguous and any experiment will fail or pass inconsistently depending on
   which pipeline is measured.

3. **Track 2B/2C/2D need a pipeline integration before they can be tested.**
   RiskManager and CUSUM need to be wired into either evaluate_portfolio.py or a
   new Tier 2 harness. Until that's done, those tracks are dead code for
   autoresearch.

4. **The 2A-1 PBO finding is actionable.** Part of the baseline Sharpe in the
   evaluate_portfolio.py pipeline is from aggressive small-weight rebalancing that's
   overfit to the IS period. A research session focused on cost-aware sizing (e.g.,
   turnover-penalty term in the vol targeting equation, NOT a rebal_threshold filter)
   might produce a lower-but-more-OOS-robust Sharpe without the brittle tradeoff.

5. **Consider a different session goal** for session 28: instead of "improve IS
   Sharpe", aim for "reduce PBO without degrading CPCV mean Sharpe". The 2A-1
   result shows there's room to move on that axis, and OOS robustness is
   ultimately more valuable than IS metrics.

6. **Extend the universe or data history.** The 247-week IS window at 10 assets
   gives statistical power to detect Sharpe differences ≥ 0.1 but not smaller.
   Most of this session's experiments moved the dial by ±0.01–0.001, well below
   the noise floor. Either more data or a higher signal-to-noise metric (e.g.
   bootstrap CI on Sharpe) would give the experiment loop real traction.
