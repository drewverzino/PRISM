# Autoresearch Session 29 — Characterize v5 Daily-Mode Behavior

You are an autonomous quantitative research agent operating on the PRISM
systematic crypto long-short strategy. The v5 pipeline refactor just shipped
(`feat/v4-architecture` at tag `v5-pipeline`). This session is a **behavior
characterization study** of the new daily-iteration + CUSUM-cadence pipeline.
It is NOT a signal-tuning session.

---

## Primary Goal

Map the Sharpe × PBO × CPCV trade-off surface across the v5 pipeline's new
tunable parameters, and diagnose whether the PBO rise (0.500 → 0.750) observed
at default settings is a real overfit signal or an artifact of the increased
decision count under CUSUM-driven rebalancing.

**This is a discovery session, not a target-chasing session.** Your success
criteria are:

1. A documented Sharpe × PBO Pareto frontier across the parameter grid
2. A concrete recommendation for the post-session v5 defaults
3. A per-regime decomposition of the CUSUM event distribution
4. Either a diagnosis that the PBO rise IS path-dependent overfit, OR evidence
   that it's purely a function of decision count

**Do not pursue raw Sharpe/CAGR improvements.** The v5 baseline is already
+14% Sharpe vs pre-v5 weekly mode. This session is about understanding what
we just shipped, not beating it further.

---

## Baseline (frozen)

From `autoresearch/notes/v5_baselines.md` at commit `3870956`:

| Metric | v5 default (daily+CUSUM, no RM) |
|--------|----------------------------------|
| Composite (Tier 1) | 0.036047 |
| IS Sharpe | 1.423892 |
| IS CAGR | +22.38% |
| IS Max DD | -19.46% |
| Realized vol | 14.18% |
| CPCV mean Sharpe | 1.461 |
| CPCV % positive | 100% (15/15) |
| PBO | 0.750 |
| n_rebals | 328 |
| n_weeks (resampled) | 247 |

Legacy weekly mode (reachable via `enable_daily_mode=False,
enable_risk_manager=False, enable_cusum_gating=False`):

| Metric | Legacy weekly |
|--------|---------------|
| IS Sharpe | 1.246381 |
| IS CAGR | +21.67% |
| IS Max DD | -17.56% |
| CPCV mean Sharpe | 1.294 |
| PBO | 0.500 |
| n_rebals | 247 |

Daily mode with CUSUM **off** (bit-exact with weekly mode to 0.004 Sharpe):

| Metric | Daily, weekly fallback |
|--------|------------------------|
| Sharpe | 1.2427 |
| CAGR | +21.6% |
| Max DD | -17.6% |
| n_rebals | 239 |

---

## Pipeline parameters now live (new sweep surface)

```python
run_v4_pipeline(
    fs, symbols,
    # Daily loop + cadence (the core v5 additions)
    enable_daily_mode: bool = True,
    enable_cusum_gating: bool = True,
    cusum_threshold: float = 0.05,        # BTC log-return threshold for CUSUM events
    max_rebal_interval_days: int = 14,    # max days between forced rebalances

    # Existing tunables (still live)
    rebal_threshold: float = 0.02,        # skip rebal if max |Δw| < this
    base_vol_target: float = 0.30,        # scaled by N_full/N_trade
    ic_curation_threshold: float = 0.08,  # asset-inclusion IC threshold

    # DO NOT TOUCH this session
    enable_risk_manager: bool = False,    # Bug 6 pending — out of scope
)
```

### Hard constraints for this session

- **Do not modify any signal book** (`src/signals/books/*`). Session 27 established
  the signal layer is saturated; this session is about portfolio-level behavior.
- **Do not modify `compute_target_weights`, `apply_granularity_filter`, or
  `compute_tiered_cost`**. These are NAV-independent primitives and not part
  of the research surface.
- **Do not enable `RiskManager`**. Bug 6 (per-position stop-loss scale
  mismatch between unweighted cumret and weighted threshold) is documented
  in `autoresearch/notes/v5_baselines.md` and out of scope.
- **Do not modify `run_v4_pipeline` internals**. The parameter sweep is
  entirely via keyword arguments.
- **Do not modify the golden regression test** or
  `test_pipeline_v4.py::TestWeeklyModeGolden`. Weekly-mode reproducibility
  is a hard invariant.

---

## Evaluation protocol

### Gate 0 — pytest

```bash
uv run pytest tests/ -q --tb=line
```

Expected: `924 passed, 3 skipped, 8 deselected`. Integration tests
(`TestDailyMode`) are excluded by default via `pyproject.toml`'s
`addopts = "-m 'not integration'"`.

### Tier 1 — composite (signal-level, unchanged)

```bash
uv run python autoresearch/evaluate.py
```

Expected: `composite: 0.036047`. This session does **not** change the signal
layer, so composite must stay at this exact value. Any drift means a
downstream change leaked into signal-building code — revert and investigate.

### Tier 2 — portfolio backtest

```bash
uv run python autoresearch/evaluate_portfolio.py
```

This is the primary metric harness. Default config = v5 defaults.

To test parameter sweeps without editing the harness, write a small
driver script that constructs its own FeatureStore and calls
`run_v4_pipeline(fs, symbols, **overrides)` directly. Example:

```python
# scripts/sweep_cusum_threshold.py
from src.portfolio.pipeline_v4 import run_v4_pipeline
from src.data.features import FeatureStore
from src.data.store import DataStore
from src.config import DB_PATH, DEFAULT_SYMBOLS
from src.validation.cpcv import run_cpcv
from src.validation.pbo import compute_pbo

store = DataStore(DB_PATH)
# ... (IS-window fs setup matching evaluate_portfolio.py)
for cusum_thresh in [0.03, 0.04, 0.05, 0.06, 0.07, 0.08]:
    result = run_v4_pipeline(fs, symbols, cusum_threshold=cusum_thresh)
    wr = result.weekly_returns
    cpcv = run_cpcv(wr, cost_per_period=0.0)
    pbo = compute_pbo(cpcv["path_sharpes"])
    # ... report Sharpe, CAGR, CPCV mean, PBO, n_rebals
```

**Do not run `portfolio backtest-v4` or any CLI backtest subcommand.** They
may load the full data range including holdout. Stick to the autoresearch
harnesses and direct `run_v4_pipeline` calls.

### Metric definitions (for consistency across experiments)

- **IS Sharpe** = `mean(weekly_returns) / std(weekly_returns) × sqrt(52)`
- **IS CAGR** = `exp(sum(weekly_returns)) ^ (52/n) - 1`
- **CPCV mean Sharpe** = mean across 15 CPCV paths from `run_cpcv(weekly_returns, cost_per_period=0.0)`
- **PBO** = `compute_pbo(cpcv['path_sharpes'])['pbo']`
- **n_rebals** = length of `result.rebal_dates`

---

## Research Tracks (priority order)

### Track 1 — CUSUM threshold sweep (highest priority)

**Question:** does a higher CUSUM threshold (fewer, more significant events)
preserve the Sharpe gain while reducing PBO?

**Hypothesis:** the default `cusum_threshold=0.05` produces ~328 rebals over 5
years, nearly double weekly mode's 247. More decision points = more chances
for IS-specific pattern matching, which could inflate PBO without reflecting
genuine overfit. A higher threshold reduces event count toward the weekly
baseline while keeping the "react to significant BTC moves" advantage.

**Sweep:**
```
cusum_threshold ∈ {0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.10}
```

Keep everything else at v5 defaults (`max_rebal_interval_days=14`,
`rebal_threshold=0.02`, etc.).

**Measure** for each point: IS Sharpe, CAGR, Max DD, realized vol, CPCV mean
Sharpe, CPCV % positive, PBO, n_rebals. Plot or tabulate the Sharpe × PBO
Pareto frontier.

**Accept as "interesting finding"** if any threshold produces Sharpe ≥ 1.35
AND PBO ≤ 0.60. **Report everything** — even points that don't hit that bar
are valuable for characterizing the surface.

### Track 2 — max_rebal_interval_days sweep

**Question:** does lengthening the safety-net interval reduce PBO without
hurting the CUSUM-driven gains?

**Hypothesis:** `max_rebal_interval_days=14` fires time-based rebalances
whenever CUSUM has been quiet for 2 weeks. Longer intervals mean fewer
time-based rebals, which tests whether PBO is driven by CUSUM events
(information-driven) or by the time-based safety net (calendar-driven).

**Sweep:**
```
max_rebal_interval_days ∈ {7, 10, 14, 21, 28, 42}
```

Keep `cusum_threshold=0.05`. 

**Compare** against the best point from Track 1 to see if the two parameters
interact.

### Track 3 — 2D grid: cusum_threshold × max_rebal_interval_days

**Question:** after Tracks 1 and 2, do the best-one-axis points stay best in
the 2D grid, or is there an interaction effect?

**Grid:** 3-4 values each on the axes where Tracks 1+2 showed the most
sensitivity. Don't do a full 7×6 grid — pick the most informative subset.
E.g.:
```
cusum_threshold × max_rebal_interval_days = {0.04, 0.05, 0.06} × {10, 14, 21}
```

**Output:** a 3×3 (or whatever size) table of (Sharpe, PBO, n_rebals).

### Track 4 — Per-regime CUSUM event decomposition

**Question:** are CUSUM events clustered in trending/choppy/stress regimes,
or uniformly distributed?

**Hypothesis:** if CUSUM events are over-represented in stress regimes (big
price moves), the portfolio may be over-trading during the periods where
signals are noisiest. A regime-conditional CUSUM threshold might help.

**Method:**
1. Run `run_v4_pipeline(fs, symbols)` with v5 defaults and capture
   `result.cusum_events` and `result.blended_posterior`.
2. For each CUSUM event, look up the regime (dominant state from
   `blended_posterior[['p_trending', 'p_choppy', 'p_stress']].idxmax(axis=1)`).
3. Tabulate: {regime → count of events, % of total, avg event magnitude}.
4. Compare against baseline: {regime → % of time}.
5. Compute over/under-representation ratio per regime.

**Interpretation:** if events cluster 3× more than time-share in stress
regime, that's a research finding. Document it in the wiki; do NOT attempt
to "fix" it in this session (that's a new signal-design question, out of
scope here).

### Track 5 — Max DD under daily tracking

**Question:** the v5 default reports Max DD = −19.5% vs weekly mode's −17.6%.
Is this because daily tracking exposes intra-period drawdowns that weekly
aggregation masked, or because CUSUM over-rebalancing creates new drawdowns?

**Method:**
1. Run daily mode with CUSUM off (weekly fallback): Max DD should be ~−17.6%
   (matches weekly mode to within aggregation noise).
2. Run daily mode with CUSUM on: Max DD goes to −19.5%.
3. Compare the `daily_nav` series between the two runs. Find the windows
   where they diverge. Check whether the divergence is isolated to specific
   dates or consistent throughout.

**Interpretation:** if CUSUM-induced rebalances on specific dates cause the
extra drawdown, that's a cost-attribution finding. Document it.

### Track 6 — rebal_threshold sensitivity under daily mode

**Question:** in the old weekly mode, `rebal_threshold=0.02` was a real PBO
lever (session 27's 2A-1 experiment: 0.02→0.03 dropped PBO 0.500→0.250 at
the cost of Sharpe 0.894→0.734). Under v5 daily mode + CUSUM, does this
parameter still matter the same way?

**Sweep:**
```
rebal_threshold ∈ {0.00, 0.01, 0.02, 0.03, 0.04}
```

Keep `cusum_threshold=0.05`, `max_rebal_interval_days=14`.

**Hypothesis:** with CUSUM gating the rebal decisions, the effective number
of "real" rebal triggers is already filtered. rebal_threshold on top of that
may have diminishing returns.

### Track 7 (low priority) — base_vol_target sensitivity

**Question:** with a bit-exact daily loop that tracks per-day NAV, does the
vol target still produce realized vol near the target?

**Current:** `base_vol_target=0.30`, realized vol = 14.18% (targeting 15%).

**Sweep:**
```
base_vol_target ∈ {0.25, 0.30, 0.35, 0.40}
```

Keep other params at v5 defaults.

**Report:** realized vol per setting, Sharpe, CAGR, Max DD. Check whether the
realized/target ratio is stable across settings (it should be; if not, that
suggests a convex non-linearity that v5 introduces).

---

## Hard stop conditions

Stop the session and write a morning report if any of these occur:

1. **Tier 1 composite drifts from 0.036047** — someone accidentally touched
   a signal book. Revert and investigate.
2. **Golden regression test fails** — the weekly-mode opt-out path is
   supposed to be bit-exact. Any failure means the v5 refactor invariant
   was violated.
3. **Any experiment produces PBO > 0.85** — at that level the backtest is
   suspect regardless of Sharpe. Revert immediately.
4. **Any experiment produces CPCV % positive < 70% (< 11/15 paths)** —
   the baseline is 100%. A drop below 11/15 is a severe OOS degradation.
5. **Full pytest drops below 924 passed** — something broke in the test
   suite. Stop and fix before continuing.

## Checkpoint protocol

- Every 5 experiments: append to a session log at
  `autoresearch/notes/session29_log.md` and commit.
- Every 10 experiments: write a progress summary to the wiki at
  `wiki/experiments/sessions/session_29_daily_mode_characterization.md`.
- At end of session: write a morning report at
  `autoresearch/notes/morning_report_s29.md` with:
  - All 7 tracks' findings
  - The Sharpe × PBO Pareto frontier
  - A recommended post-session v5 default config (if different from current)
  - Open questions for session 30

## Out-of-scope (do NOT pursue)

- Signal tuning (any change to `src/signals/**`)
- Regime classifier tuning (any change to `src/regime/**`)
- Validation framework changes (any change to `src/validation/**`)
- RiskManager activation or Bug 6 fix (separate work item)
- Any change to `run_v4_pipeline` internals — only keyword-argument sweeps
- Any change to the golden regression test
- Any change to `compute_target_weights`, `apply_granularity_filter`, or cost primitives

## Session Goal in plain language

We just shipped a major portfolio-construction refactor. The new pipeline
produces better Sharpe and CAGR but also a higher PBO. Before we use this
pipeline for real research (or deploy it), we need to **understand why the
numbers look the way they do**. This session is 100% about characterization,
not optimization.

The output of this session should be:
1. A report that a future-you (or another researcher) can read to understand
   the v5 pipeline's strengths, weaknesses, and sensitivity to its free
   parameters.
2. A recommended parameter set for post-S29 v5 defaults, based on the
   Pareto frontier, not a single-metric optimization.
3. A list of clearly-articulated open questions for the next session.

If you find yourself trying to "beat 1.424 Sharpe" you've drifted from the
mission. Stop, re-read this paragraph, and return to characterization work.
