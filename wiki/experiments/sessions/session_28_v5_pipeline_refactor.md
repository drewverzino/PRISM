# Session 28 — v5 Pipeline Refactor (Phase 2: Extraction)

**Date:** 2026-04-11
**Status:** PHASE 2 COMPLETE (Phases 3-5 follow)
**Work type:** Architectural refactor (no experiments)
**Branch:** `feat/v5-pipeline` (cut from `feat/v4-architecture` HEAD)
**Source artifacts:**
- `docs/superpowers/specs/2026-04-11-v5-pipeline-refactor-design.md` — full design rationale
- `docs/superpowers/plans/2026-04-11-v5-pipeline-refactor.md` — 28-task implementation plan
- `autoresearch/notes/pre_v5_baselines.md` — pinned pre-refactor numbers

---

## Summary

Unifies three previously-divergent v4 portfolio pipelines into a single canonical
implementation at `src/portfolio/pipeline_v4.py`. Before this refactor, the same
signal state produced different Sharpe / CAGR / PBO numbers depending on which
pipeline you ran:

| Pipeline | Pre-v5 Sharpe | Post-v5 Sharpe |
|----------|---------------|----------------|
| `cli.py._run_pipeline_v4` (production) | 1.246381 | **1.246381** (bit-exact) |
| `autoresearch/evaluate_portfolio.py` (Tier 2 harness) | 0.894409 | **1.246381** (was 0.894) |
| `diagnose.py` via `autoresearch/_pipeline.py` | ~0.8751 | **1.2464** (was 0.8751) |

All three harnesses now produce identical numbers. The divergence was caused by
three different pipeline implementations with different portfolio construction
details (per-asset vs aggregate IC routing, Ledoit-Wolf vs raw correlation, tiered
vs flat costs, funding carry inclusion or not).

Phase 2 (extraction) is **behavior-preserving for `cli.py`** — the golden regression
test pins Sharpe 1.246381 to 1e-5 tolerance — and a **behavior change for the two
autoresearch harnesses**, which now adopt the production pipeline's numbers.

---

## Architecture

### New module: `src/portfolio/pipeline_v4.py`

Exports:
- `PipelineResult` dataclass (backward-compatible with the legacy tuple return, plus
  new fields for daily mode diagnostics introduced in Phase 3)
- `run_v4_pipeline(fs, symbols, **config)` — canonical entry point

Config surface (all production-appropriate defaults):
- `nav_start`, `rebal_threshold`, `cusum_threshold`, `max_rebal_interval_days`
- `dd_full_exit`, `dd_exponent`, `dd_floor`
- `base_vol_target`, `ic_curation_threshold`
- `enable_risk_manager`, `enable_cusum_gating`, `enable_daily_mode` (all False during
  Phase 2 and Phase 3; flipped to True as defaults in Phase 4)
- `cost_bps_overrides`, `book_scores_override` (ablation-study support for diagnose.py)

### Caller adaptations

All three existing callers become thin wrappers:

```python
# cli.py._run_pipeline_v4 (now 10 lines, was 172)
def _run_pipeline_v4(fs, symbols):
    from src.portfolio.pipeline_v4 import run_v4_pipeline
    result = run_v4_pipeline(fs, symbols)
    return result.weekly_returns, result.rule_states, fs

# autoresearch/evaluate_portfolio.py._run_pipeline (now 6 lines, was 152)
def _run_pipeline(fs, symbols):
    from src.portfolio.pipeline_v4 import run_v4_pipeline
    result = run_v4_pipeline(fs, symbols)
    return result.weekly_returns

# autoresearch/_pipeline.py.run_backtest_pipeline (135-line adapter that
# preserves legacy PipelineResult shape for diagnose.py backward compat)
```

### Key finding: pipeline divergence was material

The ~0.35 Sharpe gap between the production `cli.py` pipeline (1.246) and the
simpler `evaluate_portfolio.py` pipeline (0.894) reflected **five** missing features:

1. **Per-asset IC curation** — excludes noise-driven assets from trading
2. **Ledoit-Wolf correlation shrinkage** — better-conditioned diversification
3. **Tiered cost model** — realistic per-asset transaction costs (BTC/ETH 10bps,
   SOL/AVAX 25bps, LINK 40bps) instead of flat 12bps
4. **Funding carry accounting** — short-perp income captured in P&L
5. **Adaptive vol scalar** — exposure scaled by recent portfolio-level IC

Autoresearch Tier 2 experiments on the old simpler pipeline were measuring a
strictly worse-calibrated portfolio. Post-v5 Tier 2 measures the real production
system.

### Also discovered: session 27 prompt baseline was wrong

The session 27 prompt cited "S23 baseline: IS Sharpe 0.45, CAGR +6.5%". **Neither
`cli.py` nor `evaluate_portfolio.py` produces those numbers.** The figure originated
from a `wiki/experiments/sessions/session_26.md` table row that appears to have been
recorded before one of the recent reverts. The true production baseline on this
branch is Sharpe 1.246, CAGR +21.7%.

---

## Phase 2 commits (this session)

```
ccdce0c test(v5): golden regression test + fix rule_states type annotation
2a3e097 refactor(autoresearch): thin-wrap _pipeline.run_backtest_pipeline
7746363 refactor(autoresearch): thin-wrap evaluate_portfolio._run_pipeline
2a0c4bb refactor(cli): thin-wrap _run_pipeline_v4 around pipeline_v4.run_v4_pipeline
a63b22d feat(v5): port cli._run_pipeline_v4 body into pipeline_v4._run_weekly_mode
df505e0 feat(v5): scaffold pipeline_v4 module with PipelineResult + stub
83b9f01 docs(v5): capture cli._run_pipeline_v4 IS-window baseline (Task 4)
7797619 docs(v5): freeze pre-v5 Tier 1 + Tier 2 baselines
ee27bab docs(v5): add spec and implementation plan for pipeline refactor
5fbbee3 chore: commit portfolio IC-routing WIP from sessions S15-S23
```

## Phases roadmap

- **Phase 0 — Prerequisites** ✅ (Task 1-2: commit WIP, cut branch)
- **Phase 1 — Pin pre-v5 baselines** ✅ (Task 3-4)
- **Phase 2 — Pure extraction** ✅ (Task 5-10: behavior-preserving move + golden test)
- **Phase 3 — Daily mode** (Task 11-22: daily iteration with full RiskManager + global CUSUM cadence, behind `enable_daily_mode=False` flag)
- **Phase 4 — Flip defaults** (Task 23-25: flip enable_* to True, re-baseline, tag `v5-pipeline`)
- **Phase 5 — Cleanup** (Task 26-28: CLAUDE.md update, temp script deletion, final verification)

Post-Phase-4, autoresearch session prompts can sweep `rebal_threshold`, `cusum_threshold`,
`max_rebal_interval_days`, `dd_full_exit`, `dd_exponent`, and `base_vol_target` as
real tunable parameters — the tracks that were dead in the pre-v5 harness.

---

## Verification gates passed (Phase 2)

| Gate | Result |
|------|--------|
| Golden regression test (`TestWeeklyModeGolden::test_legacy_weekly_mode_matches_cli_baseline`) | PASS — Sharpe 1.246381 pinned to 1e-5 |
| `TestWeeklyModeGolden::test_pipeline_result_shape` | PASS — new fields populated correctly |
| Full pytest suite | **922 passed, 3 skipped** (920 pre-existing + 2 new) |
| `cli.py portfolio full-backtest` IS-window match | ✅ bit-exact |
| `evaluate_portfolio.py` produces unified numbers | ✅ moved 0.894 → 1.246 |
| `diagnose.py` runs end-to-end and reports Sharpe 1.2464 | ✅ unified |

---

## Interesting diagnostic findings surfaced by the unified pipeline

When `diagnose.py` re-runs on the unified pipeline, it reports:
- **Vol utilization 104.9%** (was 75.8% pre-unification) — the production pipeline
  actually uses slightly more vol than the target
- **8 drawdowns > 5%** (was 4) — more realistic risk profile
- **CT flagged as REMOVE_CANDIDATE** dead weight — worth investigating in a future
  session; this is a new finding enabled by the unification

---

## Cross-references
- [[experiments/sessions/session_27_signal_saturation]] — immediately prior session (the investigation that surfaced the pipeline divergence)
- [[architecture/portfolio_layer]] — v5 unified pipeline architecture
- [[performance/v4_current]] — baseline numbers (should be updated post-Phase-4)
