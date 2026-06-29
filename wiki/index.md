# PRISM Wiki Index
This is the master catalog of all wiki pages. Updated automatically by `uv run python -m src wiki ingest`.
For raw experiment data see: `autoresearch/results.tsv` and `autoresearch/results_detail.jsonl`.

> ## 📍 CURRENT STATE — start here (2026-06-28)
> Much of this wiki is auto-generated and **stale at Session 32** (pre-audit, pre-data-remediation).
> For the authoritative current picture, read these first; where they disagree with a wiki page, they win:
> - **`docs/STRATEGY_STATE.md`** — golden one-pager (data foundation, the honest near-null headline, deployed levers).
> - **`docs/research/2026-06-28-research-consolidation.md`** — the full "ship the books" research ledger
>   (2026-06-24 → 06-28): every ML/vol-regime/sizing thread, verdicts, sourced numbers, dispositions.
>
> **Honest current headline:** IS Sharpe ≈ 0.38–0.50 net of $10MM costs (below BTC B&H 0.77) — a
> disciplined near-null. The entire ML/vol-regime/sizing program is net-of-cost NULL; the one deployable
> gain (idle-cash yield) is an accounting overlay, not alpha. **DSR and PBO are retired**; the nested
> walk-forward OOS is the sole trust anchor. 🔴 Open: 2026-H1 strategy-level OOS failure (deferred).

---
## Experiments

### Sessions
- [[experiments/sessions/session_01]] — 10 experiments run, 5 kept, 5 discarded. - 8 experiments run, 0 kept, 2 data-blocked (A.3 adaptive CUSUM, A.2 FGI no-op), 8 discarded
- [[experiments/sessions/session_02]] — 14 experiments run, 5 kept, 9 discarded. - **Branch:** autoresearch/20260404-0130
- [[experiments/sessions/session_03]] — 13 experiments run, 5 kept, 8 discarded. - **Branch:** autoresearch/20260404-1342
- [[experiments/sessions/session_04]] — 13 experiments run, 5 kept, 8 discarded. - **Branch:** autoresearch/20260404-1342
- [[experiments/sessions/session_05]] — 16 experiments run, 5 kept, 11 discarded. - **Branch:** autoresearch/20260404-1342
- [[experiments/sessions/session_06]] — 108 experiments run, 52 kept, 56 discarded. - **Branch:** autoresearch/20260404-2100
- [[experiments/sessions/session_07]] — 9 experiments run, 0 kept, 8 discarded. - 8 experiments run, 0 kept, 2 data-blocked (A.3 adaptive CUSUM, A.2 FGI no-op), 8 discarded
- [[experiments/sessions/session_08]] — v4 architecture implementation (Step 0 per `PRISM_v4_implementation_spec.md`). No experiments run —
- [[experiments/sessions/session_09]] — v4 architecture implementation continuation. Steps 1 and 2 of `PRISM_v4_implementation_spec.md`
- [[experiments/sessions/session_10]] — v4 architecture Steps 3 and 4 complete. TF (Trend Following) book replaces TFL+TFS.
- [[experiments/sessions/session_11]] — v4 Steps 5 through 7 complete. BOCPD changepoint detector, scalar matrix M (3x3),
- [[experiments/sessions/session_12]] — v4 Step 8 complete. combiner.py gains `compute_net_forecast_v4()` wiring the
- [[experiments/sessions/session_13]] — Steps 9 and 10 complete. CLI wired for v4 commands. IS backtest comparison run:
- [[experiments/sessions/session_14]] — Infrastructure session: migrated all autoresearch evaluation harnesses from the v3 4-book
- [[experiments/sessions/session_15]] — First v4 autoresearch research cycle. Started with all three books having non-positive IC
- [[experiments/sessions/session_16]] — Overnight autonomous research session following Session 15. Started with composite=+0.0003 (S15 end).
- [[experiments/sessions/session_17]] — *(no summary)*
- [[experiments/sessions/session_18]] — Session 18 was an autonomous overnight research run targeting composite metric improvement
- [[experiments/sessions/session_19]] — Reviewed the PRISM v2 specification addendum against the current v4 architecture.
- [[experiments/sessions/session_20]] — Discovered that the S19 v2 addendum additions caused a catastrophic composite regression
- [[experiments/sessions/session_21]] — Primary purpose was establishing the true 10-asset IS baseline after the universe
- [[experiments/sessions/session_22]] — Redesigned the HMM regime classifier from 3 BTC-only features to 5 cross-sectional
- [[experiments/sessions/session_23]] — Added one model-based signal stub per book. All stubs are weight=0.0 — they do not
- [[experiments/sessions/session_24]] — *(no summary)*
- [[experiments/sessions/session_25]] — *(no summary)*
- [[experiments/sessions/session_26]] — This session completed three things:
- [[experiments/sessions/session_27_signal_saturation]] — The session 27 autoresearch run targeted IS Sharpe and CAGR improvement via EWM smoothing
- [[experiments/sessions/session_28_v5_pipeline_refactor]] — Unifies three previously-divergent v4 portfolio pipelines into a single canonical
- [[experiments/sessions/session_29_daily_mode_characterization]] — **Discovery session, not target-chasing.** 33 experiments run across 7
- [[experiments/sessions/session_30_structural_changes]] — **Structural-change session, not pure parameter sweep.** Followed the S30 plan at
- [[experiments/sessions/session_31_pbo_cracking]] — **Targeted PBO cracking session.** Followed the S31 plan at
- [[experiments/sessions/session_32_walk_forward_cv]] — *(no summary)*

### Signals
- [[experiments/signals/ct]] — CT (Contrarian) book — v4 architecture. Replaces CTL + CTS from v3.
- [[experiments/signals/ctl]] — CTL book IC history across all autoresearch sessions. IC range over kept experiments: 0.0232 → 0.0990. 37 experiments specifically targeted this book.
- [[experiments/signals/cts]] — CTS book IC history across all autoresearch sessions. IC range over kept experiments: -0.0629 → 0.0432. 38 experiments specifically targeted this book.
- [[experiments/signals/fc]] — FC (Funding Carry) book — v4 architecture. New book with no direct v3 predecessor.
- [[experiments/signals/tf]] — TF (Trend Following) book — v4 architecture. Replaces TFL + TFS from v3.
- [[experiments/signals/tfl]] — TFL book IC history across all autoresearch sessions. IC range over kept experiments: 0.0672 → 0.0520. 22 experiments specifically targeted this book.
- [[experiments/signals/tfs]] — TFS book IC history across all autoresearch sessions. IC range over kept experiments: -0.0094 → 0.0000. 23 experiments specifically targeted this book.

## Analysis
- [[analysis/factor_attribution]] — Jensen alpha, factor regressions, rolling betas vs BTC/ETH/SPY.
- [[analysis/holdout_deep_dive]] — *(Migrated from memory system)*
- [[analysis/monte_carlo]] — Block bootstrap fan chart, metric distributions, drawdown/return probabilities. Key metrics: metadata={'n_sims': 5000, 'block_length_weeks': 6, 'periods_per_year': 52.0, 'warning': 'ALL RESULTS ARE IN-SAMPLE. Bootstrapped from the IS backtest return series. Not predictive of future performance. See CLAUDE.md §Rule 3.'}, observed={'sharpe': 1.2936410261499143, 'cagr': 0.2526747364001607, 'max_drawdown': -0.16200392880869985, 'calmar': 1.5596827697834923, 'sortino': 1.5619283459563091}, block_bootstrap_percentiles={'sharpe': {'p5': 0.5234851521087726, 'p10': 0.7043627132659884, 'p25': 0.9962035483262913, 'p50': 1.3117075570419643, 'p75': 1.6316987041179627, 'p90': 1.9154100848916769, 'p95': 2.055871468289892}, 'cagr': {'p5': 0.08442603453239553, 'p10': 0.12229463748857719, 'p25': 0.18208081949649263, 'p50': 0.25206934071257603, 'p75': 0.32855761781391823, 'p90': 0.398172309821979, 'p95': 0.44143196407752955}, 'max_drawdown': {'p5': -0.2636772069448266, 'p10': -0.23293971527901516, 'p25': -0.186560276092982, 'p50': -0.1506464031999729, 'p75': -0.1301717366784556, 'p90': -0.10970500142592836, 'p95': -0.08413545572767489}, 'calmar': {'p5': 0.3751123578340866, 'p10': 0.5915843972630387, 'p25': 1.0251709309734158, 'p50': 1.667825607809569, 'p75': 2.5067022754655572, 'p90': 3.5284412904779665, 'p95': 4.4378173097921065}, 'sortino': {'p5': 0.5074128247337338, 'p10': 0.713384178123294, 'p25': 1.0904631458473164, 'p50': 1.6132064865260647, 'p75': 2.3014138403462185, 'p90': 3.2376497699622804, 'p95': 3.976650689511059}}, iid_bootstrap_percentiles={'sharpe': {'p5': 0.4746184868172115, 'p10': 0.6532906747611531, 'p25': 0.9717674926560216, 'p50': 1.3226043516452375, 'p75': 1.6644314077804558, 'p90': 1.963321973176208, 'p95': 2.1505658945697297}, 'cagr': {'p5': 0.07127107047796007, 'p10': 0.10859701368185584, 'p25': 0.1755747812092472, 'p50': 0.25391823308628403, 'p75': 0.334477429469011, 'p90': 0.41107437660812046, 'p95': 0.4645142819814248}, 'max_drawdown': {'p5': -0.3105420702709375, 'p10': -0.2738134059795109, 'p25': -0.21908814839595758, 'p50': -0.16946338322921922, 'p75': -0.13857165271228575, 'p90': -0.10701329279733131, 'p95': -0.08040478486289716}, 'calmar': {'p5': 0.27095441178672364, 'p10': 0.442216361795673, 'p25': 0.8585765084256854, 'p50': 1.4672277743087556, 'p75': 2.3311451359737028, 'p90': 3.5047806541303284, 'p95': 4.769314268827369}, 'sortino': {'p5': 0.6658058200188853, 'p10': 0.987518846760751, 'p25': 1.5837473217080291, 'p50': 2.433436461765685, 'p75': 3.5143148701260634, 'p90': 4.991773371976853, 'p95': 6.100369535826491}}
- [[analysis/paper_trading_forward]] — Jan-Apr 2026 forward test log. Kill switch status. Regime composition.
- [[analysis/parameter_sensitivity]] — 6-dimensional sensitivity: vol target, DD scale, CUSUM threshold, etc.
- [[analysis/statistical_rigor]] — ======================================================================== | PRISM COMPREHENSIVE STATISTICAL RIGOR ANALYSIS
- [[analysis/tail_risk]] — ====================================================================== | BACKTEST BASELINE (IN-SAMPLE -- do not trade on this)
- [[analysis/temporal_stability]] — ======================================================================== | PRISM TEMPORAL STABILITY & WALK-FORWARD REPORT
- [[analysis/universe_expansion]] — ====================================================================== | PRISM UNIVERSE EXPANSION IC DIAGNOSTIC � SUMMARY

## Architecture
- [[architecture/claude_md_research]] — Research findings extracted from CLAUDE.md during wiki migration. See individual wiki pages for canonical versions.
- [[architecture/dashboard_monitoring]] — *(no summary)*
- [[architecture/data_layer]] — v4 dual-venue universe: 10 Phase 1 assets (CFM) + 15 Phase 2 assets (Kraken Futures) = 25 total.
- [[architecture/performance_optimization]] — Two-phase optimization effort targeting pipeline execution latency, data throughput,
- [[architecture/portfolio_layer]] — Portfolio combination pipeline: net forecast → conviction → vol-targeting → Kelly sizing → Ledoit-Wolf correlation → granularity filter → drawdown scaling. Target vol 15% annualized. Realized vol ~15-16% post-v5 unification (was ~12-13% pre-v5 under the simpler evaluate_portfolio.py pipeline).
- [[architecture/regime_layer]] — 3-state regime classifier combining a rule-based gate (ADX + vol ratio + breadth) with a 3-state diagonal Gaussian HMM. States: Trending (~42%), Choppy (~36%), Stress (~21%) — measured on 10-asset IS period after S22 feature redesign. Regime-conditional book weights are fixed templates derived from first principles — never optimized.
- [[architecture/signal_books]] — v4 architecture: **3 books** (TF, CT, FC) replace v3 4-book (TFL, TFS, CTL, CTS).
- [[architecture/validation_framework]] — Six-gate validation framework: CPCV + PBO + DSR + Regime stability + WFCV + Holdout.

## Performance
- [[performance/v1_original]] — Pre-IC-gating baseline. Monolithic TSMOM signal (no horizon split). Static component weights. 321-week extended period. PBO 0.250, Sharpe 1.568. Used as benchmark for all subsequent configs.
- [[performance/v2_adaptive_ic]] — Book-level IC gating via Carver (2015) forecast combination. Monthly refit (21d), 63-day lagged Spearman IC. Components with IC ≤ 0.02 gated off. 8 new signals (2 per book). PBO improved 0.250 → 0.125 (best robustness to that point). Frozen in `configs/v2_adaptive_ic/`.
- [[performance/v3_horizon_ic]] — Active config. Level 1 (TSMOM horizon blend IC gating: 7d/14d/28d independently gated) + Level 5 (strategy-level adaptive vol target via aggregate portfolio IC). CPCV 1.405, PBO 0.125, MaxDD -16.0%. Decay slope structural FAIL (-0.354/yr). 321-week extended period.
- [[performance/v4_current]] — *(Populated from memory migration)*

## User
- [[user/feedback]] — *(Populated from memory migration)*
- [[user/profile]] — *(Migrated from memory system)*

