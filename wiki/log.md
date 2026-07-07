# PRISM Wiki Ingest Log

Append-only record of all ingest operations.

---

**2026-04-13 (session 33 — performance optimization + code deslop)** — Two-phase effort. Phase 1 (DRY/YAGNI cleanup): deleted v3 signal books (tfl/tfs/ctl/cts, 1,866 lines), analysis/ (17K LOC), configs/ (2.9K), absorption.py, dead autoresearch scripts. Extracted shared pipeline setup, moved imports to module level. 47,854 lines removed across 203 files. Test suite 1013→922 tests, runtime 169s→111s. Phase 2 (pipeline perf): IC weights 11.2s→2.6s (4.3×) via precomputed forward returns + numpy Spearman alignment. HMM regime 15.2s→8.8s (1.7×) via n_restarts_subsequent=2 + n_iter=500. Added DataStore.query_bulk(), FeatureStore.warmup_panels(), parallel book computation (ThreadPoolExecutor), parallel WFCV folds (ProcessPoolExecutor), PipelineTimer profiling. Pipeline total 46.6s→31.3s (1.49×). Golden test updated for HMM stochasticity (tolerance 0.02). Created wiki/architecture/performance_optimization.md.

**2026-04-13 (session 32 final — 18-asset universe + daily validation)** — Per-asset IC screening found 18-asset sweet spot (10 Phase 1 + 8 Phase 2: BCH, UNI, NEAR, RUNE, ICP, AAVE, FIL, INJ). IS Sharpe improved 1.04->1.24, PBO improved 0.750->0.375. Blanket 25-asset expansion was net negative (0.54). WFCV extended to 2025: 3/3 positive (mean 1.26), 2025 fold Sharpe +1.42 beats both BTC (-0.34) and SPY (+0.75). Daily CPCV + PBO added: 100% positive, PBO 0.375 (same as weekly). Bootstrap CI: weekly [0.50, 1.95], daily [0.41, 1.64] — both PASS. DEFAULT_SYMBOLS updated to 18 assets. Updated CLAUDE.md, memory, validation framework wiki.

**2026-04-13 (session 32 continued — alpha machine plan)** — Executed 3 of 5 priorities from the alpha machine plan. P5 (IC shrinkage): built infrastructure but ablation showed ANY shrinkage lambda > 0 destroys edge (Sharpe 1.04->0.24 at lambda=0.05). IC routing IS the edge. Default reverted to 0.0. P2 (macro signals): copper/gold ratio + credit spread wired into TF book at 0.05 weight — ablation showed neutral impact. P4.1 (daily CPCV): added periods_per_year param. Ablation script: scripts/s32_ablation.py. Key finding: the strategy's alpha comes from differentiated IC routing, not from signal smoothing. Next: P1 universe expansion (25 assets) for breadth.

**2026-04-13 (session 32 — walk-forward CV + IC leakage fix)** — Three-phase session. Phase 1: Implemented WFCV (3-fold expanding-window, full active mgmt metric suite + SPY B&H benchmark). Phase 2: WFCV per-fold IC refitting revealed that static `compute_book_ic_weights` was a lookahead oracle inflating IS Sharpe by 38% (1.68->1.04). Phase 3: Switched daily mode to `compute_rolling_book_ic_weights` (expanding window, monthly refit, causal). Honest numbers: IS Sharpe 1.04, CPCV mean 1.10, PBO 0.500 (worsened — leaked IC was masking instability). WFCV with causal pipeline: PASS (3/3 positive, mean 1.17, Sortino 1.54). Strategy characterized as risk-managed crypto allocation with genuine diversification (near-zero beta, positive alpha, strong bear protection) rather than standalone alpha machine. Fundamental Law ceiling: Sharpe ~1.48 at current IC/breadth. New infrastructure: walk_forward.py + 27 tests, ic_weights_override/blended_posterior_override on pipeline. Updated morning report, session wiki, validation framework wiki, CLAUDE.md, memory.

**2026-04-12 (session 31 — PBO cracking)** — 4-track PBO cracking session. Infrastructure: added `stop_loss_sigma` and `hhi_penalty_weight` kwargs to `run_v4_pipeline()` (both backward-compatible no-ops). Track 1: 16-experiment marginal RM sweep (Sweeps A-D over dd_full_exit, dd_floor, stop_loss_sigma, dd_exponent). Key finding: dd_floor completely inert (degenerate parameter); softening stop_loss_sigma from 3.0→4.0+ WORSENS PBO from 0.375→0.500. Track 2: FC ablation — FC not culprit (2-book PBO=0.375 identical to 3-book). Track 3: Per-book standalone CPCV — all 3 books independently PBO=0.375; CT weakest (std=0.986, 8/15 positive). Track 4: HHI sweep {0.0,0.1,0.2,0.3} — hhi=0.1 unchanged, hhi=0.2-0.3 worsen. Root cause: 2020-2021 bull sub-periods dominate IS CPCV rank; collapse OOS in 2022 bear. No portfolio-layer intervention can change which calendar sub-periods are 2020-2021. S32 recommendation: CT signal triage + BOCPD-partitioned CV. Combined_e2_bv26 remains v5 default. Created wiki/experiments/sessions/session_31_pbo_cracking.md + morning_report_s31.md.

**2026-04-12 (session dashboard)** — Built monitoring + dashboard layers. Monitoring: hourly health-check service with Discord alerts (7 alert types, 6hr cooldown dedup). Dashboard: FastAPI WebSocket + React frontend with live Coinbase prices, mark-to-market NAV, regime posteriors, risk status. Multi-timeframe charts (1M/1H/1D/1W) via NavSnapshotStore (background task persists MTM NAV every 60s). BTC + SPY buy-and-hold benchmark overlay on equity curve. Paper trading runner migrated from v3 4-book to v4 3-book (TF/CT/FC) with SCALAR_MATRIX + IC routing + BOCPD. Store schema extended with v4 columns. 29 new tests (16 monitoring + 13 dashboard). Created wiki/architecture/dashboard_monitoring.md.

**2026-04-07 (session 8)** — v4 Step 0 implementation complete. Created session_08.md, updated data_layer.md and index.md. 25-asset universe backfilled. 67 tests passing.

**2026-04-07 (session 10)** — v4 Steps 3+4 complete. TF book (tf.py, replaces tfl.py+tfs.py, 10 features, 2× long-side prior). CT book (ct.py, replaces ctl.py+cts.py, 10 features, 2× long-side prior). weighted_composite promoted to signal_processing.py. 45 new tests, 803 total passing. Created session_10.md.

**2026-04-07 (session 9)** — v4 Steps 1+2 complete. Step 1: signal_processing.py (ts_standardize/EWMA, xs_standardize, causal_butterworth_smooth) + ic_estimator.py (pooled panel Spearman IC). Step 2: FC book (9 features — funding_magnitude removed after orthogonality check r=-0.951 with funding_carry). 30 new tests. Full suite 759 passing. Created session_09.md.

**2026-04-08 (session 11)** — v4 Steps 5-7 complete. Step 5: bocpd.py (NIG conjugate prior, log-space streaming update, T_max=500, PI_STAR=0.80). Step 6: templates.py updated with SCALAR_MATRIX M (3x3, locked) and compute_regime_scalar(). Step 6A: adaptive_window.py (BOCPD MAP run-length -> W_t per book). Step 7: ic_weighting.py (James-Stein shrinkage within-book lam=0.30 and cross-book lam=0.20, floor delta=0.05, monthly refit). 48 new tests, 837 total passing. Created session_11.md.

**2026-04-08 (session 12)** — v4 Step 8 complete. combiner.py: compute_net_forecast_v4() (phi*ic_weight blending, BOCPD override, vectorized). blender.py: blend_v4() (returns p_trending/p_choppy/p_stress/exposure_scalar instead of derived book weights). 18 new tests, 855 total passing. Created session_12.md.

**2026-04-08 (session 13)** — v4 Steps 9+10 complete. Step 9: cli.py wired for run-book tf/ct/fc, backtest-v4, portfolio compare. Fixed bocpd_changepoint_prob bug in _run_pipeline(). Added _run_pipeline_v4(), _compute_backtest_metrics(), _handle_portfolio_compare(). Step 10: IS comparison -- v3 Sharpe=1.421 vs v4 Sharpe=0.329 over 321 weeks (expected: v4 is day-0 baseline with uniform IC weights, no autoresearch history). Created session_13.md.

**2026-04-07 22:13 UTC** — Ingested source='experiments'.

**2026-04-07 22:14 UTC** — Ingested source='analysis'.

**2026-04-07 22:14 UTC** — Ingested source='memory'.

**2026-04-07 22:14 UTC** — Ingested source='claude-md'.

**2026-04-07 22:17 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-07 22:17 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-07 22:17 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-07 22:17 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-07 22:17 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-07 22:17 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-07 22:17 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-07 22:17 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-07 22:17 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-07 22:17 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-07 22:17 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-07 22:21 UTC** — Ingested source='experiments'.

**2026-04-07 22:48 UTC** — Ingested source='all'.

**2026-04-07 22:52 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-07 22:52 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-07 22:52 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-07 22:52 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-07 22:52 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-07 22:52 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-07 22:52 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-07 22:52 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-07 22:52 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-07 22:52 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-07 22:52 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-07 22:54 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-07 22:54 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-07 22:54 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-07 22:54 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-07 22:54 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-07 22:54 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-07 22:54 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-07 22:54 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-07 22:54 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-07 22:54 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-07 22:54 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-07 23:37 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-07 23:37 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-07 23:37 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-07 23:37 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-07 23:37 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-07 23:37 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-07 23:37 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-07 23:37 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-07 23:37 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-07 23:37 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-07 23:37 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-08 00:47 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-08 00:47 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-08 00:47 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-08 00:47 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-08 00:47 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-08 00:47 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-08 00:47 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-08 00:47 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-08 00:47 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-08 00:47 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-08 00:47 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-08 01:03 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-08 01:03 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-08 01:03 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-08 01:03 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-08 01:03 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-08 01:03 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-08 01:03 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-08 01:03 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-08 01:03 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-08 01:03 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-08 01:03 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-08 01:11 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-08 01:11 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-08 01:11 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-08 01:11 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-08 01:11 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-08 01:11 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-08 01:11 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-08 01:11 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-08 01:11 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-08 01:11 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-08 01:11 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-08 01:36 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-08 01:36 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-08 01:36 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-08 01:36 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-08 01:36 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-08 01:36 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-08 01:36 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-08 01:36 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-08 01:36 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-08 01:36 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-08 01:36 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 16:33 UTC** — Ingested source='experiments'.

**2026-04-12 17:11 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 17:11 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 17:11 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 17:11 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 17:11 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 17:11 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 17:11 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 17:11 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 17:11 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 17:11 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 17:11 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 21:08 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 23:09 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 23:09 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 23:09 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 23:09 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 23:09 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 23:09 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 23:09 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 23:09 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 23:09 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 23:09 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 23:09 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 23:11 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 23:11 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 23:11 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 23:11 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 23:11 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 23:11 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 23:11 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 23:11 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 23:11 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 23:11 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 23:11 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 23:20 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 23:20 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 23:20 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 23:20 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 23:20 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 23:20 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 23:20 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 23:20 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 23:20 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 23:20 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 23:20 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 23:22 UTC** — Ingested source='experiments'.

**2026-04-12 23:30 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 23:30 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 23:30 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 23:30 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 23:30 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 23:30 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 23:30 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 23:30 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 23:30 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 23:30 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 23:30 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 23:49 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 23:49 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 23:49 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 23:49 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 23:49 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 23:49 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 23:49 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 23:49 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 23:49 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 23:49 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-12 23:49 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 00:17 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 00:17 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 00:17 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 00:17 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 00:17 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 00:17 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 00:17 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 00:17 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 00:17 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 00:17 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 00:17 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 00:19 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 00:19 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 00:19 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 00:19 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 00:19 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 00:19 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 00:19 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 00:19 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 00:19 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 00:19 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 00:19 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 00:37 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 00:37 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 00:37 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 00:37 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 00:37 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 00:37 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 00:37 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 00:37 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 00:37 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 00:37 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 00:37 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 01:37 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 01:37 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 01:37 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 01:37 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 01:37 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 01:37 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 01:37 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 01:37 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 01:37 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 01:37 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 01:37 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 01:39 UTC** — Ingested source='experiments'.

**2026-04-13 01:40 UTC** — Ingested source='experiments'.

**2026-04-13 01:54 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 01:54 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 01:54 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 01:54 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 01:54 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 01:54 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 01:54 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 01:54 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 01:54 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 01:54 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 01:54 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 01:58 UTC** — Ingested source='experiments'.

**2026-04-13 02:35 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 02:35 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 02:35 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 02:35 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 02:35 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 02:35 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 02:35 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 02:35 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 02:35 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 02:35 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 02:35 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 02:38 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 02:38 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 02:38 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 02:38 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 02:38 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 02:38 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 02:38 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 02:38 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 02:38 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 02:38 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 02:38 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 02:44 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 02:44 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 02:44 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 02:44 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 02:44 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 02:44 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 02:44 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 02:44 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 02:44 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 02:44 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 02:44 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 02:49 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 02:49 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 02:49 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 02:49 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 02:49 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 02:49 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 02:49 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 02:49 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 02:49 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 02:49 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 02:49 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 02:50 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 02:50 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 02:50 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 02:50 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 02:50 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 02:50 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 02:50 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 02:50 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 02:50 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 02:50 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 02:50 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 02:53 UTC** — Ingested source='experiments'.

**2026-04-13 11:17 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 11:17 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 11:17 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 11:17 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 11:17 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 11:17 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 11:17 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 11:17 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 11:17 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 11:17 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 11:17 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 11:18 UTC** — Ingested source='experiments'.

**2026-04-13 12:03 UTC** — Ingested source='experiments'.

**2026-04-13 22:18 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 22:18 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 22:18 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 22:18 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 22:18 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 22:18 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 22:18 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 22:18 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 22:18 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 22:18 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 22:18 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 22:21 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 22:21 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 22:21 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 22:21 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 22:21 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 22:21 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 22:21 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 22:21 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 22:21 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 22:21 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 22:21 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 22:25 UTC** — Ingested source='experiments'.

**2026-04-13 23:29 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 23:29 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 23:29 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 23:29 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 23:29 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 23:29 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 23:29 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 23:29 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 23:29 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 23:29 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 23:29 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 23:34 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 23:34 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 23:34 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 23:34 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 23:34 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 23:34 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 23:34 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 23:34 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 23:34 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 23:34 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-13 23:34 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 00:07 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 00:07 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 00:07 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 00:07 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 00:07 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 00:07 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 00:07 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 00:07 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 00:07 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 00:07 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 00:07 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 00:13 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 00:13 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 00:13 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 00:13 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 00:13 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 00:13 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 00:13 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 00:13 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 00:13 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 00:13 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 00:13 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 00:32 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 00:32 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 00:32 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 00:32 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 00:32 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 00:32 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 00:32 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 00:32 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 00:32 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 00:32 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 00:32 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 00:36 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 00:36 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 00:36 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 00:36 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 00:36 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 00:36 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 00:36 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 00:36 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 00:36 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 00:36 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 00:36 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 00:39 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 00:39 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 00:39 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 00:39 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 00:39 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 00:39 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 00:39 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 00:39 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 00:39 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 00:39 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 00:39 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 01:02 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 01:02 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 01:02 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 01:02 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 01:02 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 01:02 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 01:02 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 01:02 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 01:02 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 01:02 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 01:02 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 02:12 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 02:12 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 02:12 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 02:12 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 02:12 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 02:12 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 02:12 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 02:12 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 02:12 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 02:12 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 02:12 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 02:24 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 02:24 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 02:24 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 02:24 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 02:24 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 02:24 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 02:24 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 02:24 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 02:24 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 02:24 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 02:24 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 02:25 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 02:25 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 02:25 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 02:25 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 02:25 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 02:25 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 02:25 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 02:25 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 02:25 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 02:25 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 02:25 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 02:29 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 02:29 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 02:29 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 02:29 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 02:29 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 02:29 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 02:29 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 02:29 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 02:29 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 02:29 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 02:29 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-04-14 02:39 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-11 00:44 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-11 00:50 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-27 04:30 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-27 04:30 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-28 14:21 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-28 14:21 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-28 14:21 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-28 14:21 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-28 14:21 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-28 14:21 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-28 14:21 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-28 14:21 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-28 14:21 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-28 14:21 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-28 14:21 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-28 14:23 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-28 14:23 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-28 14:23 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-28 14:23 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-28 14:23 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-28 14:23 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-28 14:23 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-28 14:23 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-28 14:23 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-28 14:23 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-28 14:23 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-28 14:23 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-28 14:23 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-28 14:23 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-28 14:23 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-28 14:23 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-28 14:23 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-28 14:23 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-28 14:23 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-28 14:23 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-28 14:23 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-28 14:23 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-28 14:58 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-28 14:58 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-28 14:58 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-28 14:58 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-28 14:58 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-28 14:58 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-28 14:58 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-28 14:58 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-28 14:58 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-28 14:58 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-28 14:58 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-29 13:03 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-29 13:03 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-29 13:03 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-29 13:03 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-29 13:03 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-29 13:03 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-29 13:03 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-29 13:03 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-29 13:03 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-29 13:03 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-29 13:03 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-29 13:09 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-29 13:09 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-29 13:09 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-29 13:09 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-29 13:09 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-29 13:09 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-29 13:09 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-29 13:09 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-29 13:09 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-29 13:09 UTC** — Ingested source='analysis' module=paper_trading_forward.

**2026-06-29 13:09 UTC** — Ingested source='analysis' module=paper_trading_forward.
