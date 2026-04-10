# PRISM Wiki Index
This is the master catalog of all wiki pages. Updated automatically by `uv run python -m src wiki ingest`.
For raw experiment data see: `autoresearch/results.tsv` and `autoresearch/results_detail.jsonl`.
---
## Experiments

### Sessions
- [[experiments/sessions/session_01]] — 10 experiments run, 5 kept, 5 discarded. - 8 experiments run, 0 kept, 2 data-blocked (A.3 adaptive CUSUM, A.2 FGI no-op), 8 discarded
- [[experiments/sessions/session_02]] — 14 experiments run, 5 kept, 9 discarded. - **Branch:** autoresearch/20260404-0130
- [[experiments/sessions/session_03]] — 13 experiments run, 5 kept, 8 discarded. - **Branch:** autoresearch/20260404-1342
- [[experiments/sessions/session_04]] — 13 experiments run, 5 kept, 8 discarded. - **Branch:** autoresearch/20260404-1342
- [[experiments/sessions/session_05]] — 16 experiments run, 5 kept, 11 discarded. - **Branch:** autoresearch/20260404-1342
- [[experiments/sessions/session_06]] — 24 experiments run, 7 kept, 17 discarded. - **Branch:** autoresearch/20260404-2100
- [[experiments/sessions/session_07]] — 8 experiments run, 0 kept, 8 discarded. - 8 experiments run, 0 kept, 2 data-blocked (A.3 adaptive CUSUM, A.2 FGI no-op), 8 discarded
- [[experiments/sessions/session_08]] — v4 architecture implementation (Step 0 per `PRISM_v4_implementation_spec.md`). No experiments run —
- [[experiments/sessions/session_09]] — v4 architecture implementation continuation. Steps 1 and 2 of `PRISM_v4_implementation_spec.md`
- [[experiments/sessions/session_10]] — v4 architecture Steps 3 and 4 complete. TF (Trend Following) book replaces TFL+TFS.
- [[experiments/sessions/session_11]] — v4 Steps 5-7: BOCPD (bocpd.py), scalar matrix M (templates.py), adaptive IC window (adaptive_window.py), JS IC weighting (ic_weighting.py). 48 new tests, 837 passing.
- [[experiments/sessions/session_12]] — v4 Step 8: compute_net_forecast_v4() in combiner.py, blend_v4() in blender.py. phi*ic_weights blending. 18 new tests, 855 passing.
- [[experiments/sessions/session_13]] — v4 Steps 9+10: CLI wired (run-book/backtest-v4/compare), IS comparison run. v3 Sharpe=1.421 vs v4 Sharpe=0.329 (day-0 baseline, uniform IC weights, expected gap).
- [[experiments/sessions/session_14]] — Infrastructure: migrated all autoresearch harnesses from v3 4-book (TFL/TFS/CTL/CTS) to v4 3-book (TF/CT/FC). No experiments run. PARAM_BUDGET 15→25. 855 passing tests.
- [[experiments/sessions/session_15]] — First v4 research cycle. 4 kept experiments (S15-1 to S15-4). Composite -0.092 → -0.0003. All books positive IC for first time: TF=+0.003, CT=+0.057, FC=+0.042. avg_corr 0.194→0.114.
- [[experiments/sessions/session_16]] — Overnight autonomous research. 4 keeps (S16-1 to S16-4), 11 discards. Composite -0.0003 → +0.0079. All books above 40% rolling IC pct_pos for first time. CT: oi_exhaustion ablated + both gate windows 14d→21d. TF: oi_momentum+xsmom_21d ablated. Key learning: gate momentum horizon must match IC evaluation horizon.
- [[experiments/sessions/session_17]] — Overnight autonomous research. 7 keeps (S17-0 to S17-7), 16 discards. Composite +0.0079 → +0.0224. Largest single-session improvement in v4. Key wins: TF IC horizon 5d→14d correction (+0.011 composite), 2yr EWM baseline for cycle indicators (dvol_fear, funding_extreme, vrp). avg_corr 0.107→0.100. TF oi_momentum re-enabled + EWM smoothed. Phase 2: TF Track 1 exhausted — all 4 ablation-restores failed at 14d (xsmom_21d, tsmom_63d, btc_leadlag 14d, vol_dispersion sign).
- [[experiments/sessions/session_18]] — Overnight autonomous research. 25 keeps, 60+ discards. Composite +0.0224 → +0.0360 (+61%). Key wins: DXY EWM pre-smoothing (span=7) before 21d momentum breakthrough (+0.011 CT IC, PBO 0.375→0.125), VIX EWM (span=10), progressive oi_momentum EWM chain (pre+post smooth), tsmom_21d EWM, mvrv 84d percentile rank, FC VRP frac_diff + clip, funding_momentum double EWM. PBO gate CLEARED for first time (0.125 < 0.300). Sharpe 0.435→0.987, CPCV 100%. PBO diagnostic: funding_extreme 7d avg and FC stability EWM both cause PBO regression — both reverted.
- [[experiments/sessions/session_19]] — v2 addendum integration (manual). TF: 3 active multiplicative scalers (ADX, skewness, convexity) + 2 autoresearch stubs. CT: 3 new active signals (xs_reversal_7d, return_skewness_extreme, drawdown_convexity_extreme) + 1 stub (variance_ratio) + alt mvrv_zscore proxy. Portfolio: net exposure cap ±20%. Risk: per-position stop-loss (-3σ weekly vol). Validation: per-book CPCV gate. 870 tests passing.
- [[experiments/sessions/session_20]] — v2 addendum autoresearch triage. Catastrophic S19 regression diagnosed (0.036047→0.004094). All 3 CT v2 signals ablated; alt mvrv proxy reverted (≈tsmom_63d); only TF convexity_scaler survived. Final composite 0.036841 (+0.000794 vs S18). Key learning: log-price z-score ≈ tsmom_63d; Hurst estimation broken at 63d window; SUSPICIOUS_IC gate fired correctly on 2 candidates.
- [[experiments/sessions/session_21]] — 10-asset universe baseline + S21 ablations. Universe expanded 5→10 assets (PHASE1_SYMBOLS). 4/4 validation gates PASS (Sharpe=0.953, CPCV 15/15, PBO=0.250). All 3 planned S21 directions rejected: xs_reversal funding-gate (avg_corr +0.042), return_skewness BTC/ETH (SUSPICIOUS_IC), DFA Hurst coeff=0.3 (composite −0.001). Convexity scaler also ablated on 10-asset (composite −0.002). Net composite: 0.036047 (equivalent to S18 baseline on 10-asset).
- [[experiments/sessions/session_22]] — HMM feature redesign (infrastructure) + Tier 3 validation. 3 BTC-only features → 5 cross-sectional features. Hierarchical labeling (APMEM→stress, autocorr→trending/choppy). Sanity checks (occupancy). 4/4 gates PASS. **PBO 0.125** (halved from 0.250, matches S18 best). Sharpe +0.953→+0.995.
- [[experiments/sessions/session_23]] — Model-based signal stubs (infrastructure). TF: GARCH(1,1) standardized residual (weight=0.0). CT: Kalman local level deviation scaler (_KALMAN_COEFF=0.0). FC: Markov-switching carry regime probability (weight=0.0). Baseline preserved: composite 0.036047, 4/4 gates PASS. 897 tests passing (+23).

### Signals
- [[experiments/signals/tf]] — TF (Trend Following) book — v4 architecture. 7 active additive features + 1 stub (garch_std_residual, weight=0.0). All scalers ablated (ADX, skewness, convexity, autocorr, Hurst — all net negative on 10-asset universe). IC horizon 14d. Current IC: **+0.052** (10-asset baseline, S21–S23).
- [[experiments/signals/ct]] — CT (Contrarian) book — v4 architecture. 8 active features of 14 (all S19/S20 additions ablated). Kalman scaler stub inactive (_KALMAN_COEFF=0.0). IC horizon 21d. Current IC: **+0.099** (10-asset baseline, S21–S23).
- [[experiments/signals/fc]] — FC (Funding Carry) book — v4 architecture. 9 features (3 ABLATED; vrp span=504 + frac_diff d=0.4 + clip ±5; funding_momentum double EWM; funding_persistence EWM) + 1 stub (msm_carry_regime, weight=0.0). IC horizon 7d. Current IC: **+0.043** (S21–S23).
- [[experiments/signals/ctl]] — CTL book IC history across all autoresearch sessions. IC range over kept experiments: 0.0232 → 0.0249. 34 experiments specifically targeted this book. **Retired — merged into CT book in v4.**
- [[experiments/signals/cts]] — CTS book IC history across all autoresearch sessions. IC range over kept experiments: -0.0629 → 0.1160. 34 experiments specifically targeted this book. **Retired — merged into CT book in v4.**
- [[experiments/signals/tfl]] — TFL book IC history across all autoresearch sessions. IC range over kept experiments: 0.0672 → 0.0698. 21 experiments specifically targeted this book. **Retired — merged into TF book in v4.**
- [[experiments/signals/tfs]] — TFS book IC history across all autoresearch sessions. IC range over kept experiments: -0.0094 → 0.0486. 22 experiments specifically targeted this book. **Retired — merged into TF book in v4.**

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
- [[architecture/data_layer]] — v4 dual-venue universe: 10 Phase 1 assets (CFM) + 15 Phase 2 assets (Kraken Futures) = 25 total.
- [[architecture/portfolio_layer]] — Portfolio combination pipeline: net forecast → conviction → vol-targeting → Kelly sizing → Ledoit-Wolf correlation → granularity filter → drawdown scaling. Target vol 15% annualized. Realized vol ~12-13% due to CUSUM gating, DD scaling, and granularity compression.
- [[architecture/regime_layer]] — 3-state regime classifier combining a rule-based gate (ADX + vol ratio + breadth) with a 3-state diagonal Gaussian HMM. States: Trending (~21%), Choppy (~75%), Stress (~3%). Regime-conditional book weights are fixed templates derived from first principles — never optimized.
- [[architecture/signal_books]] — *(Populated from memory migration)*
- [[architecture/validation_framework]] — Five-gate validation framework: CPCV → PBO → DSR → Regime stability → Holdout. All gates currently PASS except performance decay (structural, period-concentration driven). Holdout has been touched exactly once.

## Performance
- [[performance/v1_original]] — Pre-IC-gating baseline. Monolithic TSMOM signal (no horizon split). Static component weights. 321-week extended period. PBO 0.250, Sharpe 1.568. Used as benchmark for all subsequent configs.
- [[performance/v2_adaptive_ic]] — Book-level IC gating via Carver (2015) forecast combination. Monthly refit (21d), 63-day lagged Spearman IC. Components with IC ≤ 0.02 gated off. 8 new signals (2 per book). PBO improved 0.250 → 0.125 (best robustness to that point). Frozen in `configs/v2_adaptive_ic/`.
- [[performance/v3_horizon_ic]] — Active config. Level 1 (TSMOM horizon blend IC gating: 7d/14d/28d independently gated) + Level 5 (strategy-level adaptive vol target via aggregate portfolio IC). CPCV 1.405, PBO 0.125, MaxDD -16.0%. Decay slope structural FAIL (-0.354/yr). 321-week extended period.
- [[performance/v4_current]] — *(Populated from memory migration)*

## User
- [[user/feedback]] — *(Populated from memory migration)*
- [[user/profile]] — *(Migrated from memory system)*

