# Autoresearch Session 6
**Type:** experiments  **Updated:** 2026-04-12  
**Tags:** #session #autoresearch #session6

## Summary
108 experiments run, 52 kept, 56 discarded. - **Branch:** autoresearch/20260404-2100

## IC Metrics at Session End

| Book | IC |
|------|----|
| TFL  | 0.052031 |
| TFS  | 0.000000 |
| CTL  | 0.099035 |
| CTS  | 0.043200 |
| Composite | 0.036047 |

## Experiments

### Kept (52)

| Description | Track | TFL IC | CTS IC |
|-------------|-------|--------|--------|
| TFS signal-agreement modulation: Tier3 Sharpe +0.015 (0.984->0.999), PBO 0.250 unchanged | 14 | 0.065774 | 0.097500 |
| Choppy exposure 0.70->0.80: CAGR +1.3pp, Calmar +0.081, portfolio_score +0.013, PBO 0.250 unchanged | 5 | 0.065774 | 0.097500 |
| CTL-4 L/S ratio extreme replaces VIX fear: CTL IC +0.003, avg_corr -0.027, composite +0.009 | 3 | 0.065774 | 0.097329 |
| TFL breadth confirmation scaling: TFL IC +0.004, avg_corr -0.003, composite +0.001 vs baseline | 1 | 0.069803 | 0.082922 |
| TFS mean-reversion autocorrelation scaling: TFS IC +0.0002, composite +0.00006 | 1 | 0.069803 | 0.082922 |
| CTL vol term structure inversion scaling: CTL IC +0.0001, composite +0.00002 | 8 | 0.069803 | 0.082922 |
| CTS activation gate 3/4->2/4: CTS IC +0.033, Sharpe +0.231, PBO 0.375->0.250, BREAKTHROUGH | 1 | 0.069803 | 0.115994 |
| [v4-s15-baseline] 3-book TF/CT/FC; CT IC=-0.118 REMOVE_CANDIDATE; cols tfl_ic=TF ctl_ic=CT cts_ic=FC tfs_ic=0 | 0 | -0.004900 | 0.023400 |
| [v4-s15-1] CT transition gating: mvrv_zscore (level*14d_pct_change>0) + funding_extreme (level*14d_diff>0) | 1 | -0.004900 | 0.023400 |
| [v4-s15-2] CT bug fix: recession_momentum sign fix (IC was -0.186 inverted) + fear_greed ablation (IC=-0.109; prior_weight 0.0) | 7 | -0.004900 | 0.023400 |
| [v4-s15-3] FC dead-weight ablation: funding_carry (IC=-0.036) + oi_carry_pressure (IC=-0.042) + cme_basis (IC=-0.053) → prior_weight 0.0 | 7 | -0.004920 | 0.042064 |
| [v4-s15-4] TF ablation: tsmom_63d prior_weight 2.0→0.0; 63d at 5d horizon creates mean-reversion drag (rolling IC +0.022 but full-period -0.005) | 7 | 0.002530 | 0.042064 |
| [v4-s16-1] TF ablation: oi_momentum (14d window too slow at 5d IC) + xsmom_21d (21d XS adds cross-book corr at 5d) → prior_weight 0.0 | 7 | 0.003293 | 0.042064 |
| [v4-s16-2] CT ablation: oi_exhaustion (90d OI pct-rank fires SHORT in bull markets; anti-predictive at 21d) → prior_weight 0.0 | 7 | 0.003293 | 0.042064 |
| [v4-s16-3] CT funding_extreme gate: 14d→21d momentum window (gate horizon aligned with IC horizon); rolling pct_pos 39.0→41.3% (crosses IC_RARELY_POSITIVE threshold) | 3 | 0.003293 | 0.042064 |
| [v4-s16-4] CT mvrv_zscore gate: 14d→21d momentum (gate horizon = IC horizon; same principle as S16-3) | 3 | 0.003293 | 0.042064 |
| [v4-s17-0] TF IC horizon 5d→14d (natural horizon; IC decay peaks at 14d +0.038 vs 5d +0.003); rolling mean +0.007→+0.023 at 14d horizon | 0 | 0.037572 | 0.042064 |
| [v4-s17-1] TF oi_momentum re-enabled (prior_weight 0.0->2.0); 14d OI window = 14d IC horizon (window-horizon alignment; ablation at 5d was correct) | 0 | 0.039591 | 0.042064 |
| [v4-s17-2] TF oi_momentum EWM smoothing (span=3); reduces HIGH_TURNOVER noise; smoothed signal has better IC | 0 | 0.041392 | 0.042064 |
| [v4-s17-4] TF btc_leadlag 3d EWM smoothing + oi_momentum clip +-5 (tighter data quality) | 0 | 0.042285 | 0.042064 |
| [v4-s17-5] CT dvol_fear normalization span 252->504 (2yr baseline matching mvrv_zscore; DVOL moves in multi-year vol cycles) | 0 | 0.042285 | 0.042064 |
| [v4-s17-6] CT funding_extreme normalization span 252->504 (2yr baseline); CT IC -0.004 but avg_corr -0.006, net composite gain | 0 | 0.042285 | 0.042064 |
| [v4-s17-7] FC vrp normalization span 252->504 (2yr baseline; VRP moves in vol cycles; reduces FC-CT corr) | 0 | 0.042285 | 0.042100 |
| CT mvrv_fd: fractionally-differenced MVRV (d=0.4) replaces raw MVRV in mvrv_zscore; stationary signal uses default span=252 (frac_diff preserves long-run memory while achieving stationarity) | 0 | 0.042285 | 0.042100 |
| FC VRP frac_diff (d=0.4): fractionally-differenced VRP achieves stationarity while preserving vol cycle memory; FC IC +0.042→+0.044; avg_corr reduced 0.106→0.103 | 0 | 0.042285 | 0.043967 |
| FC funding_momentum EWM smoothing (span=3) before 28d diff: smoother momentum panel reduces cross-book corr; FC IC +0.042→+0.044; avg_corr 0.103→0.101 | 0 | 0.042285 | 0.044415 |
| CT mvrv_zscore percentile rank (252d): stationary bounded [0,1] while preserving sustained-level signal; CT IC +0.073->+0.079; avg_corr 0.095->0.099 | 0 | 0.042285 | 0.044415 |
| TF vol_dispersion Parkinson vol window 21d->14d: horizon-matched window (TF IC=14d); avg_corr 0.099->0.098; composite +0.000271 | 0 | 0.042475 | 0.044415 |
| TF tsmom_21d EWM smoothing (span=3): smoothed return before standardization reduces single-day reversal noise; TF IC +0.042->+0.045; turnover 9.34->9.17 | 0 | 0.044899 | 0.044415 |
| TF oi_momentum EWM span 3->5: more smoothing of 14d OI pct_change reduces daily artifact noise; TF IC +0.045->+0.047; composite +0.000470 | 0 | 0.046594 | 0.044415 |
| TF oi_momentum EWM span 5->7: additional smoothing; TF IC +0.047->+0.048; composite +0.000320; turnover 9.17->9.16 | 0 | 0.047788 | 0.044415 |
| TF oi_momentum EWM span 7->10: TF IC +0.048->+0.049; composite +0.000164; turnover 9.16->9.14 | 0 | 0.048605 | 0.044415 |
| [v4-s18-38] CT funding_divergence EWM smooth (span=3) before xs_standardize: CT IC -0.0004; avg_corr 0.100->0.099; composite +0.000395; reduces daily cross-sectional rank reversal turnover | 0 | 0.048605 | 0.044415 |
| [v4-s18-42] FC funding_persistence EWM smooth (span=3) after rolling frac: FC IC -0.0006; avg_corr 0.099->0.097; composite +0.000221; binary sign-match fraction noisy before rolling; EWM smoothing reduces flickering | 0 | 0.048605 | 0.043862 |
| [v4-s18-46] FC VRP frac_diff clip at +-5: FC IC +0.0001; avg_corr 0.097->0.096; composite +0.000369; frac_diff extreme values during vol regime changes removed; VRP outliers do not carry proportional predictive info | 0 | 0.048605 | 0.043975 |
| [v4-s18-53] CT mvrv percentile rank 252d->126d: CT IC +0.079->+0.083; composite +0.000986; 6mo window matches 21d IC horizon better; 252d includes distant bear market lows that distort current cycle rank | 0 | 0.048605 | 0.043975 |
| [v4-s18-54] CT mvrv percentile rank 126d->84d: CT IC +0.083->+0.087; composite +0.000791; 3mo window even more responsive for 21d IC horizon; progressive window test 252->126->84 all improving | 0 | 0.048605 | 0.043975 |
| [v4-s18-57] CT funding_extreme 14d->7d avg: CT IC +0.087->+0.089; composite +0.001176; 7d avg captures acute funding extremes better for 21d contrarian IC; acute regime changes predict 21d recovery | 0 | 0.048605 | 0.043975 |
| [v4-s18-61] TF tsmom_21d EWM span 3->5: TF IC +0.049->+0.051; composite +0.000298; progressive smoothing continues to improve 21d momentum signal at 14d horizon | 0 | 0.051087 | 0.043975 |
| [v4-s18-64] FC funding_stability EWM (span=3) before 28d std: FC IC +0.044->+0.046; composite +0.000254; EWM pre-smoothing removes daily funding spikes that inflate std; measures trend stability not spike frequency | 0 | 0.051087 | 0.045552 |
| [v4-s18-65] FC funding_stability EWM span 3->5 before std: FC IC +0.046; composite +0.000079; marginal improvement; span=5 slightly more smoothing reduces daily funding artifacts in stability std computation | 0 | 0.051087 | 0.046301 |
| [v4-s18-66] FC funding_stability EWM span 5->7 before std: FC IC +0.046->+0.047; composite +0.000471; progressive smoothing: span=3(S18-64)->5(S18-65)->7(S18-66) all improving | 0 | 0.051087 | 0.046929 |
| [v4-s18-70] FC funding_momentum EWM (span=3) after 28d diff: FC IC -0.0006; avg_corr 0.100->0.099; composite +0.000136; double smoothing (before+after diff) reduces cross-book correlation | 0 | 0.051087 | 0.046369 |
| [v4-s18-71] CT recession_momentum VIX EWM smooth (span=3) before ts_standardize: CT IC +0.089->+0.090; avg_corr 0.099->0.099; composite +0.000540; sustained VIX stress predicts 21d recovery better than single-day spikes | 0 | 0.051087 | 0.046369 |
| [v4-s18-72] CT recession_momentum VIX EWM span 3->5: CT IC +0.090->+0.091; avg_corr 0.099->0.098; composite +0.000214; more smoothing reduces VIX spike cross-book correlation | 0 | 0.051087 | 0.046369 |
| [v4-s18-73] CT recession_momentum VIX EWM span 5->7: CT IC +0.091; avg_corr 0.098->0.098; composite +0.000169; progressive VIX smoothing 3->5->7 all improving | 0 | 0.051087 | 0.046369 |
| [v4-s18-74] CT recession_momentum VIX EWM span 7->10: avg_corr 0.098->0.098; composite +0.000092 vs S18-73; span=10 (half-life 7d) further reduces VIX cross-book corr | 0 | 0.051087 | 0.046369 |
| [v4-s18-77] CT recession_momentum DXY EWM (span=5) before 21d momentum: CT IC +0.088->+0.097 (+0.009); composite +0.003122 vs prev_best; PBO 0.250->0.125 IMPROVED | 0 | 0.051087 | 0.043200 |
| [v4-s18-79] CT DXY EWM span 5->7: CT IC +0.097->+0.099; composite +0.001139; PBO 0.125 STILL PASSING; avg_corr 0.096->0.095 | 0 | 0.051087 | 0.043200 |
| [v4-s18-85] TF oi_momentum pre-smooth raw OI (span=3) before pct_change: TF IC +0.051->+0.052; avg_corr 0.095->0.096; composite +0.000202; pre-smoothing prevents OI spike artifacts in pct_change | 0 | 0.052031 | 0.043200 |
| [10-asset-baseline] Universe expanded 5->10 assets (PHASE1_SYMBOLS); IS 2020-01-01 to 2025-01-04; 4/4 validation gates pass; this is the S21+ research starting point | 0 | 0.051043 | 0.043200 |
| [10-asset-baseline-corrected] No-Hurst baseline; Hurst=0.3 was net -0.001 composite; all S21 directions rejected; this is the true 10-asset starting point | 0 | 0.052031 | 0.043200 |

### Discarded (56)

| Description | Track | Rationale |
|-------------|-------|-----------|
| Forecast confidence conviction: Tier3 Sharpe 1.034 but PBO FAILED 0.375 — rolling median step is IS-adaptive | 14 | Using forecast magnitude relative to rolling median as conviction multiplier is  |
| TFL signal dampening (0.05 threshold): TFL IC -0.0009, small signal changes are informative for TFL | 9 | TFL fires 99.6pct of days; small daily changes carry genuine information at 7d h |
| CTL-4 L/S ratio replaces VIX: signal great (+0.009 composite) but CPCV -13.3pp from incomplete data coverage (starts Oct 2023) | 3 | CTL-4 L/S ratio replaces VIX: signal great (+0.009 composite) but CPCV -13.3pp f |
| TFS expand to SOL/LINK: TFS IC -0.018 (alts noisier), CPCV -6.7pp, portfolio_score -0.077 | 1 | TFS expand to SOL/LINK: TFS IC -0.018 (alts noisier), CPCV -6.7pp, portfolio_sco |
| F&G asymmetric gating CTL/CTS: CTL IC -0.003 (single-component fires dilute), net composite -0.004 | 2 | F&G asymmetric gating CTL/CTS: CTL IC -0.003 (single-component fires dilute), ne |
| CTL-4 DVOL VRP replaces VIX fear: CTL IC unchanged, avg_corr -0.005 but mean_ic -0.008, net composite -0.007 | 2 | CTL-4 DVOL VRP replaces VIX fear: CTL IC unchanged, avg_corr -0.005 but mean_ic  |
| CTS per-asset momentum context scaling: CTS IC -0.002, avg_corr +0.002 (momentum scaler creates TFL|CTS overlap) | 12 | CTS per-asset momentum context scaling: CTS IC -0.002, avg_corr +0.002 (momentum |
| TFL-3 OI acceleration replaces OI delta: TFL IC -0.002, second derivative noisier than first | 1 | TFL-3 OI acceleration replaces OI delta: TFL IC -0.002, second derivative noisie |
| CTL ETH/BTC relative value scaling: CTL IC +0.00007, avg_corr +0.00008, net -0.000006 | 11 | CTL ETH/BTC relative value scaling: CTL IC +0.00007, avg_corr +0.00008, net -0.0 |
| TFS 2/4 gate at 25%: TFS IC halved (noise), avg_corr +0.031 (persistent overlap with TFL) | 1 | TFS 2/4 gate at 25%: TFS IC halved (noise), avg_corr +0.031 (persistent overlap  |
| TFL OI-funding agreement scaling: TFL IC -0.0017, disagreement suppression costs more than agreement amplification | 12 | TFL OI-funding agreement scaling: TFL IC -0.0017, disagreement suppression costs |
| target_scale 0.50->0.40: Sharpe -0.013, strategy benefits from above-target vol | 4 | Extra leverage justified by signal edge |
| dd_full_exit -0.30->-0.20: NO EFFECT -- _pipeline.py doesn't use RiskManager | 10 | Eval pipeline has no risk layer; changes only visible in CLI backtest |
| CTL activation gate 2/4->1/4: CTL IC -0.0002, no signal-agreement modulation for CTL so false positives not protected | 1 | CTL activation gate 2/4->1/4: CTL IC -0.0002, no signal-agreement modulation for |
| CTS weighted-avg blend replaces min-of-components: CTS IC -0.009, min selects strongest conviction (better for contrarian short) | 1 | CTS weighted-avg blend replaces min-of-components: CTS IC -0.009, min selects st |
| CTL signal-agreement modulation: Sharpe -0.088, CTL contrarian fires SHOULD oppose consensus (that's the point) | 14 | Suppressing CTL when it opposes others removes its most valuable fires — contrar |
| TFS full ablation: IS Sharpe +0.033 but PBO FAILED 0.250->0.375 — TFS provides OOS diversification like CTS | 7 | TFS full ablation: IS Sharpe +0.033 but PBO FAILED 0.250->0.375 — TFS provides O |
| [v4-s17-9] TF tsmom_7d 3d EWM smoothing: composite -0.0003 below previous_best; EWM smoothing of 7d return z-scores reduces short-term signal without gain | 1 | [v4-s17-9] TF tsmom_7d 3d EWM smoothing: composite -0.0003 below previous_best;  |
| [v4-s17-10] TF xsmom_21d restore (0.0->1.0): TF IC -0.0024 (0.042->0.040); corr +0.002; composite -0.0016 vs prev_best; 21d XS still adds cross-book overlap at 14d horizon | 1 | [v4-s17-10] TF xsmom_21d restore (0.0->1.0): TF IC -0.0024 (0.042->0.040); corr  |
| [v4-s17-11] TF tsmom_63d restore (0.0->1.0): TF IC -0.011 (0.042->0.031); corr +0.006; composite -0.006 vs prev_best; 63d overlaps CT cycle signals at 14d horizon; ablation correct at both 5d and 14d | 1 | [v4-s17-11] TF tsmom_63d restore (0.0->1.0): TF IC -0.011 (0.042->0.031); corr + |
| [v4-s17-12] TF btc_leadlag window 7d->14d: TF IC +0.0003 but corr +0.005 (14d BTC overlaps CT cycle signals); composite -0.0015; 7d window correctly sized for short-term BTC lead-lag | 1 | [v4-s17-12] TF btc_leadlag window 7d->14d: TF IC +0.0003 but corr +0.005 (14d BT |
| [v4-s17-13] TF vol_dispersion sign: tsmom_7d->tsmom_21d; TF IC -0.002; corr +0.007; composite -0.003; 7d sign basis confirmed correct; duplicate of s17-3 | 1 | [v4-s17-13] TF vol_dispersion sign: tsmom_7d->tsmom_21d; TF IC -0.002; corr +0.0 |
| [v4-s17-14] CT liquidation_cascade 14d acceleration gate: CT IC -0.001; composite -0.0004 vs prev_best; liquidations already event-driven (spikes), gate over-filters valid cascades; test failure on sign convention | 3 | [v4-s17-14] CT liquidation_cascade 14d acceleration gate: CT IC -0.001; composit |
| CT mvrv_fd REVERTED: frac_diff removes sustained-level MVRV signal; test_high_mvrv_produces_negative_score FAILS (frac_diff of constant MVRV=0, so gate zeros out overvaluation signal) | 0 | frac_diff emphasizes transitions only; sustained-high-MVRV=8.0 becomes ~0 after  |
| [v4-s18-36] TF oi_momentum EWM span 10->14: TF IC 0.049; composite 0.027314 < prev_best 0.027358; span=10 is optimal; span=14 half-life ~10d begins to blur 14d IC horizon | 1 | [v4-s18-36] TF oi_momentum EWM span 10->14: TF IC 0.049; composite 0.027314 < pr |
| [v4-s18-37] TF btc_leadlag EWM span 3->7: TF IC +0.050 but avg_corr +0.004 (0.100->0.104); composite 0.026750 < prev_best; more smoothing increases cross-book overlap with CT cycle signals | 1 | [v4-s18-37] TF btc_leadlag EWM span 3->7: TF IC +0.050 but avg_corr +0.004 (0.10 |
| [v4-s18-39] CT funding_divergence EWM span 3->5: CT IC -0.0004 further; composite 0.027601 < prev_best 0.027753; span=3 is optimal for CT XS funding smoothing | 1 | [v4-s18-39] CT funding_divergence EWM span 3->5: CT IC -0.0004 further; composit |
| [v4-s18-40] FC relative_funding EWM smooth (span=3): FC IC -0.0002; avg_corr +0.003 (worse); composite 0.026556 < prev_best; carry panel does not benefit from pre-ranking smoothing (already a 14d average) | 1 | [v4-s18-40] FC relative_funding EWM smooth (span=3): FC IC -0.0002; avg_corr +0. |
| [v4-s18-41] FC funding_stability 28d->21d: TEST FAIL + FC IC -0.004; 21d std too noisy for carry stability signal; 28d window is optimal | 1 | [v4-s18-41] FC funding_stability 28d->21d: TEST FAIL + FC IC -0.004; 21d std too |
| [v4-s18-43] CT recession_momentum DXY level vs momentum: CT IC 0.079->0.021 (catastrophic collapse); DXY level z-score does not predict 21d crypto returns; momentum is correct specification | 1 | [v4-s18-43] CT recession_momentum DXY level vs momentum: CT IC 0.079->0.021 (cat |
| [v4-s18-44] FC funding_momentum diff 28d->21d: FC IC -0.001; composite 0.026589 < prev_best; 28d optimal even with EWM smoothing; shorter diff increases noise in carry regime detection | 1 | [v4-s18-44] FC funding_momentum diff 28d->21d: FC IC -0.001; composite 0.026589  |
| [v4-s18-45] CT liq_cascade EWM before rolling sum (span=2): CT IC -0.001; composite 0.027638 < prev_best; cascade relies on sharp spikes; pre-smoothing dilutes event signal before aggregation | 1 | [v4-s18-45] CT liq_cascade EWM before rolling sum (span=2): CT IC -0.001; compos |
| [v4-s18-47] FC VRP clip +-3 (tighter): FC IC -0.001; composite 0.028246 < prev_best 0.028343; +-5 is optimal clip; +-3 removes too much useful variation in VRP signal | 1 | [v4-s18-47] FC VRP clip +-3 (tighter): FC IC -0.001; composite 0.028246 < prev_b |
| [v4-s18-48] CT dvol_fear percentile clip (1%-99%): CT IC -0.0002; composite 0.028258 < prev_best; DVOL spikes ARE the fear signal; removing extreme values reduces predictive content | 1 | [v4-s18-48] CT dvol_fear percentile clip (1%-99%): CT IC -0.0002; composite 0.02 |
| [v4-s18-49] FC funding_persistence 21d->28d with EWM: FC IC -0.010 (collapse); 21d is correct window even with smoothing; 28d persistence blurs funding sign regime changes | 1 | [v4-s18-49] FC funding_persistence 21d->28d with EWM: FC IC -0.010 (collapse); 2 |
| [v4-s18-50] TF vol_dispersion EWM (span=3) before XS: TF IC +0.001 but avg_corr +0.001; composite 0.028220 < prev_best; smoothed vol_dispersion overlaps more with momentum signals cross-book | 1 | [v4-s18-50] TF vol_dispersion EWM (span=3) before XS: TF IC +0.001 but avg_corr  |
| [v4-s18-51] FC VRP Parkinson window 30d->21d: FC IC -0.002; composite 0.027668 < prev_best; 30d Parkinson matches DVOL 30d tenor; window-tenor alignment is correct | 1 | [v4-s18-51] FC VRP Parkinson window 30d->21d: FC IC -0.002; composite 0.027668 < |
| [v4-s18-52] CT funding_extreme ungated: CT IC 0.079->0.037; avg_corr 0.096->0.150 (catastrophic overlap with CT funding_divergence + FC relative_funding); gate is essential for orthogonality | 1 | [v4-s18-52] CT funding_extreme ungated: CT IC 0.079->0.037; avg_corr 0.096->0.15 |
| [v4-s18-55] CT mvrv percentile rank 84d->63d: CT IC flat (0.087); composite 0.029930 < prev_best 0.030120; 63d too reactive to recent MVRV fluctuations; 84d is optimal | 1 | [v4-s18-55] CT mvrv percentile rank 84d->63d: CT IC flat (0.087); composite 0.02 |
| [v4-s18-56] CT mvrv gate momentum 21d->14d: CT IC -0.002; composite 0.029287 < prev_best; 21d gate correctly aligns with CT IC horizon; 14d gate fires too early in cycle transitions | 1 | [v4-s18-56] CT mvrv gate momentum 21d->14d: CT IC -0.002; composite 0.029287 < p |
| [v4-s18-58] CT funding_extreme 7d->5d avg: CT IC +0.001 but avg_corr +0.001; composite 0.031172 < prev_best; 5d avg overlaps with TF short-term momentum; 7d is optimal window | 1 | [v4-s18-58] CT funding_extreme 7d->5d avg: CT IC +0.001 but avg_corr +0.001; com |
| [v4-s18-59] CT funding_divergence 14d->7d avg: CT IC -0.001; composite 0.030507 < prev_best; XS funding divergence needs 14d context for stable cross-sectional ranking; 7d too noisy for XS signal | 1 | [v4-s18-59] CT funding_divergence 14d->7d avg: CT IC -0.001; composite 0.030507  |
| [v4-s18-60] CT recession_momentum VIX span 252->126: CT IC -0.006; composite 0.029868 < prev_best; default span=252 optimal for VIX (confirmed both shorter 126 and longer 504 are worse) | 1 | [v4-s18-60] CT recession_momentum VIX span 252->126: CT IC -0.006; composite 0.0 |
| [v4-s18-62] TF tsmom_21d EWM span 5->7: TF IC +0.0006 but avg_corr +0.001; composite 0.031336 < prev_best; span=5 optimal for tsmom_21d | 1 | [v4-s18-62] TF tsmom_21d EWM span 5->7: TF IC +0.0006 but avg_corr +0.001; compo |
| [v4-s18-63] TF breadth 14d->7d window: TF IC -0.008; composite 0.028723 < prev_best; 14d breadth needs sufficient history for stable fraction calculation; 7d too volatile with 5-asset universe | 1 | [v4-s18-63] TF breadth 14d->7d window: TF IC -0.008; composite 0.028723 < prev_b |
| [v4-s18-67] FC funding_stability EWM span 7->10 before std: composite 0.032181 < prev_best 0.032398; span=7 is optimal for funding pre-smoothing | 1 | [v4-s18-67] FC funding_stability EWM span 7->10 before std: composite 0.032181 < |
| [v4-s18-68] TF btc_leadlag EWM span 3->2: TF IC -0.001; span=3 is optimal for BTC lead-lag smoothing | 1 | [v4-s18-68] TF btc_leadlag EWM span 3->2: TF IC -0.001; span=3 is optimal for BT |
| [v4-s18-69] CT mvrv threshold gate |z|>0.5: CT IC -0.0002; composite 0.032136 < prev_best; threshold removes useful near-zero MVRV signals; gate already filters effectively | 1 | [v4-s18-69] CT mvrv threshold gate |z|>0.5: CT IC -0.0002; composite 0.032136 <  |
| [v4-s18-75] DIAGNOSTIC REVERT: S18-57 (CT funding_extreme 7d avg) reverted — PBO regression 0.250->0.750; S18-64/65/66 (FC stability EWM) reverted — contributed +0.125 PBO; stable state: composite 0.031584 PBO=0.250 | 3 | PBO diagnostic: S18-57 (7d avg funding) is primary PBO culprit (+0.500); FC stab |
| [v4-s18-76] FC stability EWM span=3 only: PBO still 0.375 (fail); FC stability EWM of any span overfit IS; raw 28d std is correct for funding_stability | 1 | [v4-s18-76] FC stability EWM span=3 only: PBO still 0.375 (fail); FC stability E |
| [v4-s18-78] CT DXY EWM span 5->3: CT IC -0.003; composite 0.033403 < prev_best; span=5 is optimal for DXY smoothing | 1 | [v4-s18-78] CT DXY EWM span 5->3: CT IC -0.003; composite 0.033403 < prev_best;  |
| [v4-s18-80] CT DXY EWM span 7->10: SUSPICIOUS_IC: ct=0.1010 > 0.10 threshold; AUTO-DISCARD; span=7 is ceiling; further smoothing pushes CT IC above suspicious threshold | 1 | SUSPICIOUS_IC gate triggered; span=10 creates CT IC>0.10 which indicates overfit |
| [v4-s18-81] TF tsmom_7d EWM span=2: TF IC -0.001; composite 0.035135 < prev_best; tsmom_7d should stay raw (S17-9 confirmed) | 1 | [v4-s18-81] TF tsmom_7d EWM span=2: TF IC -0.001; composite 0.035135 < prev_best |
| [v4-s18-82] FC raw funding EWM (span=3) before 14d panel: FC IC -0.0005; composite 0.035133 < prev_best; smoothing funding before rolling mean degrades carry ranking signal | 1 | [v4-s18-82] FC raw funding EWM (span=3) before 14d panel: FC IC -0.0005; composi |
| [v4-s18-83] CT raw funding EWM before 14d panel: CT IC -0.001; composite 0.035644 < prev_best; pre-smoothing funding panel hurts funding_extreme gate (uses same funding variable) | 1 | [v4-s18-83] CT raw funding EWM before 14d panel: CT IC -0.001; composite 0.03564 |
| [v4-s18-84] FC funding_persistence ts_std span 252->126: FC IC -0.002; default span=252 correct for persistence cycles | 1 | [v4-s18-84] FC funding_persistence ts_std span 252->126: FC IC -0.002; default s |

## Morning Report (excerpt)

```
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
| 76 | 2 | single | discard | 0.032 | DVOL VRP 
```

## Cross-references
- [[experiments/signals/tfl]]
- [[experiments/signals/tfs]]
- [[experiments/signals/ctl]]
- [[experiments/signals/cts]]
- [[performance/v4_current]]