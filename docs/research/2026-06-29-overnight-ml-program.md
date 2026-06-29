# Overnight ML Research Program — ground-up, first-principles (2026-06-29)

**Directive (user, going to bed):** work through the night, run the current IC-filter plan to
completion, then iterate ground-up to improve the daily pooled ML toward/beyond the books. Do not
stop; always try to improve. Ground-up order: **data → feature creation → feature selection →
model selection → model design/engineering → target variable → sizing/holding period.**

**Honest-research commitment (non-negotiable, overrides the user's "it will beat the book" prior):**
every result stays **causal, per-fold, placebo-controlled, honest CIs, no global selection**. Report
NULL as NULL. The bar that distinguishes real edge from overfit is not lowered by enthusiasm. (This
is why the 0.855 was killed and the 0.642 is trusted.)

**Standing authorization:** the user pre-approved continuous autonomous iteration, so I proceed
without per-experiment approval. New CODE still gets hermetic tests; every measurement keeps the
causal/placebo discipline. Heavy runs go to the background (serialize — one heavy pipeline run at a
time to avoid CPU contention); each completion re-invokes me to interpret + launch the next.

## State at start of program

- Branch: `claude/ml-pipeline-monetization-test`. Scale for signal: **$25K** (cvx + empirical).
- **Best so far: regime linear, IC-filtered, nested-WF = net Sharpe 0.642** (CI [−0.27,1.49],
  turnover 0.60, MaxDD −31%) vs **books 0.742** (CI [−0.12,1.64], turnover 0.99, MaxDD −47%).
  Within-noise, better risk profile. (Un-filtered was 0.264 → IC-filter was a +0.38 lift.)
- Overlay-on-filtered ML running (`byxqluu07`) — does the ~0.64 orthogonal ML blend > books 0.742?
- Harness (all causal/tested): `build_combined_feature_library` (374), `regime_features`
  (posterior+interactions), `nested_wf_oos(k_grid=...)` (per-fold (K,span) selection),
  `evaluate_via_pipeline`/`evaluate_books_baseline` (cvx+empirical), `run_overlay_test`,
  `feature_icir`. Targets: `demeaned_forward_return`, `vol_scaled_demeaned_forward_return`.

## Experiment queue (prioritized; will reorder as results inform)

Each experiment: hypothesis → (new code TDD'd if needed) → causal run → honest read (+ placebo
where a blend/selection is involved) → append result below → decide next.

1. **[in progress] Finish IC-filter plan:** overlay on filtered ML + results doc + final review.
2. **Diagnose the signal carriers** (cheap, high-info): dump the per-fold top-ICIR features — *what*
   is the signal? (families, horizons). Informs feature creation + selection.
3. **Feature selection depth:** finer K grid {10,25,50,100}; ICIR *stability* selection (features
   consistently high across folds); correlation-pruning of redundant high-IC features.
4. **Model selection:** elastic-net (L1+L2 → built-in sparse selection, complements IC-filter);
   per-fold ridge-alpha / gbt-depth tuning by inner CV; LightGBM if available.
5. **Target variable** (historically a big lever — vol-scaled >> demeaned): triple-barrier labels;
   sign/quantile classification; multi-horizon (h=3/5 with embargo); smoothed target.
6. **Model design:** linear+gbt ensemble/stack; richer regime conditioning.
7. **Sizing/holding:** turnover-budgeted cvx (cost-penalty knob); no-trade-band / holding-period
   sweep; the overlay/blend as the deployable form if it diversifies.
8. **Data layer:** coverage repair / drop chronically-NaN features (largely subsumed by IC-filter);
   NO new external data overnight (options/IV needs API/keys — flag for the user).

## Running log (append per experiment)

- E1 (IC-filter): regime linear 0.264 → **0.642** at $25K; inner CV chose K=50 in 3/5 folds (filter
  genuinely selected). gbt 0.561. Within noise of books 0.742, better turnover/drawdown. ✅ real lift.
- E1b (overlay on filtered ML): **books+ML blend 0.956 (50/50) / 0.969 (inv-vol) vs books 0.742**;
  corr 0.02; noise placebo 0.30/−0.10 (valid). ✅ DEPLOYABLE diversifying overlay (placebo-confirmed,
  not the prior mirage). Caveat: single path, wide CIs. → north star = max(ML standalone × orthogonality).
- E2 (`bpjwmhsp1`, DONE): model selection by blend, full OOS (1764d from 2021-08). **ridge wins
  every axis** — ML std 0.642 / blend 0.956/0.969 / blend CI [0.094,1.878] (only model whose blend
  lower bound clears 0). gbt 0.407→0.848. elastic_net 0.296→0.795 (L1 over-pruned; IC-filter already
  selects). corr≈0 robust to model. ✅ best config = regime + IC-filter + **ridge**.
- E3 (`bc7qpe7rc`, DONE): meta-labeling (AFML Ch.3/10) on the best config. Window shifts later
  (meta train burn-in → OOS from 2022-08; books 0.823, primary 0.896, primary blend 1.147/1.192 on
  THIS window). **Weak, real, NOT robust:** AUC 0.540 logit / 0.549 hgb > placebo 0.516 (genuine
  thin "is-primary-right" signal); placebo control works (placebo/dprado std 0.277, blend 0.839 <<
  primary — random sizing destroys value). BUT only 2/4 active cells improve the blend (hgb/dprado
  1.29→1.34 best, blend CI lower 0.250; logit/prob 1.18) while 2/4 worsen it (logit/dprado 1.01,
  hgb/prob 1.04). Best cell is post-hoc selection from a config-sensitive grid with wide overlapping
  CIs → ❌ not a robust win. Deployable claim stays the primary blend. (Honest per Rule 8 — did not
  claim the 1.34.) Possible cheap follow-up if revisited: confirm hgb/dprado under seed/fold
  perturbation before believing it.
- E4a (`bw08k21hn`, DONE): target variable — triple-barrier (AFML Ch.3) vs vol_scaled, full OOS
  (1764d from 2021-08). **Clean NULL:** vol_scaled 0.642/0.956 beats ALL triple-barrier configs —
  TB(1,1,h5) 0.288/0.776, TB(1.5,1.5,h5) 0.305/0.786, TB(1,1,h3) −0.021/0.631. Consistent across
  barrier widths/horizons. Mechanism: TB suits single-asset trade-timing (path-to-stop matters);
  collapsing each label to first-touch return discards info + adds barrier-choice noise vs the smooth
  vol-scaled fwd return for a continuously-rebalanced cross-sectional book. ❌ vol_scaled stays best.
  **E4b (sample uniqueness, Ch.4) SKIPPED per pre-stated gate** — uniqueness only helps a competitive
  target (TB lost) and is a no-op at the production h=1 (non-overlapping labels). Module built+tested
  (`triple_barrier.average_uniqueness`) but not wired (no sample_weight plumbing added to golden code).
- E4a CLEAN RE-RUN (`bak99o20j`, after audit fix C-1 embargo=max_h + M-1 sqrt barrier scaling +
  wider grid): NULL **confirmed and strengthened**. vol_scaled 0.654/0.960 still beats every TB —
  TB(flat,pt1,h5) 0.252/0.752, TB(flat,pt2,h5) 0.242/0.757, TB(sqrt,pt1,h5) 0.242/0.757,
  TB(sqrt,pt1.5,h10) 0.385/0.800 (best TB, but weaker AND less orthogonal: corr 0.086 vs 0.023).
  Removing the leak made TB slightly worse (as predicted — the original NULL was conservative). Even
  with fair multi-day barriers, triple-barrier loses. ✅ vol_scaled is the right target, audit-verified.
- E8 (`bmpn3vutu`, DONE): **per-fold/regime decomposition of the deployable blend — the night's most
  important finding, and it TEMPERS the headline.** Pooled blend 1.107 (CI [0.22,1.98]) but per fold
  (5 expanding WF windows): F1 2021-08→2022-08 books 0.36/sleeve −0.88/blend −0.14; F2 →2023-08
  −0.67/−0.72/−0.73; F3 →2024-07 1.40/0.22/1.28; F4 →2025-07 0.72/**2.22**/2.23; F5 →2026-06
  1.91/0.98/2.03. **Blend positive 3/5.** ❌ NOT fold-consistent: 2 folds negative (incl. the 2022
  bear/chop where books+sleeve+blend ALL lose); pooled is carried by 2023-2026. The ML sleeve's 0.642
  is largely ONE-FOLD-DRIVEN (F4=2.22) → Rule 3 red flag. Pooled daily-bootstrap CI is misleading
  (treats days exchangeable, blind to sub-period structure). Strategy-wide (books fail 2021-22 too),
  consistent with [[prism-vol-regime-phase1a]] 2026-H1 concern. **Corrected verdict: the blend does
  NOT clear Rule 7 gate #1 (positive+stable across folds) — fair-weather (2023-26), NOT holdout-ready.**
  Earlier "deployable result" framing was overstated; corrected here.
- E9 (`bobsp9v3v`, DONE): BTC up/down market-conditional diagnostic (no tuning). **Sharpens + partly
  REVERSES the overlay claim.** BTC UP (53%): books 0.842 / sleeve 1.479 / blend 1.848. BTC DOWN (47%):
  books **0.608** / sleeve **−0.620** / blend **−0.097**. ⇒ (1) the BOOKS are genuinely all-weather
  (positive both regimes — NOT just long-beta); (2) the ML SLEEVE is fair-weather (strong up, negative
  down — momentum-crash behavior, not beta); (3) the overlay is **not an unconditional improvement** —
  it AMPLIFIES in up-markets (0.842→1.848) but DEGRADES the books in down-markets (0.608→−0.097). Pooled
  blend>books exists only because 2021-26 was net up-trending (53/47); in a bear-dominated future the
  overlay would likely hurt. **Books alone are the more robust artifact.** Evidence-based implication:
  options/IV (skew/term-structure/put-call = downside-regime signals) are the principled candidate to
  fix the sleeve's specific down-market failure → justifies the new-data ask.

## E10 — crash-gating the momentum sleeve (ground-up attack on the E9 down-market failure)
- E10a (`bn3c9mlkv`): crash diagnostic. A causal stress signal DOES separate the sleeve's win/lose
  days — sleeve Sharpe by tercile: BTC-trend low −1.19/mid 1.63/high 1.43; breadth low −1.28; BTC
  realvol high −0.34; DVOL high −0.82. Losses concentrate in bear/high-vol states ⇒ a fix is possible.
  SURPRISE: sleeve does BEST when its OWN vol is high (high tercile 1.36) → textbook Barroso-Santa-Clara
  own-vol scaling would BACKFIRE; the viable gate is MARKET-STATE, not own-vol.
- E10b (`d0e3305`): forecast-level gate — NO blend improvement (1.107→1.04-1.10) and down-market still
  negative DESPITE gate off ~47% of days. Root cause: the v5 no-trade band (CUSUM/≤14d rebalance)
  swallows a zeroed forecast — the book doesn't flatten. (This run DOES model gate cost.)
- E10c (`cce9aec`): overlay-level gate (gate actually flattens the sleeve). **Best result of the night,
  qualified.** Blend: ungated 1.107 (down −0.11) → trend-gate 1.331 (down +0.337, CI lower 0.42) →
  soft-composite 1.238 (down +0.05, 4/5 folds). Placebo (random exposure cut) only 1.124 → the gate's
  TIMING beats mere exposure-reduction (real signal). Books all-weather (up 0.85/down 0.60).
  **Caveats (decisive):** (1) cost NOT modeled here — E10b (cost-modeled) showed no gain because the
  no-trade band blocks the gate; the deployable version must FORCE rebalance on gate flips (trend-gate
  flips rarely so cost is likely small, unproven). (2) Gate designed AFTER seeing this OOS (E9/E10a);
  hard trend-gate is partly circular (gates on the same BTC-trend var used for the up/down split); soft
  composite less so and still wins. (3) edge-over-placebo (~0.1-0.2) sits inside wide CIs — direction
  real + repeatable across 2 gate forms, magnitude not established. ⇒ QUALIFIED YES (cost-free) — but
  see E10d, which REFUTES it.
- E10d (`e426ee4`): cost-realistic overlay gate (charge the flip cost). **Refutes E10c — cost mirage.**
  SURPRISE: the gates whipsaw, NOT a handful of flips — trend-gate ~21.5 round-trips/yr, soft ~11.2/yr
  (the 50d trend-sum oscillates around 0 near crossings). Charging that: trend-gate blend @10bps 1.161
  (+0.05 vs ungated 1.107 = noise), @25bps 0.977 (WORSE); soft @10bps 1.148, @25bps 1.013 (WORSE). The
  E10c +0.22 evaporates at realistic cost and goes negative at pessimistic. Down-market gain also
  vanishes (whipsaw cost bites hardest in choppy/bear). ❌ Confirms the cost-modeled E10b null. The
  crash CAN be predicted (E10a) but CANNOT be cheaply traded — standing the sleeve in/out ~20x/yr costs
  more than it saves. NET: the ML cannot be made to beat/robustly-improve the books net-of-cost.

- E10e (`1b68bce`): crash signal INSIDE the cost-aware optimization layer (user's request — the RIGHT
  way). Added `crash_exposure_override` to pipeline daily mode (per-date exposure multiplier through the
  REAL cvx sizer + empirical cost + event-driven rebalance; bit-exact when None, 38 pipeline tests pass).
  Continuous calm multiplier [0.30,1] from the market-state composite, 4 placebo draws. **Definitive NULL
  — no timing skill:** crash-exposure blend 1.185 is BELOW the placebo-mean 1.204 (placebo range
  1.147-1.331) and inside it; the sleeve's down-market is UNCHANGED (−0.555 vs −0.545 ungated) — the
  crash it was built to fix is not fixed; placebo down-market (−0.226) even beats the real signal
  (−0.279). The entire 1.107→1.185 lift is "down-weight the sleeve," fully reproduced by random
  schedules. ❌ Even done correctly (cost-aware optimizer, real empirical cost, multi-placebo), crash
  TIMING adds nothing. Closes the crash-management thread conclusively (E10b/d/e all null by their
  honest cost/placebo controls; E10c was the cost-free mirage).


- E11 (`97cd541`): fixed a-priori REGIME blend (lean ML in trend, books in stress; reallocate ML->books
  not ->cash). **Nuanced — beats placebo but not the fixed blend.** regime blend 1.003 (up 1.67/dn +0.04,
  3/5) vs fixed inv-vol 1.107 (up 1.99/dn -0.34) vs placebo(regime-shuffle) 0.863. ✓ fixes the bear drag
  (-0.34->+0.04) and BEATS its placebo (regime timing is REAL here, unlike E6/E10) but ✗ LOWER overall
  Sharpe than naive inv-vol (down-weights ML 0.54 vs 0.65, sacrificing up-market alpha) and does NOT fix
  fold-consistency (still 3/5). Verdict: risk-BALANCING (even across regimes), not Sharpe-improving. For a
  PITCH it's the more defensible story (positive both regimes, placebo-validated, thesis-consistent) at
  ~0.1 Sharpe cost vs inv-vol. Do NOT tune the 0.75/0.5/0.25 schedule (OOS overfit).

- E12 (`826b954`): regime blend routed by the TARGETED crash composite (BTC-trend+breadth+realvol+DVOL)
  instead of the HMM posterior — definitive test of "better regime signal -> better blend". **Refutes
  the hypothesis.** composite-routed 0.919 (up 1.62/dn -0.11, 3/5) is WORSE than HMM-routed (E11 1.003)
  AND below fixed inv-vol (1.107); barely beats its placebo (0.870, ~0.05 margin). Better crash detector
  did NOT help; the smoother HMM timed it better. CORRECTION logged: the production HMM is fit on FIVE
  features (apmem_innovation, autocorr_lag5, xs_dispersion, funding_level, signed_breadth — already incl.
  breadth+funding), NOT the [return,vol,autocorr] of the old spec; + supports extra emissions
  (vol_of_vol/order_flow/cross_asset_corr/vix_stress) which the prior vol/regime program tested NULL.
  **Regime CLOSED: routing tested 3 ways (E6 adaptive / E11 HMM / E12 composite) + HMM enrichment (prior),
  all agree — regime routing buys robustness/balance not Sharpe; regime layer is NOT the bottleneck. The
  binding constraint is the up-market-sacrifice tradeoff, not regime-signal quality.**

## Terminal state (night complete) — FINAL after E10d/E10e
Exhaustive, cost-honest sweep of every principled lever — data, features (MDA), selection (IC-filter),
model (ridge), target (vol_scaled vs triple-barrier), sizing/blend (E6), AND the targeted momentum-crash
fix (E10). Verdict: **the ML does NOT beat or robustly-improve the books net-of-cost.** The sleeve has
real fair-weather alpha (BTC-up 1.46) but a momentum crash in bear (−0.62). The crash IS predictable
(E10a) but CANNOT be cheaply traded — a crash gate whipsaws ~20x/yr and its transaction cost erases the
benefit (E10d, confirming E10b). The ungated blend (~1.1 pooled) is fair-weather (E8/E9: 3/5 folds,
books carry the bear). **The robust, deployable artifact is the BOOKS ALONE** (all-weather: BTC-up 0.85
/ down 0.60, 4/5 folds). The ML overlay adds nothing that survives cost + fold + placebo + the bear.
**Only remaining lever to raise a data-limited ceiling = NEW INFORMATION (options/IV), which needs the
user.** Holdout UNTOUCHED (correctly — nothing cleared the gate to justify spending it). STOPPED here:
further OOS iteration would be overfitting (Rule 7/9), not progress.
- E6 (`b0nietxum`, DONE): dynamic causal books+ML blend weighting, full OOS (1764d). **Decisive NULL
  for DYNAMIC:** learned schemes underperform fixed AND lose to their own placebos — static inv-vol
  (fixed) 1.107, static 50/50 0.956, PLACEBO random-w 0.764, PLACEBO regime-shuf 0.679, roll-sharpe
  0.456–0.591, regime-cond 0.490. Timing the books-vs-ML allocation chases noise (de Prado's two-stream
  overfit warning, confirmed). ✅ Deployable blend = the FIXED inverse-vol rule (~1.1; causal rolling-63d
  inv-vol 1.107 > static 50/50 0.956). Dynamic/regime weighting adds nothing.
- E5 (`bhbqd2zkp`, DONE): MDA permutation importance (AFML Ch.8), signal-carrier diagnostic (top-50
  ICIR/fold, 5 folds, 1499 features). **Signal is DIFFUSE** — regime_interaction family dominates by
  sum (0.062 / 120 feats) but tiny per-feature mean (0.0005); mechanistically explains why elastic-net
  L1 HURT (E2) — no small set carries it, which is what the per-fold IC-filter (not sparsity) is for.
  **Credible fold-consistent carriers (selected in all 5 folds) = intraday microstructure + funding:**
  id_intraday_drawdown_xs (0.0125), id_intraday_drawdown_xs_x_p_trending (0.0066),
  id_avg_trade_size_xs_x_p_trending (0.0043); families `id` (mean 0.0021) and `funding` (mean 0.0020)
  are the two highest — validates the 5m-lake investment + regime augmentation. Caveat: most top-LINE
  feats have n_folds=1 (noisy/unstable — don't over-read). `liq_*`/`rev_*` families have NEGATIVE
  aggregate importance (shuffling helps) → hypothesis for a future targeted prune, NOT acted on
  (dropping families chosen by this same diagnostic = the selection bias Rule 9 warns against).

## AFML / de Prado queue (user-requested; try with the best config; evaluate by BLEND; stay causal)

Honesty notes baked in so these are AFML-correct, not cargo-cult:
- **E3 — Meta-labeling (Ch. 3):** primary = IC-filtered regime forecast (sets per-asset side);
  secondary BINARY model predicts P(side correct) from confidence/regime/vol/dispersion; **bet-size
  by P(correct)** → down-weight low-confidence bets → lift sleeve risk-adjusted return → lift blend.
  Nested-WF causal (primary on train → meta on train's primary preds → apply to test). Report sleeve
  + blend + placebo. (Prior AUC≈0.50 was an OLD config; retry on this one per the user.)
- **E4 — Triple-barrier target (Ch. 3) + sample uniqueness (Ch. 4):** vol-scaled PT/SL/time barriers
  → overlapping variable-horizon labels → uniqueness/sequential-bootstrap weighting becomes
  non-trivial (it's a no-op at h=1). The AFML-coherent target+sampling combo. Embargo ≥ max barrier.
- **E5 — MDA feature importance (Ch. 8):** purged permutation importance as a causal selector vs the
  ICIR filter; per-fold. Compare blend.
- **E6 — Bet sizing (Ch. 10) + dynamic regime-conditional blend weight (outside-the-box, on-target):**
  size by signal-strength CDF; learn (causally) WHEN to lean the ML sleeve vs the books → directly
  optimize the deployable blend. Placebo: random blend-weight schedule.
- **E7 — Bagging/ensemble with sequential bootstrap (Ch. 6) + stacking** books⊕ML via a causal combiner.
- Already covered: purged WF + embargo (Ch. 7) ✓; frac-diff on MVRV/NUPL (Ch. 5) ✓; microstructure
  features (Ch. 19) ✓ in pool; CUSUM events (Ch. 17) ✓ gating. DSR/PBO (Ch. 11-15) retired per policy.
- NO new external data overnight (options/IV needs keys — flag for user).
