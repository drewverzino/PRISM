# AFML / de Prado Techniques on the Best ML Config — Results (2026-06-29)

**Scope:** the user asked to apply meta-labeling and other *Advances in Financial ML*
(López de Prado) techniques to the best daily pooled-ML config, "think outside the box,"
evaluate honestly. Best config (from E1/E2) = regime-augmented + per-fold IC-filtered
**ridge**, monetized through the production pipeline (cvx sizer, empirical cost model,
$25K, idle-cash overlay), nested walk-forward OOS. Deployable form = **books + orthogonal
ML diversifying blend** (the ML sleeve is ≈ books standalone but near-uncorrelated, ρ≈0.02).

**Discipline:** every result causal, per-fold, placebo-controlled where a selection/blend is
involved, honest CIs, no global tuning. NULL reported as NULL (Rule 8). Holdout untouched
(Rule 7). All numbers single-OOS-path with wide CIs unless noted — magnitudes are indicative,
the *mechanism* (and its placebo separation) is the trustworthy part.

## Reference (E1/E2, full OOS 1764d from 2021-08-28, $25K)

| | standalone net Sharpe | corr to books | books+ML 50/50 | inv-vol |
|---|--:|--:|--:|--:|
| books | 0.742 | — | — | — |
| **ML sleeve (ridge, regime, IC-filtered)** | **0.642** | 0.020 | **0.956** | **0.969** |
| noise placebo | −0.88 | 0.04 | 0.303 | −0.096 |

Model selection by blend (E2): ridge > gbt (0.407→0.848) > elastic-net (0.296→0.795). The
ridge blend is the only one whose bootstrap lower bound clears 0 ([0.094, 1.878]). corr≈0
robust to model. Elastic-net's L1 *hurt* — the signal is diffuse (see E5), so sparsity is wrong.

## AFML techniques tried

### Meta-labeling (Ch. 3 & 10) — E3 — WEAK, REAL, NOT ROBUST
Primary sets the per-asset cross-sectional side (sign of the demeaned forecast); a secondary
binary model predicts P(side correct) from confidence/regime/vol/dispersion; bet-size by that
probability. Meta layer fit by purged WF over the primary's OOS panel (window shifts to
2022-08; books 0.823, primary 0.896 on it).
- Meta signal is **real but thin**: AUC 0.540 (logit) / 0.549 (hgb) vs placebo 0.516.
- Placebo control works: shuffled-label `placebo/dprado` collapses to std 0.277, blend 0.839
  (<< primary 1.147) — random sizing destroys value, so sizing genuinely responds to the signal.
- But only **2 of 4** active cells improve the blend (hgb/dprado 1.29→1.34 best; logit/prob 1.18);
  2 worsen it (logit/dprado 1.01, hgb/prob 1.04). The standout is post-hoc selection from a
  config-sensitive grid with wide overlapping CIs → **not a robust win**. Did NOT claim the 1.34.

### Triple-barrier target (Ch. 3) — E4a — NULL (audit-verified)
Path-aware first-touch (vol-scaled barriers, demeaned) replacing the fixed-horizon vol_scaled
target; primary fixed. **Clean+fair re-run** (after audit fix C-1 embargo=max_h and M-1 √k barrier
scaling + wider barriers so the multi-day path has room): vol_scaled 0.654/0.960 beats every TB —
TB(flat,pt1,h5) 0.252/0.752, TB(flat,pt2,h5) 0.242/0.757, TB(sqrt,pt1,h5) 0.242/0.757,
TB(sqrt,pt1.5,h10) 0.385/0.800 (best TB but weaker AND less orthogonal, corr 0.086). Removing the
leak made TB slightly worse (the pre-fix NULL was conservative). Triple-barrier suits single-asset
trade-timing; collapsing each label to first-touch return discards info + adds barrier-choice noise
for a continuously-rebalanced cross-sectional book.

### Sample uniqueness / sequential bootstrap (Ch. 4) — E4b — SKIPPED (gated)
Uniqueness weighting only matters for overlapping labels and only helps a *competitive* target.
The triple-barrier target lost (E4a) and uniqueness is a strict no-op at the production h=1
(non-overlapping). `triple_barrier.average_uniqueness` is built + tested but not wired (no
sample_weight plumbing added to golden code).

### Dynamic / regime-conditional blend weighting (Ch. 10 bet sizing, applied to the blend) — E6 — NULL
Outside-the-box: learn *when to lean ML vs books* causally (rolling-Sharpe, regime-conditional
expanding-Sharpe), optimizing the deployable blend directly. **Decisive null for DYNAMIC:** learned
schemes (0.456–0.591 roll-sharpe, 0.490 regime-cond) fall **below even the random-weight placebo
(0.764)** and regime-shuffle placebo (0.679). Timing the allocation chases noise (de Prado's
two-stream overfit warning, confirmed). The **fixed** inverse-vol rule wins (1.107 > static 50/50
0.956). Deployable blend = fixed inv-vol (~1.1).

### MDA feature importance (Ch. 8) — E5 — DIAGNOSTIC
OOS rank-IC drop when each top-ICIR feature is shuffled in the test block (causal, purged WF).
- Signal is **diffuse**: regime_interaction dominates by sum (0.062 / 120 feats) but tiny mean
  (0.0005) — confirms why sparsity (elastic-net) hurt.
- Credible fold-consistent carriers (selected in all 5 folds) = **intraday microstructure +
  funding**: id_intraday_drawdown_xs (0.0125), id_intraday_drawdown_xs_x_p_trending (0.0066),
  id_avg_trade_size_xs_x_p_trending (0.0043); families `id` (mean 0.0021) and `funding` (0.0020)
  are the two highest. Validates the 5m intraday-lake + regime augmentation.
- `liq_*`/`rev_*` have negative aggregate importance (hypothesis for a future *theory-driven* prune,
  not acted on — pruning by this diagnostic would be selection bias).

### Already in production (Ch. 4/5/7/17/19)
Purged WF + embargo (Ch.7) ✓; frac-diff on MVRV/NUPL (Ch.5) ✓; microstructure features (Ch.19) ✓
in the pool (and the top MDA carriers!); CUSUM events (Ch.17) ✓ for rebalance gating. DSR/PBO
(Ch.11-15) retired per project policy.

## Verdict

The AFML toolkit did **not** move the result. Meta-labeling found a genuine but thin, non-robust
signal; triple-barrier and dynamic blending were null. This is consistent with every prior
measurement program: **the ceiling is the signal/data, not the technique.**

**Critical caveat from the per-fold decomposition (E8) — the pooled blend is NOT robust.** The
combined ≈1.1 pooled Sharpe is a *fair-weather* number: per the 5 expanding walk-forward folds the
blend is **positive in only 3/5**, and is *negative through the entire 2021-08→2023-08 bear/chop
stretch* (F1 −0.14, F2 −0.73) where books, sleeve, and blend all lose. The ML sleeve's 0.642 is
**largely one-fold-driven** (fold 4 = 2.22; folds 1-2 = −0.88, −0.72) — a Rule 3 red flag. The
pooled daily-bootstrap CI [0.22, 1.98] is misleading because it treats days as exchangeable and is
blind to this sub-period structure. The weakness is strategy-wide (the books fail 2021-2022 too),
not ML-specific, and is consistent with the prior 2026-H1 OOS concern.

**So: the books+ML blend does NOT clear the fold-consistency gate (Rule 7 #1). It is not
holdout-ready.** The diversification *mechanism* (ρ≈0.02) is real and placebo-confirmed; the
*magnitude and persistence* are not.

**E9 (BTC up/down conditional) sharpens and partly reverses the overlay story.** BTC-UP days (53%):
books 0.842 / sleeve 1.479 / blend 1.848. BTC-DOWN days (47%): books **0.608** / sleeve **−0.620** /
blend **−0.097**. The BOOKS are genuinely *all-weather* (positive in both regimes — not long-beta);
the ML SLEEVE is *fair-weather* (negative in BTC downtrends — momentum-crash behavior). So the ML
overlay **amplifies in up-markets but degrades the books in down-markets** (0.608→−0.097); the pooled
"blend > books" holds only because the sample was net up-trending (53/47). **The books alone are the
more robust artifact.** This gives an evidence-based case for the one untried lever: options/IV data
(skew, term structure, put/call) are downside-regime signals that directly target the sleeve's
down-market failure mode — the principled next step, requiring the user's go-ahead on API keys.

## E10 — crash-gating the sleeve (ground-up follow-up, the night's qualified-positive)

After E9 isolated the failure (the sleeve is fair-weather: a momentum crash in BTC downtrends), a
ground-up attack on *that specific failure*:
- **E10a (diagnostic):** a causal stress signal cleanly separates the sleeve's win/lose days (loses in
  negative-trend / low-breadth / high realized & implied vol). Surprise: the sleeve does *best* when its
  OWN vol is high → textbook own-vol scaling (Barroso-Santa-Clara) would backfire; the viable gate is
  market-state.
- **E10b (forecast-level gate, cost-modeled):** NO improvement — the v5 no-trade band swallows a zeroed
  forecast, so the book never flattens.
- **E10c (overlay-level gate, cost NOT modeled):** blend rose 1.11 → 1.33 / 1.24, bear drag flipped
  positive, beat the placebo — looked like a qualified yes. **But E10d refuted it.**
- **E10d (cost-realistic):** the gates WHIPSAW (~21/yr trend, ~11/yr soft — the 50d trend-sum oscillates
  around 0). Charging that flip cost: trend-gate blend @10bps 1.161 (+0.05 = noise), @25bps 0.977 (worse
  than ungated); soft @10bps 1.148, @25bps 1.013. **The E10c gain is a cost mirage** — it evaporates at
  realistic cost and goes negative at pessimistic, confirming the cost-modeled E10b null. The crash is
  predictable but not cheaply tradable.

Net of E10: **the ML overlay does not beat or robustly-improve the books net-of-cost.** The robust,
deployable artifact is the books alone (all-weather). This is the honest, final endpoint.

## Decision for the user
1. **Pursue options/IV data** to attack the sleeve's down-market fragility (evidence-justified by E9), or
2. **Ship the books alone** (the all-weather, robust artifact) and shelve the ML overlay, or
3. Keep the ML overlay only as an *up-regime-gated* amplifier (would require a causal regime gate —
   another experiment, and a risk of overfitting the gate to the observed bear period).

Recommendation: (1) or (2). Do NOT touch the holdout until a config is fold-consistent (it is not yet).

**UPDATED after E10d (the cost-realistic gate was run and FAILED):** the crash-gated overlay was the
decisive test and it did not survive cost — the gate whipsaws ~20×/yr and the flip cost erases the
gain (cost mirage). So path (4) is closed. The choice remains **(1) options/IV data** or **(2) ship the
books alone**. Recommendation now leans **(2)**: the books are the robust, all-weather, deployable
artifact, and every cost-honest attempt to make the ML beat them has failed. Pursue (1) only if you
want to keep investing in the ML thesis with genuinely new (downside-regime) information. Holdout
remains untouched — correctly, since nothing cleared the gate to justify spending it.

The MDA diagnostic is the most useful by-product: the edge is diffuse and carried by intraday
microstructure + funding under regime conditioning. The only lever likely to raise a data-limited
ceiling is **new information (options/IV)** — which needs API keys and the user's go-ahead — not
more modeling technique.

## Harness causality verdict (adversarial code review)

An adversarial lookahead/leakage audit (feature-dev:code-reviewer) of all four new modules
+ runners returned:

- **`meta_label.py`, `dynamic_blend.py`, `mda.py` — CLEAN** on causality (label alignment,
  as-of-t features, purged-WF train/test isolation, `.shift(1)` on every dynamic weight,
  permutation confined to the test block). Eval fairness of `exp_meta_label.py`,
  `exp_dynamic_blend.py`, `exp_mda.py` — CLEAN (same OOS window + identical EVAL_KW for ML
  and books). ⇒ **E3 (meta-labeling), E5 (MDA), E6 (dynamic-blend) conclusions are trustworthy.**
- **C-1 (CRITICAL, fixed):** `exp_target_variable.py` ran the triple-barrier targets with the
  default `embargo_days=2` while `max_h ∈ {3,5}`, so the last `max_h−2` train labels read
  forward returns into the test fold. This **inflates** TB (lets it peek), and TB still LOST —
  so the E4a NULL was conservative. Fixed: `embargo_days=max_h` per config; E4a re-run clean.
- **M-1 (MEDIUM, addressed):** the flat ±pt·σ barrier is de Prado's canonical form, but with
  pt=sl=1 a ~1σ daily move touches at k=1, collapsing TB to a noisy 1-day signal — so E4a
  hadn't given TB a *fair* multi-day test. Added `barrier_scale="sqrt"` (±pt·σ·√k) + a wider
  barrier grid; E4a re-run includes both flat and sqrt so the path can matter.
- **H-1 (HIGH, fixed latent):** `meta_oos` had no `embargo ≥ h` contract; the h=1 E3 run was
  already safe (embargo 2 ≥ 1) but a future h>2 call would reintroduce the C-1 leak class. Added
  an assert.

Net: only E4a needed correction, and the correction does not flip its NULL — see the clean
re-run numbers in the running-log doc. All other AFML conclusions stand on causally-clean code.

## New code (all additive; golden/shared code untouched this session)
- `src/signals/ml/daily_harness/meta_label.py` (+7 tests) — meta-labeling
- `src/signals/ml/daily_harness/triple_barrier.py` (+5 tests) — triple-barrier + uniqueness
- `src/signals/ml/daily_harness/dynamic_blend.py` (+5 tests) — causal dynamic blend weights
- `src/signals/ml/daily_harness/mda.py` (+1 test) — MDA permutation importance
- runners: `scripts/exp_meta_label.py`, `exp_target_variable.py`, `exp_dynamic_blend.py`, `exp_mda.py`
