# Factor-Neutral Pooled ML + Label-Overlap — Results & Verdict (2026-06-28)

Pre-registration: `docs/superpowers/specs/2026-06-28-factor-neutral-pooled-ml-design.md`
Gate: `scripts/wf_fullpool_uniqueness.py` — one pooled cross-sectional model, 292-feature
`build_feature_library`, monthly expanding refit, top-40 by train |corr|, L2 logistic,
injected as all-3-books, **$1M NAV, weekly rebalance, empirical cost**, gate 2022–2024.

## The ablation (net-of-cost weekly Sharpe)

| arm | gate 22–24 | 95% CI | demIC | matchIC | 2022 | 2023 | 2024 | 2025 | 2026 |
|----|----|----|----|----|----|----|----|----|----|
| **BOOKS** | **0.806** | | | | 0.911 | 0.734 | 0.738 | 0.724 | −0.144 |
| 0 baseline | 0.614 | [−0.40, 1.57] | +0.069 | +0.069 | 1.309 | 0.701 | −0.049 | 0.237 | 0.728 |
| 1 β+vol neutral | 0.951 | [−0.29, 2.18] | +0.002 | **−0.003** | −0.110 | **2.254** | 0.259 | 1.351 | −0.943 |
| 1b vol-only | −0.281 | [−1.47, 0.73] | +0.053 | +0.025 | −0.097 | −0.327 | −0.402 | 0.858 | −0.064 |
| 2 subsample | 0.619 | [−0.37, 1.60] | +0.069 | +0.069 | 1.098 | 0.645 | 0.242 | 0.273 | 0.726 |
| 3 both | 0.953 | [−0.29, 2.17] | +0.000 | −0.003 | −0.140 | 2.132 | 0.394 | 1.494 | −2.553 |

Falsifier (corr of signal with each factor, by year — neutralization works):
- baseline / subsample: `corr(sig, β) ≈ −0.5`, `corr(sig, vol) ≈ −0.3` → the diagnosed tilt is present.
- arm 1 & 3: both corrs `≈ 0.00` every year → tilt fully removed.
- arm 1b: β stays −0.33, vol → 0.00 → vol-only, as designed.

## Verdict: BOTH levers null. Ship the books.

**1. Pillar B (label overlap) — definitive null.** Disjoint phase-offset subsample ensemble
≡ overlapping fit: arm 2 = 0.619 vs baseline 0.614, IC identical (+0.069); arm 3 = arm 1.
The "more independent labels → better model" premise is empirically dead here. As
pre-registered, scalar overlap-handling is a no-op on a complete daily grid (marginal label
uniqueness = 1/h, uniform). Statistical *power of the strategy Sharpe* is set by calendar
span, not sampling frequency — this confirms it.

**2. Pillar A (β/vol-neutral) — no idiosyncratic alpha exists.** Neutralizing β+vol drives
**both** the demeaned IC (0.069→0.002) **and the matched IC** (against the neutral return
itself: **−0.003**) to zero. The matched IC is the fair test — and it says the neutralized
signal cannot predict neutral returns either. **The "signal" was the β/vol bet; remove it and
nothing remains.** This is the pre-registered "never idiosyncratic alpha" outcome, confirmed
without the yardstick caveat.

**3. The headline 0.951 > 0.806 is a noise mirage — do NOT trust it.**
- gross IC ≈ 0 on **both** yardsticks (no stock-selection skill);
- driven entirely by 2023 (+2.254) — 2022 = −0.110, 2024 = +0.259 (Rule 3 single-period flag);
- bootstrap CI [−0.29, 2.18] **includes zero** (indistinguishable from no edge / from baseline);
- out-of-gate it is *more* fragile, not less (2026: arm 1 −0.94, arm 3 −2.55 vs baseline +0.73).

**4. The cleanest rank-IC ≠ PnL demonstration yet.** Across arms, gross IC and net Sharpe move
in **opposite** directions: vol-only neutralization *keeps* IC (0.053) but turns Sharpe
*negative* (−0.281); β+vol neutralization *zeros* IC but lifts Sharpe (to noise). Net Sharpe
here is not measuring signal skill — it is residual factor exposure + single-year luck. This
is exactly the mechanism diagnosed in the learned-multibook session, now reproduced inside one
controlled ablation.

**5. The books win, stably.** 0.806 gate, positive every gate year (0.911 / 0.734 / 0.738).
Even the IC-preserving ML arms (baseline 0.614, subsample 0.619) lose to the books. The edge
is the books' regime-IC routing + winner-riding construction, which a pooled cross-sectional
model does not reproduce. Consistent with every prior ML session.

## Extension to 2025–2026 (SPENT holdout — descriptive, not a clean OOS gate; 2026 = partial H1)

| arm | gate 22–24 | full 22–26 | CI(full) | 25–26 | demIC | matchIC | mktβ | idioSharpe |
|----|----|----|----|----|----|----|----|----|
| BOOKS | 0.806 | 0.707 | [−0.29, 1.74] | 0.467 | | | +0.02 | +0.67 |
| 0 baseline | 0.614 | 0.553 | [−0.30, 1.34] | 0.404 | +0.069 | +0.069 | −0.08 | +0.49 |
| 1 β+vol neutral | 0.951 | **0.881** | [−0.11, 1.85] | 0.719 | +0.002 | −0.003 | −0.02 | +0.95 |
| 1b vol-only | −0.281 | −0.021 | [−0.97, 0.90] | 0.606 | +0.053 | +0.025 | −0.06 | −0.12 |
| 2 subsample | 0.619 | 0.561 | [−0.27, 1.33] | 0.416 | +0.069 | +0.069 | −0.08 | +0.48 |
| 3 both | 0.953 | 0.770 | [−0.25, 1.75] | 0.352 | +0.000 | −0.003 | −0.01 | +0.83 |

Falsifier holds in 2025/26 too (neutral arms corr→0.00; baseline corr(sig,β) deepens to −0.67 in 2025).

**Honest, self-correcting read of the full-period factor-neutral 0.881 (> books 0.707):**
- It is **NOT net-beta** — the market-beta regression gives β≈−0.02, factor-R²≈0.00, idioSharpe≈0.95.
  My earlier "hidden market exposure" guess is **tested and rejected**; my "just 2023 luck" framing was
  also wrong — the full window adds 2025 (+1.35), so it is two bull years, not one.
- It still has **zero cross-sectional rank-IC** (demeaned +0.002, matched −0.003), so the PnL is **not**
  explained by selection of raw cross-sectional returns. The likely (unconfirmed) source is the
  interaction of the vol-orthogonal signal with inverse-vol sizing and/or the pipeline's rolling-IC
  routing — a mechanism I have **not** pinned down.
- It is **not statistically significant**: CI(full) **[−0.11, 1.85] includes zero**, n≈230 weekly obs.
- It is **regime-fragile**: positive in up-years (2023/2024/2025), negative in down-years (2022, 2026 H1)
  at the annual aggregate despite ~0 daily market beta — behaves like a regime-conditional bet.

**Verdict on the extension:** an unexplained, statistically-insignificant, regime-fragile, market-neutral
point estimate. The inability to attribute it to *any* mechanism (not IC, not beta) after looking is a
reason for skepticism, not confidence — but it is intellectually dishonest to dismiss it as pure noise.
The disciplined position: it is **not a trustworthy edge** (insignificant + unexplained + fragile), and the
books (0.707 full, positive every gate year, idioSharpe 0.67) remain the stable choice. If pursued, the
honest next step is to *find the mechanism* (vol-adjusted-return prediction vs IC-routing adaptation vs
regime timing) before believing the number — not to trade it.

## What this closes / what's left

- CLOSED: "was a real signal drowned in 7× label overlap?" → no (Pillar B null).
- CLOSED: "is there idiosyncratic alpha hidden under the β/vol tilt?" → no (matched IC ≈ 0).
- LEFT (unchanged from prior sessions, low prior): (a) **sizing** — the IC≠PnL gap is a
  construction problem, not a signal problem; a vol-neutral / signal-proportional sizer is the
  only lever this experiment points to, but the signal has no IC to size, so expectations are
  low; (b) **new data** (options/IV — the ~78 unbuildable features). No model / feature /
  horizon / target / overlap lever beats the books net-of-cost.

## Experiment A — cvx MVO sizing on the current signals (h=7, standalone weekly bt)

`scripts/cvx_sizing_neutral.py`. Transparent Carver-inverse-vol vs cost-aware cvx MVO (turnover-
penalized, vol-constrained) vs cvx+regime, on identical alpha. **Empirical cost model** ($1M,
fee+spread+√-impact, eta=0.543) — charged in PnL, with its per-asset linear rate in the MVO
objective. (Standalone weekly bt — absolute levels differ from the daily pipeline; within-bt deltas
are the result.)

| alpha | carver | cvx | cvx+regime |
|----|----|----|----|
| books | +0.136 | +0.612 | **+0.801** |
| ML demeaned | −0.116 | −0.793 | −0.726 |
| ML factor-neutral | −1.089 | −0.722 | −0.791 |

- The ablation was **NOT** using cvx — it sized via the pipeline's Carver inverse-vol; cvx was never
  wired in.
- **Cost-aware cvx sizing is a real lever — but only for the books** (carver −0.29 → cvx+regime +0.81;
  turnover 1.33→0.37). cvx+regime ≈ the pipeline's book Sharpe, i.e. it *matches* the pipeline's
  implicit no-trade-band turnover control rather than beating it.
- **The pipeline's factor-neutral 0.881 does NOT reproduce** in a clean cost-explicit standalone bt:
  −0.67 (cvx) to −1.49 (carver), negative under every sizer. This resolves the earlier mystery — the
  0.881 was the pipeline's turnover-smoothing + regime-IC routing interacting with the signal, **not a
  tradeable signal edge.** cvx helps a thin signal (cuts turnover) but cannot make a zero-IC signal pay.

## Experiment B — train h=1, trade h=1 (daily), net-of-cost

`scripts/wf_h1_cvx.py`. The original "daily predictions" instinct, tested honestly. **Empirical cost
model** ($1M, eta=0.543).

| h=1 signal | gross IC | carver | cvx | cvx+regime | turn/day carver→cvx |
|----|----|----|----|----|----|
| h1 demeaned | +0.046 | −1.12 | −0.84 | −0.88 | 0.47 → 0.077 |
| h1 neutral | +0.012 | −2.58 | −1.16 | −0.99 | 0.98 → 0.238 |
| h7 traded daily | +0.032 | −0.87 | −0.91 | −0.88 | 0.42 → 0.080 |

- **h=1 gross IC is ~zero** (0.01–0.05): next-day return is almost all noise.
- **Naive daily trading is catastrophic** (Carver −0.9 to −2.6) — the cost wall.
- **Even the cost-aware MVO loses net-of-cost** (−0.84 to −1.16). Note vs the flat-cost run, where
  cvx looked ~flat (−0.07): the flat `DEFAULT_COST_BPS` *over*-charged the alts, which artificially
  suppressed cvx's turnover; the realistic empirical rate is lower for alts, so cvx trades a bit more —
  and since h=1 has no alpha, that trading just bleeds. The empirical model makes the verdict
  **stronger**: every sizer is net-of-cost negative.
- **Verdict: daily trading does not clear the cost wall**, on the advanced cost model. Confirms the
  opening pushback — finer trading buys no power and loses on cost.

## Experiment C — cost-aware triple-barrier target (daily timeframe)

`scripts/wf_triple_barrier.py`. Direct cross-sectional triple-barrier label on demeaned daily
returns: y=1 if the path hits `+max(k·σ_rel·√h, round_trip_cost)` before the opposite barrier or the
h-day vertical. Fed to the same pooled logistic + net-of-cost gate ($1M weekly). k=1.

| arm | gate 22–24 | full 22–26 | gross IC | turnover |
|----|----|----|----|----|
| BOOKS | 0.806 | 0.707 | | 0.559 |
| baseline (demeaned h7) | 0.614 | 0.553 | +0.069 | 0.683 |
| tb_h3 | −0.155 | 0.132 | +0.059 | 0.787 |
| tb_h5 | −0.037 | −0.026 | +0.059 | 0.715 |
| tb_h10 | 0.428 | 0.171 | +0.066 | 0.667 |
| tb_h5 neutral | −0.126 | −0.263 | +0.059 | 0.823 |

- **Every triple-barrier arm underperforms BOTH the simple demeaned baseline (0.614) and the books
  (0.806), net-of-cost.** Best is tb_h10 (0.428 gate, 0.171 full) — still well below baseline/books.
- **The label adds no cross-sectional information** — gross IC ≈ 0.059–0.066 vs baseline 0.069 (slightly
  *lower*), and **turnover is higher** (0.67–0.82 vs 0.68/0.56). It re-labels without adding edge and
  churns more. Consistent with the prior "triple-barrier-as-target reduces IC" result.
- **The cost-aware floor never binds** (smoke test: 0/42,642 cells). For crypto at daily/weekly
  horizons the vol-scaled barrier (k·σ·√h ≈ 5–16%) is 10–100× the round-trip cost (~0.1–0.6%), so
  "cost-aware barriers" reduce to plain vol-scaled triple-barrier — the version already shown null.
  **Cost-aware labeling is structurally inactive here because moves dwarf cost.**

## Experiment D — cvx MVO sizing IN the pipeline, head-to-head vs Carver

`scripts/cvx_pipeline_headtohead.py` + new optional `sizer="cvx"` flag on `run_v4_pipeline`
(`constructor.compute_target_weights_cvx`; default stays `"carver"`, golden test bit-exact, 17/17 +
6 new unit tests pass). REAL books, identical signals/regime/IC/cost machinery — only the sizing
block changes. Net-of-cost $1M weekly.

| sizer | gate 22–24 | full 22–26 | CI(full) | maxDD | turnover |
|----|----|----|----|----|----|
| **carver (default)** | **0.806** | **0.707** | [−0.29, 1.74] | **−0.287** | **0.559** |
| cvx | 0.513 | 0.569 | [−0.35, 1.43] | −0.388 | 0.954 |

- **cvx loses on every dimension inside the real pipeline:** gate −0.29, deeper drawdown, **70% more
  turnover**, worse CI lower bound, and erratic per-year (neg 2022/2023, +2.41 in 2026 vs Carver
  positive every gate year).
- **The standalone "tie" (Exp A) was apples-to-oranges** — it beat a *strawman* Carver without the
  pipeline's no-trade band. The pipeline's actual Carver+no-trade-band controls turnover *better* than
  cvx's explicit penalty.
- **Decision: keep Carver as the default; do NOT adopt cvx.** cvx remains available as an opt-in
  research flag. This is exactly why "make cvx the default" had to be tested in-pipeline before
  flipping — the standalone evidence would have made production worse.

## Experiment E — daily-decision cadence (Gârleanu-Pedersen "glide to aim") vs weekly

`scripts/cvx_cadence_test.py`. Does deciding DAILY on the SAME 7-day book signal add net-of-cost
Sharpe? Everything fixed (signal/regime/IC/empirical $1M cost/daily-mode MTM) — only cadence + sizer
vary. (Gotcha found + fixed: `enable_cusum_gating=False` hardcodes a 7-day rebalance, ignoring
`max_rebal_interval_days`; genuine daily = `enable_cusum_gating=True, max_rebal_interval_days=1`.)

| config | gate 22–24 | full 22–26 | maxDD | turn/yr |
|----|----|----|----|----|
| **prod weekly (cusum+14d)** | **0.806** | **0.707** | **−0.287** | **29.5** |
| weekly 7d (no cusum) | 0.486 | 0.281 | −0.317 | 32.3 |
| daily + cvx-glide | −0.054 | 0.091 | −0.671 | **137.4** |
| daily + cvx + band | −0.049 | 0.095 | −0.671 | 136.9 |
| daily Carver (no band) | 0.929 | 0.691 | −0.237 | 84.8 |

- **The framework's exact proposal (daily + cvx-glide) is the WORST config** — gate −0.05, drawdown
  −0.67, turnover **137/yr (5× weekly)**. The cvx "glide" does not glide; it chases a daily-drifting
  aim and *churns*. The GP dynamic-trading mechanism, tested directly, fails.
- **Naive daily Carver is gate-better (0.929) but a window artifact** — full-period 0.691 < weekly
  0.707, 3× turnover, worse 2026, fragile to cost/NAV. Not a robust win.
- **The cusum-gated weekly book is the efficient sweet spot** — captures ~all the full-period benefit
  of daily rebalancing (0.707 ≈ 0.691) at 1/3 the turnover and shallower drawdown. CUSUM event-timing
  already does what "decide daily" does, only on the days that matter.
- **Verdict: daily cadence does not robustly pay → it's cadence, not features → the 12-family mapping
  is moot.** Confirms the framework's own closing caution (daily-beats-weekly must clear a high bar; it
  didn't). Also re-confirmed: CUSUM gating is worth ~0.32 gate Sharpe (0.806 vs 0.486 fixed-7d).

## Caveats (Rule 4 honesty)

- $1M empirical cost ⇒ all Sharpes higher than the $10M figures in prior memory (books 0.806
  here vs 0.416 at $10M); the *relative* ML-vs-books comparison is the result, not the levels.
- n = 3 gate years (2022–2024) ⇒ wide CIs; per-year noise dominates. 2025/26 already spent.
- Costs at $1M are alt-light (impact ∝ size/ADV); a larger book reweights toward the books'
  favor (alts cost more), so $1M is the ML-friendly end of the range.
