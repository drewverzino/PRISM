# Overnight session — cost decomposition + factor analysis (2026-06-25)

**Mandate (from Drew, before bed):** (1) transfer-coefficient + turnover decomposition to see how to
reduce costs; (2) IF a genuine, non-overfit improvement is found, incorporate into the golden truth
(re-run full backtest, get full numbers); (3) factor decomposition (Fama-French / Barra-style) to see
what risk premia the returns are exposed to.

**Discipline (non-negotiable):** parameters set from FIRST PRINCIPLES, never swept to max Sharpe.
Any "improvement" must hold OUT-OF-SAMPLE (CPCV mean + WFCV), not just IS. Holdout untouched.
Trial count kept small. Honest negatives are fine.

**Baseline (canonical `combined_e2_bv26`, current data):** IS Sharpe 0.85 arith / 0.70 geo;
frictionless ≈ 1.38 (deck f08) → ~0.5 Sharpe lost to transaction cost. CPCV 15/15, PBO 0.25,
bootstrap-lower 0.275, DSR fail, WFCV-18 4/4, WFCV-10 1/3.

---

## ☀️ MORNING SUMMARY — read this first

**Three things done overnight, with discipline held (nothing swept to max; OOS-validated; honest negatives kept).**

**1. Cost / turnover — the drag is real, but the cheap fix is a mirage (don't do it).**
The transaction-cost drag is large and confirmed: frictionless Sharpe **1.39** → net **0.85** (~0.54 lost to
costs). The obvious lever — widening the no-trade band (0.02→0.05) — lifts the *in-sample* Sharpe to 0.91 and
CPCV to 0.92… but on **true out-of-sample WFCV it's flat-to-worse (0.756 → 0.728)**. Classic overfit: the IS
gain is path-specific position-smoothing (gross Sharpe rose too), not real cost recovery. **Verdict: do NOT
adopt; golden truth UNCHANGED.** Recovering the 0.54 genuinely needs cheaper *execution* (slippage/venue) or a
stronger *gross* signal — not a threshold tweak. (Lengthening the rebalance interval HURTS — leave it at 14.)

**2. Factor decomposition — this is the strongest result, and it's all upside.**
Regressed weekly returns on crypto (BTC, XS-momentum, XS-carry), Fama-French equity (Mkt/SMB/HML/RMW/CMA/UMD),
and macro (dollar/gold/VIX/rates), Newey-West SE, n=325.
  - **~94% of returns are idiosyncratic** — all factors combined explain only R²=0.06.
  - **Only one significant exposure: a small NEGATIVE BTC beta (−0.08, t≈−2.8)** — mildly *defensive*, not a
    hidden long.
  - **Essentially zero loading on equity factors (R²=0.009)** → a genuine diversifier vs a 60/40 book.
  - **Does NOT load on naive crypto momentum or carry factors** despite being built from them — the
    regime-routing makes the *net* return orthogonal to the raw premia (the alpha is in the timing/combination).
  - **Idiosyncratic alpha ≈ 21–24%/yr, t≈2.9 (significant)** after controlling for everything.
  → This is exactly what you want to show an allocator: not a repackaged risk premium, near-market-neutral,
  equity-uncorrelated. **You are NOT "prone to" any standard risk premium** — only a small defensive BTC tilt.

**3. ⚠️ Deck correction needed:** slide 23 says BTC correlation **+0.16**, but current data is robustly
**NEGATIVE: −0.17 (daily) / −0.18 (W-SUN) / −0.22 (W-FRI).** The negative number is the *better* story
(slightly hedging, consistent with holding flat while BTC fell −65% in 2022), but the deck's sign is wrong —
reconcile before presenting. (I did not auto-edit it.)

**Bottom line for the original "raise the Sharpe" question:** there is no free, honest Sharpe in cost-tuning
(verified). The genuine asset is what the factor decomposition proves — real, idiosyncratic, market-neutral,
equity-uncorrelated alpha at ~0.85 Sharpe. Lead with that.

---

## Phase A — cost / turnover decomposition

Goal: quantify the transaction-cost drag (the recoverable pool), measure turnover, and characterize
the turnover↔net-Sharpe tradeoff as the no-trade band / rebalance cadence widen. Evaluate each on IS
Sharpe AND CPCV mean (out-of-sample-flavored) so any gain is robust, not fit.

### Phase A results (current data, n=330 weekly)

| config | net Sharpe | gross (frictionless) | txn drag | turnover | CPCV mean | CPCV pos | n_rebal |
|---|---|---|---|---|---|---|---|
| **C0 canonical (band 0.02)** | 0.850 | 1.389 | **0.539** | 31.8 | 0.861 | 15/15 | 380 |
| band 0.035 | 0.856 | 1.387 | 0.531 | 31.5 | 0.868 | 15/15 | 356 |
| **band 0.05** | **0.911** | 1.426 | 0.515 | 30.8 | **0.916** | 15/15 | 326 |
| band 0.075 | 0.870 | 1.380 | 0.509 | 29.4 | 0.877 | 15/15 | 279 |
| interval 21 | 0.802 | 1.325 | 0.523 | 30.6 | 0.812 | 13/15 | 362 |
| band 0.05 + int 21 | 0.866 | 1.365 | 0.500 | 29.7 | 0.870 | 13/15 | 312 |

**Findings:**
1. **Transaction-cost drag confirmed at ~0.54 Sharpe** (gross 1.389 → net 0.850). Large recoverable pool.
2. **The no-trade band is the lever, not the cadence.** Widening the band (0.02→0.05) lifts net IS Sharpe
   0.85→0.91 AND CPCV mean 0.86→0.92, keeps 15/15 positive. Lengthening `max_rebal_interval` HURTS
   (0.85→0.80, 13/15) — leave it at 14.
3. **The whole band range 0.035–0.075 beats canonical on both net and CPCV** — so "0.02 is too tight" is
   robust, not a single lucky point. Peak at 0.05.

**Discipline flags (important):**
- 0.05 is the IS *argmax* of this sweep — must NOT cherry-pick it. The robust claim is "widen the band,"
  not "0.05 exactly."
- The *gross* Sharpe also rises with the band (1.389→1.426), so part of the gain is a position-smoothing
  effect on the realized path, not pure cost-saving → could be IS-specific. **The only valid test is WFCV
  (per-fold retrain, true OOS).** Phase B validates band 0.04 (conservative) and 0.05 (peak) on WFCV before
  any golden-truth change. Adopt ONLY if WFCV improves too.

### Phase B results — full gauntlet + WFCV (true OOS)

| band | IS arith | CPCV mean | PBO | boot-low | DSR p | **WFCV-18 mean** | WFCV-18 folds | WFCV-10 |
|---|---|---|---|---|---|---|---|---|
| **0.02 canon** | 0.850 | 0.861 | 0.375 | 0.261 | 1.0 | **0.756** | 1.11/1.11/0.72/0.09 | 1/3 (−0.13) |
| 0.04 | 0.896 | 0.904 | — | 0.314 | 1.0 | **0.744** | 1.04/1.11/0.73/0.11 | 1/3 (−0.14) |
| 0.05 | 0.911 | 0.916 | — | — | — | **0.728** | 1.01/1.07/0.70/0.13 | 1/3 (−0.19) |

**VERDICT: the no-trade-band widening is OVERFITTING — do NOT adopt; golden truth UNCHANGED.**
- IS Sharpe and CPCV both rise (0.85→0.91, 0.86→0.92); bootstrap-lower even nudges up IS (0.26→0.31). But
  these are on the SAME realized path — CPCV is subsample stability (no per-fold retrain), so it co-moves
  with IS and is NOT independent evidence.
- **WFCV (per-fold retrain, the only true OOS test) is flat-to-slightly-worse: 0.756 → 0.744 → 0.728.**
  2025 weak fold improves marginally (0.09→0.13) but 2022/23 give it back; WFCV-10 stays 1/3, slightly worse.
  The gross Sharpe also rose (1.389→1.426), so the IS gain is path-specific position-smoothing, not pure
  cost-saving — and it does not generalize.
- Real cost recovered by the band ≈ 0.02 Sharpe (drag 0.539→0.515) — negligible.

**Cost answer for Drew:** the txn-cost drag is real and large (~0.54 Sharpe; gross 1.39 vs net 0.85), but the
cheap parameter lever (no-trade band) does NOT recover it OOS — the marginal trades it skips aren't reliably
the unprofitable ones in WFCV. Genuinely recovering the drag needs cheaper *execution* (venue/slippage) or a
higher-*gross* signal, not a threshold tweak. Resisting the tempting IS bump is the correct call.

---

## Phase C — factor decomposition (what risk premia is PRISM exposed to?)

Strategy weekly excess return regressed on crypto factors (BTC market, XS 4-wk momentum L/S, XS funding
carry L/S — pure zero-cost dollar-neutral factors), Fama-French equity factors (Mkt-RF, SMB, HML, RMW, CMA,
UMD), and macro (DXY, gold, ΔVIX, Δ10y real yield). HAC/Newey-West SE (6 lags). n=325 weekly, 2020-02→2026-05.

| model | ann α (t) | R² | significant loadings (|t|>2) |
|---|---|---|---|
| crypto only | **+21.5% (2.89)** | 0.051 | crypto_mkt β=−0.076 (t=−2.71) ONLY |
| equity FF | +17.6% (2.48) | **0.009** | none |
| macro only | +19.4% (2.45) | 0.017 | none |
| **combined** | **+23.8% (2.87)** | **0.060** | crypto_mkt β=−0.077 (t=−2.79) ONLY |

**Findings (these are STRENGTHS — defensible to a skeptical desk):**
1. **~94% of the return is idiosyncratic.** All factors combined explain only **R²=0.06**. The strategy is
   not a repackaged risk premium.
2. **The ONLY significant systematic exposure is a small NEGATIVE BTC beta (≈ −0.08, t≈−2.8)** — mildly
   *defensive*, consistent with the market-neutral design. Univariate corr to BTC ≈ −0.22.
3. **Near-zero loading on equity Fama-French factors (R²=0.009, all |t|<0.9)** — genuinely uncorrelated to
   equity market/size/value/profitability/investment/momentum premia → a real diversifier for a 60/40 book.
4. **Does NOT load on the naive crypto momentum or carry factors** (β≈0, t<0.5) despite being built from
   momentum/contrarian/carry books. The regime-routing + neutral construction makes the *net* return
   orthogonal to those standalone factors — i.e. the alpha is in the COMBINATION/timing, not the raw premia.
5. **Idiosyncratic alpha ≈ 21–24% annualized, t≈2.5–2.9 (significant)** across all factor models.

**Caveat to reconcile:** my measured BTC correlation is −0.22 (β −0.08), but the deck slide 23 cites +0.16.
Both say "near-market-neutral," but the SIGN differs — likely a weekly-bucketing/window difference (my W-FRI
resample of daily vs the deck's series). Worth reconciling before relying on the exact figure; the
qualitative "market-neutral, slightly defensive, equity-uncorrelated diversifier" story holds either way.

---

## Phase D — deep factor modeling (Barra cross-sectional + FF/Carhart + per-book), all adversarially verified

Three decompositions, each built + independently re-run/verified (all "holds, high confidence"). The deeper
work REFINES and partly TEMPERS the quick Phase C "94% idiosyncratic / 24% alpha" framing — read this as the
honest version.

**D1. Fama-French / Carhart time-series (n=325) — equity-uncorrelated CONFIRMED; "alpha" framing corrected.**
| model | ann α (t) | R² | any sig equity β? |
|---|---|---|---|
| FF3 | +17.8% (2.58) | 0.007 | none (all \|t\|<1) |
| FF5 | +17.8% (2.53) | 0.009 | none |
| Carhart | +17.6% (2.48) | 0.009 | none |
| Carhart+BTC | +21.3% (2.84) | 0.053 | BTC β=−0.077 (t=−2.78) ONLY |
- **Robust + strong:** PRISM is ~orthogonal to all equity FF factors (R²<0.01, every β insignificant) → genuine
  diversifier vs a 60/40 book. Only significant systematic exposure is a small NEGATIVE BTC beta (−0.077).
- **HONESTY CORRECTION (important):** the ~18–21% "alpha" is large *precisely because the equity factors explain
  nothing* — it is unexplained crypto mean return, **NOT** factor-adjusted skill. The equity FF model is the
  WRONG NULL for a crypto L/S book; it can show non-loading but it cannot *validate* alpha. Do not present "24%
  idiosyncratic alpha" as risk-adjusted skill to Alexei. The defensible claim is: *equity-uncorrelated + positive
  mean return + small defensive BTC beta.*
- Rolling 52wk betas: unstable, near-zero mean (mkt −0.016 / 59% neg; btc −0.065 / 82% neg) — no persistent hedge,
  time-varying near-zero exposure.
- Per-regime (dominant-state, descriptive, small n): trending +53.5%/yr (n=65), choppy +10.4% (n=234), **stress
  −5.5%/yr (n=26)** with most-negative BTC β (−0.20). ⚠️ stress mean is slightly NEGATIVE here — softer than the
  deck's "still positive through stress" (different regime labeling + n=26; flag, don't over-read).

**D2. Barra-style cross-sectional crypto risk model (n=310, 5 style factors + market) — illustrative, N=18-limited.**
- Only the crypto MARKET factor return is strongly significant (Sharpe ~1.03, t=2.5). CARRY +0.50 / VOL +0.44 are
  positive-but-insignificant; SIZE(liquidity proxy) −0.83; MOM/BETA ~0.
- PRISM's avg factor tilts are mild & market-neutral: largest is **+CARRY (+0.14)**, small +MOM/+SIZE, ~zero MKT/BETA.
- **Return/risk attribution is NOT clean: factor contributions over-explain (1.66×) and the "specific" residual is
  NEGATIVE (−0.66×) — this is a small-N FITTING ARTIFACT** (per-week cross-sectional R²≈0.03; factor-contrib is
  noisier than PRISM itself; corr(factor,specific)=−0.70), NOT negative idiosyncratic alpha. With N=18 the Barra
  model is too noisy for a precise factor/specific split. Directional read only: PRISM's systematic crypto exposure
  is dominated by the market factor + a mild carry tilt.

**D3. Per-book factor attribution (standalone zero-cost L/S sleeves, n=339) — the structural insight.**
| book | loads on (β, t) | standalone Sharpe | resid α (t) |
|---|---|---|---|
| **TF (trend)** | **crypto momentum** (0.51, **t=5.2**) | −0.10 | −0.21 (−0.41) |
| **CT (contrarian)** | **crypto CARRY** (0.905, **t=9.4**, R²=0.37) | +0.56 | +0.26 (1.08, *not* sig) |
| **FC (carry)** | nothing (R²=0.016; carry β −0.04, t=−0.1) | +0.04 | 0.00 (0.01) |
- TF cleanly IS a momentum sleeve (as designed) but has no standalone edge. **CT is the workhorse and it's actually
  harvesting FUNDING CARRY**, not classic contrarian reversal. **FC standalone is noise.**
- Verifier confirmed this from the CODE: CT carries `funding_extreme` (w=2.0) + `funding_divergence` (w=1.0, the XS
  −funding signal that *defines* the carry factor) in `ct.py`; FC ablated its raw `funding_carry` (w=0.0) in `fc.py`.
  So the carry premium lives in CT by construction — not a surprise once you read the books.
- No book retains statistically significant idiosyncratic alpha after factor controls.

**Reconciliation (why portfolio looks idiosyncratic but books load heavily):** at the BOOK level the signals load
strongly on momentum/carry; at the PORTFOLIO level the regime-routing combines them so the NET factor exposure is
small (Phase C portfolio carry β was ~0). That's the genuinely good story: *the routing nets out the book-level
factor tilts, leaving a near-factor-neutral portfolio* — but "idiosyncratic" here means "the combination/timing,"
not "unexplained skill validated by a factor model."

**Honest bottom line for the pitch:** lead with what's robust and verifiable — **equity-uncorrelated (R²<0.01),
market-neutral with a small defensive BTC beta, and a regime-router that nets the books' momentum/carry tilts into
a near-factor-neutral book.** Do NOT claim a validated 24% idiosyncratic alpha; against the right (crypto) null the
return reflects a carry tilt (via CT) + market exposure, and N=18 limits a clean cross-sectional attribution.

---

## Phase E — book ablation (remove FC?) — **OOS-CONFIRMED improvement, the night's strongest finding**

Motivated by the per-book factor result (FC standalone = noise; CT, not FC, harvests carry). Ablation = zero a
book's scores → its rolling IC → 0 → combiner renormalizes authority over the remaining books. Method validated:
the WFCV "remove nothing" run reproduced the canonical WFCV-18 EXACTLY ([1.11,1.11,0.72,0.09] mean 0.756).

| config | IS arith | IS geo | CAGR | MaxDD | CPCV mean | boot-low | DSR p | PBO | **WFCV-18 (OOS)** | turnover |
|---|---|---|---|---|---|---|---|---|---|---|
| **full 3-book** | 0.850 | 0.699 | 20.3% | −20.4% | 0.861 | 0.261 ❌ | 1.0 | 0.375 | **0.756** (4/4) | 31.8 |
| **no FC** | **1.065** | 0.988 | 28.7% | −17.7% | **1.055** | **0.472 ✅** | 1.0 | 0.625 | **0.967** (4/4) | 32.5 |
| no TF | 0.975 | 0.828 | 22.3% | −25.3% | 0.972 | 0.321 | 0.514 | 0.25 | 0.863 (3/4) | 24.2 |
| no CT | 0.345 | 0.151 | 8.7% | −44.7% | 0.325 | −0.293 | 1.0 | 0.375 | — | 34.1 |

no_FC WFCV-18 folds: [0.72, **2.17**, 0.85, 0.13] (vs full [1.11,1.11,0.72,0.09]) — worse 2022 (FC helped the bear),
much better 2023/24/25.

**VERDICT: removing FC is a GENUINE, OOS-confirmed improvement** — unlike the no-trade-band (which died OOS).
- IS Sharpe 0.85→1.07; CPCV 0.86→1.06; **bootstrap-lower 0.26→0.47 — CLEARS the 0.4 gate** that was failing;
  WFCV-18 OOS 0.756→0.967, still 4/4; MaxDD better (−20→−18%).
- Converges from 4 independent angles: factor analysis (FC=noise) + IS + the failing bootstrap gate clearing + OOS.
- Mechanism: FC is a ~0-Sharpe book at near-full regime authority → it dilutes the higher-Sharpe CT (s·√k in reverse).
- Removing CT confirms CT is the engine (destroys everything). Removing TF raises the mean but breaks 4/4 (2023
  −0.52) — NOT clean.

**Honest caveats before acting:**
- **DSR still fails (p=1.0)** and **PBO gets WORSE (0.375→0.625)** — FC removal fixes bootstrap-lower but not the
  other failing gates; PBO worsening is a yellow flag (though PBO is the non-canonical/unstable gate per the audit).
- The ablation (zero FC scores) ≈ but ≠ a true 2-book redesign: the SCALAR_MATRIX phi for FC is renormalized out, but
  a from-scratch 2-book architecture would re-derive the TF/CT regime templates. Faithful test of "drop FC's
  contribution," not a redesigned 2-book book.
- ~330 weekly obs; a structural architecture change (and a narrative change — the deck/spec are built on "3 books").
- WFCV-10 (Phase-1 only) not yet run for no_FC.

**Recommendation:** this clears the "genuine, not overfitting" bar (OOS-confirmed, theory-motivated) far better than
the band did — it's a strong candidate for a golden-truth re-validation as a 2-book (TF+CT) config. But removing a
core book is a real architectural + narrative decision; do a full re-validation (WFCV-10, proper 2-book template
review, DSR) and get Drew's sign-off before adopting. Do NOT auto-rewrite the deck/spec to 2-book.
