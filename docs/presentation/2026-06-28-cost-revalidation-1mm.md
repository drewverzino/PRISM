# PRISM Realistic-Spec Backtest — $1MM scale (CANONICAL, deck convention)

_Regenerated 2026-06-28 by `scripts/presentation/dump_results.py` at the production $1MM config.
All metrics on the **deck arithmetic / W-SUN convention** (`metrics_block`), net of cost,
in-sample unless marked OOS. Period 2020-02-09 → 2026-06-14, n=332 weekly obs, 18 assets.
DB `data/prism.db` (mtime 2026-06-28 10:40). Supersedes the earlier log-basis/W-FRI draft._

**Config:** books (TF/CT/FC) + Carver inverse-vol sizer + EMPIRICAL size-aware cost @ **cost_nav=$1,000,000**
(10% ADV cap) + regime-conditional CUSUM cadence + no-trade band. Default regime routing
(fitted authority + ICIR DROPPED — they lose OOS; see ablation). Idle-cash = reporting overlay.

## Headline — production $1MM

| Metric | Strategy line (trading edge) | + idle-cash (total economic) | BTC B&H | SPY B&H |
|---|--:|--:|--:|--:|
| **IS Sharpe** | **0.80** | **0.88** | 0.82 | 0.85 |
| CAGR | +19.2% | +22.4% | +13.7% | +13.4% |
| Max drawdown | −25.0% | −20.2% | ~−77% | — |
| Idle-cash uplift | — | +0.08 Sharpe / +3.2pp CAGR | — | — |
| Bootstrap 95% Sharpe CI | [0.06, 1.37] (excl. 0; < 0.4 floor) | — | — | — |
| CPCV % positive (descriptor) | 13/15 (86.7%), mean 0.77 | — | — | — |
| **WFCV OOS mean fold (trust anchor)** | **0.66, 4/5 positive** | (idle excluded) | — | — |

**WFCV per-fold (5-fold extended, arithmetic convention — matches the deck figures):**
2022 **+0.92** (BTC −1.51) · 2023 +0.78 (BTC +1.85) · 2024 +0.85 (BTC +1.83) ·
2025 +0.80 (BTC −0.03) · 2026-H1 **−0.05** (BTC −1.50).
_(The pipeline-native log-return convention gives a slightly lower mean ≈ 0.58 / 2022 +0.85;
the deck reports the arithmetic basis throughout, consistent with the IS 0.80 headline.)_

## Cost-capacity curve (the size-aware story)

| AUM | Gross (frictionless) | $100K | **$1MM (headline)** | $10MM |
|---|--:|--:|--:|--:|
| Net IS Sharpe | 1.03 | 0.89 | **0.80** | 0.59 |

Edge is a **decreasing function of AUM** (market impact ∝ √(order/ADV)); capacity RUNE-bound ~$12–16MM.

## Regime-opt ablation (fitted authority + ICIR) — at $1MM

IS Sharpe **0.60** (vs 0.80 production), WFCV mean **−0.22** (vs +0.58), 2023 fold **−2.60**.
→ the "optimized" regime weights **overfit and lose OOS**; keep the locked first-principles routing.

## Interpretation (Rule 3/4/9) — the honest read

1. **Sharpe is NOT the differentiator.** At n=332 the Sharpe SE ≈ 0.4, so strategy **0.80 ≈ BTC
   0.82 ≈ SPY 0.85** are statistically indistinguishable. The total-economic 0.88 tops BTC 0.82 by
   a margin **within noise** and **partly idle-cash carry**. "We beat BTC on Sharpe" does not survive.
2. **Diversification character IS the differentiator** (robust, not noise): near-zero beta (|β|<0.1
   to BTC and SPY across folds), MaxDD −25% vs BTC −77%, and **OOS-positive in the 2022 bear (+0.85)
   while BTC was −1.25 / SPY −1.02** — beat BTC in 3/5 folds, all the down-BTC years.
3. **Cost-capacity is the cleanest finding.** Net Sharpe falls 1.03→0.89→0.80→0.59 from gross to
   $10MM; the documented "$10MM near-null" and this "$1MM ≈ benchmarks" are the same book at two sizes.
4. **Marginal significance, stated plainly.** Bootstrap CI [0.06, 1.37] excludes zero but sits far
   below the 0.4 planning floor; regime-stability 2/4; turnover ~15× one-way. ~0.08 of the 0.88 is
   risk-free carry, not alpha.
5. **Defensible framing:** a **beta-neutral diversifier** that earns benchmark-comparable risk-adjusted
   return at **one-third the drawdown** and is **positive in the bear**, honestly measured and
   capacity-aware — NOT a Sharpe-beating alpha. Lead with the character + the methodology, not the 0.88.
