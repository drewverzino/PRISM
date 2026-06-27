# PRISM Transaction Cost & Capacity — $10MM NAV

_Generated 2026-06-27. Presentation baseline: institutional PM scale._


## Assumptions

- NAV **$10MM**, **1.5x** gross, equal-weight **$833K/asset** (conservative: vol/liquidity-weighting would tilt to majors).
- ADV = **Binance spot + perp**, 30d (conservative lower bound; true multi-venue is larger → costs/capacity are pessimistic).
- Impact = Almgren `eta·sigma·sqrt(Q/ADV)`, **eta=0.543 calibrated** vs real Binance book-walk (now in valid $100K-$10M range).
- Fees: CFM 10bps / Kraken 5bps taker (verify live schedules). Funding = per-week carry on perp legs.


## Per-asset cost & capacity (most → least liquid)

| Asset | $ADV (M) | Particip. % | Fee | ½-spread | Impact | **Total 1-way** | Funding/wk | Cap NAV (equal-wt, $MM) |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| BTC | 10,983 | 0.01 | 10 | 1.0 | 1 | **12** | 2.6 | 13,180 |
| ETH | 8,177 | 0.01 | 10 | 1.0 | 2 | **13** | 3.2 | 9,812 |
| SOL | 1,877 | 0.04 | 10 | 1.6 | 5 | **16** | 1.2 | 2,252 |
| XRP | 762 | 0.11 | 10 | 0.8 | 6 | **17** | 1.0 | 915 |
| DOGE | 619 | 0.13 | 10 | 0.8 | 7 | **18** | 1.4 | 742 |
| NEAR | 406 | 0.21 | 5 | 3.1 | 22 | **30** | 3.2 | 488 |
| ADA | 194 | 0.43 | 10 | 1.3 | 16 | **28** | 0.6 | 233 |
| FIL | 155 | 0.54 | 5 | 3.9 | 25 | **34** | 0.5 | 186 |
| LINK | 142 | 0.58 | 10 | 0.2 | 17 | **27** | 2.4 | 171 |
| AVAX | 136 | 0.61 | 10 | 0.1 | 19 | **29** | 1.0 | 163 |
| BCH | 115 | 0.72 | 5 | 1.6 | 23 | **30** | 7.5 | 138 |
| INJ | 109 | 0.77 | 5 | 1.6 | 38 | **44** | 6.7 | 131 |
| AAVE | 87 | 0.96 | 5 | 1.9 | 25 | **32** | 0.3 | 104 |
| UNI | 84 | 0.99 | 5 | 0.9 | 25 | **31** | 1.8 | 101 |
| LTC | 78 | 1.07 | 10 | 1.2 | 19 | **30** | 0.0 | 94 |
| ICP | 69 | 1.20 | 5 | 2.5 | 42 | **49** | 1.4 | 83 |
| DOT | 69 | 1.21 | 10 | 3.9 | 28 | **42** | 0.3 | 83 |
| RUNE | 10 | 8.18 | 5 | 5.5 | 94 | **104** | 6.7 | 12 |

**Aggregate:** avg total 1-way cost **~33 bps** · assets >10% ADV: **0** · equal-weight capacity binds at **~$12MM** (on **RUNE**).


## Takeaways for the pitch

- **Cost is alt-driven.** BTC/ETH ~12-13bps; illiquid alts (RUNE, ICP, INJ, FIL) 40-105bps. Majors are effectively frictionless at this size.
- **Capacity ≈ $12MM equal-weight**, bound by RUNE (the least-liquid name). To scale beyond, **liquidity-weight** (cap each position at ~10% of ADV) or **trim the bottom-liquidity alts** — tilting toward BTC/ETH/SOL/XRP/DOGE which absorb 9-figure books.
- **Funding carry** (3-8bps/week on perp legs) is a first-order cost at multi-day holds, on top of the trade cost.
- Numbers are **conservative** (Binance-only ADV). Multi-venue aggregation (Coinbase/OKX/Bybit/Kraken) would lower impact and raise capacity.
- The impact model operates in its **calibrated/valid range** at $10MM (unlike retail, where it over-extrapolates) — so these estimates are defensible.

## Scaling beyond $10MM — the capacity curve

Equal-weight capacity ($12MM) is bound by the **single least-liquid name (RUNE)**. Two levers:

**A. Trim the illiquid tail** (equal-weight among the names kept):

| Action | # names | Capacity (10% ADV) |
|---|--:|--:|
| All 18 | 18 | **$12MM** |
| Drop RUNE | 17 | **$78MM** |
| Drop bottom-3 (RUNE, DOT, ICP) | 15 | $78MM |
| Drop bottom-8 alts | 10 | $90MM |

Dropping **RUNE alone → 6.5x capacity** ($12MM → $78MM). It is the binding constraint; the next tier plateaus ~$75-90MM (fewer names offsets higher min-ADV).

**B. Liquidity-weight** (size proportional to ADV, 10% cap): scales to **~$1.6B**, but concentrates **~80% in BTC+ETH** — sacrifices alt breadth/alpha. The strategy's own inverse-vol sizing already buys headroom to **~$16MM** at full 18-name breadth (avg cost 28bps vs 33bps equal-weight).

**Recommendation (sizing path by AUM):**
- **≤ ~$16MM:** run all 18 at the strategy's natural (inverse-vol) weights — full alpha, ~28-33bps.
- **~$16-100MM:** apply a 10%-of-ADV participation cap; cap/drop RUNE first (one name, 6.5x headroom), then the sub-$80M-ADV tail.
- **> ~$100MM:** transition toward liquidity-weighting, accepting major-concentration (BTC/ETH/SOL/XRP/DOGE) and reduced alt breadth.

_All capacity figures use conservative Binance-only ADV; true multi-venue liquidity is larger._
