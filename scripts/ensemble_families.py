"""5-family economic partition of the 292-feature pool (Layer 1 of the learned multi-book).

Maps every `build_feature_library` feature to ONE of five economic families via transparent,
ordered keyword rules (first match wins). The families are the economic groupings from the
ensemble design:

    momentum     - price-path trend / momentum / reversal / breadth / lead-lag / dominance
    funding_carry- funding rate, carry, term structure, cme basis
    microstructure- order flow (taker/cvd), depth, perp basis, spread, OI, liquidations,
                    long/short positioning, illiquidity (the families the books under-use)
    vol_risk     - realized/implied vol, vol-of-vol, VRP, skewness, dispersion, correlation
    onchain_macro- mvrv/nupl, exchange flow, stablecoin, fear/greed, google trends, and the
                   macro block (vix-? no: vix is vol; dxy/tips/credit/recession/copper-gold)

Rule ordering matters: more-specific economic drivers are checked first so interaction
features route to their lead factor (e.g. `stablecoin_growth_x_funding` -> onchain_macro, not
funding; `realized_vol_x_drawdown` -> vol_risk, not momentum). The assignment is printed for
audit by `python scripts/ensemble_families.py` and gated (0 unmapped) by the Layer-1 script.

NOTE (reported, not hidden): 97/292 features are `market_wide` broadcasts (identical across
assets each date). Under a cross-sectionally demeaned target they carry ~zero per-date rank-IC
by construction. Most onchain_macro/vix/dxy/tips features are market_wide, so that family is
inherently weak in an XS-IC framing — it matters for market exposure/regime, not XS selection.
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Ordered (family, keyword-tuple). First family whose ANY keyword is a substring of the
# feature name wins. Specific economic drivers precede generic ones.
_RULES: list[tuple[str, tuple[str, ...]]] = [
    # on-chain / valuation / sentiment / macro --- routed FIRST so *_x_funding and
    # credit_spread / *_liquidity_* don't get stolen by funding/microstructure below.
    ("onchain_macro", (
        "mvrv", "nupl", "exchange_inflow", "exchange_netflow", "exchange_flow", "exchange",
        "stablecoin", "usdt_usdc", "fear_greed", "google_trends", "sentiment",
        "credit_spread", "recession", "tips_10y", "dxy", "copper_gold",
    )),
    # momentum specials that must beat the generic vol rule (they are momentum, not vol)
    ("momentum", ("vol_scaled_mom", "variance_ratio")),
    # funding / carry --- before vol (carry_x_vrp -> funding) and before microstructure
    # (funding_basis_spread / funding_x_oi / funding_x_liq -> funding)
    ("funding_carry", ("funding", "carry", "cme_basis")),
    # vol / risk
    ("vol_risk", (
        "vix", "dvol", "vrp", "variance_risk_premium", "parkinson",
        "realized_vol", "rv_term_structure", "rv_level", "rv_trend_regime",
        "vol_of_vol", "return_skewness", "avg_pairwise_correlation",
        "vol_dispersion", "vol_xs_rank", "xs_vol_dispersion",
        "market_rv", "market_vol_ratio",
    )),
    # microstructure / order-flow / positioning / liquidity / depth / spread / OI
    ("microstructure", (
        "taker", "cvd", "depth", "perp_basis", "spread", "amihud", "illiquidity",
        "liquidity", "oi_", "_oi", "aggregate_oi", "long_short", "lsr", "ls_ratio",
        "liq_", "_liq", "aggregate_liq", "obv", "volume_trend",
    )),
    # momentum / trend --- default home for price-path features
    ("momentum", (
        "tsmom", "xsmom", "mom_", "_mom", "ma_crossover", "price_vs_ma",
        "price_distance_from_ma", "autocorr", "hurst", "adx", "plus_minus_di",
        "di_diff", "rsi", "breadth", "leadlag", "btc_beta", "eth_btc", "dominance",
        "convexity", "hw_position", "trend_strength", "trend", "drawdown",
        "total_mcap", "xs_return_dispersion", "reversal", "extension",
    )),
]

FAMILIES = ("momentum", "funding_carry", "microstructure", "vol_risk", "onchain_macro")


def assign_family(name: str) -> str:
    """Return the economic family for a feature name, or 'UNMAPPED' if no rule matches."""
    for fam, keys in _RULES:
        if any(k in name for k in keys):
            return fam
    return "UNMAPPED"


def partition_specs(specs: list) -> dict[str, list[str]]:
    """{family: [feature_name, ...]} for the given RecipeSpec list (sorted names)."""
    out: dict[str, list[str]] = {f: [] for f in FAMILIES}
    out["UNMAPPED"] = []
    for s in specs:
        out[assign_family(s.name)].append(s.name)
    return {f: sorted(v) for f, v in out.items()}


def _main() -> None:
    from src.signals.ml.feature_pool.registry import REGISTRY

    part = partition_specs(REGISTRY)
    book_of = {s.name: s.book for s in REGISTRY}
    cov_of = {s.name: s.coverage for s in REGISTRY}
    kind_of = {s.name: s.kind for s in REGISTRY}

    print("=" * 88)
    print("5-FAMILY ECONOMIC PARTITION of build_feature_library (292 features)")
    print("=" * 88)
    for fam in (*FAMILIES, "UNMAPPED"):
        names = part[fam]
        if fam == "UNMAPPED" and not names:
            continue
        # cross-sectional vs broadcast breakdown (XS-IC informativeness)
        mw = sum(1 for n in names if cov_of[n] == "market_wide")
        xs = sum(1 for n in names if kind_of[n] == "xs")
        print(f"\n[{fam}]  n={len(names)}  (market_wide={mw}, xs_kind={xs})")
        for n in names:
            print(f"    {book_of[n]:6} {cov_of[n]:16} {kind_of[n]:3} {n}")
    print("\n" + "=" * 88)
    sizes = {f: len(part[f]) for f in FAMILIES}
    print("family sizes:", sizes, " total:", sum(sizes.values()))
    print("UNMAPPED:", len(part["UNMAPPED"]), part["UNMAPPED"])
    print("theory-book x family cross-tab:")
    ct = Counter((book_of[n], assign_family(n)) for s in REGISTRY for n in [s.name])
    for bk in ("tf", "ct", "fc", "xbook"):
        row = {f: ct.get((bk, f), 0) for f in FAMILIES}
        print(f"    {bk:6} {row}")
    print("=" * 88)


if __name__ == "__main__":
    _main()
