"""Per-feature coverage classes + empirical availability mask (Phase-2 feature library).

Coverage CLASSES are documented availability (from the pool doc): they describe which
assets/dates a feature *can* exist on. coverage_mask is the EMPIRICAL not-NaN frame.
Neither imputes — the Phase-1 available-since gate handles sparsity per fold.
"""
from __future__ import annotations

import pandas as pd


class CoverageClass:
    FULL18 = "full18"               # price/order_flow/spread/RV/funding/OI/LSR
    BTC_ETH_ONLY = "btc_eth_only"   # exchange_flow, DVOL/VRP, options
    ONCHAIN_12 = "onchain_12"       # mvrv/nupl/addr (12/18; DOT frozen 2022-06)
    BOOK_DEPTH_2023 = "book_depth_2023"  # 2023-06+ only
    MARKET_WIDE = "market_wide"     # stablecoins/dominance/macro (broadcast, TS only)
    ALL = ("full18", "btc_eth_only", "onchain_12", "book_depth_2023", "market_wide")


def coverage_mask(panel: pd.DataFrame) -> pd.DataFrame:
    """Boolean (dates x assets) frame of where the feature is empirically present."""
    return panel.notna()
