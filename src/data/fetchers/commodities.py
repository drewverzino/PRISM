"""Commodities fetcher -- copper and gold futures via yfinance.

Fetches HG=F (copper futures) and GC=F (gold futures) to compute the
copper/gold ratio signal.  Both are market-wide -- the ``symbol`` parameter
is ignored.
"""

from __future__ import annotations

import pandas as pd

from src.data.fetchers.base import BaseFetcher


class CommoditiesFetcher(BaseFetcher):
    """Fetch copper and gold futures close prices via yfinance.

    Tables produced
    ---------------
    commodity_prices -- date, copper, gold, source
    """

    source_name: str = "commodities"
    tables: list[str] = ["commodity_prices"]
    requires_api_key: bool = False
    rate_limit_delay: float = 0.0

    # ------------------------------------------------------------------
    # Primary interface
    # ------------------------------------------------------------------

    def fetch(self, symbol: str, start: str, end: str) -> dict[str, pd.DataFrame]:
        """Fetch copper (HG=F) and gold (GC=F) close prices.

        Parameters
        ----------
        symbol:
            Ignored -- copper and gold are market-wide series.
        start:
            ISO-8601 start date (inclusive).
        end:
            ISO-8601 end date (inclusive).

        Returns
        -------
        dict
            ``{"commodity_prices": DataFrame}`` -- empty DataFrame when
            yfinance returns nothing.
        """
        # Lazy import: keeps yfinance's large submodule tree out of module
        # import time. The fetchers package __init__ eagerly imports every
        # fetcher, so a module-level import here would drag yfinance into the
        # import graph of anything that touches src.data.fetchers (e.g. books).
        import yfinance as yf

        copper_raw = yf.download(
            "HG=F", start=start, end=end, progress=False, auto_adjust=True,
        )
        gold_raw = yf.download(
            "GC=F", start=start, end=end, progress=False, auto_adjust=True,
        )

        if copper_raw.empty or gold_raw.empty:
            return {"commodity_prices": pd.DataFrame()}

        # yfinance >= 0.2.x returns MultiIndex columns for single-ticker
        if isinstance(copper_raw.columns, pd.MultiIndex):
            copper_raw.columns = copper_raw.columns.get_level_values(0)
        if isinstance(gold_raw.columns, pd.MultiIndex):
            gold_raw.columns = gold_raw.columns.get_level_values(0)

        copper_close = copper_raw["Close"].rename("copper")
        gold_close = gold_raw["Close"].rename("gold")

        aligned = pd.concat([copper_close, gold_close], axis=1).dropna()
        if aligned.empty:
            return {"commodity_prices": pd.DataFrame()}

        # Strip timezone if present
        if aligned.index.tz is not None:
            aligned.index = aligned.index.tz_localize(None)

        dates = [d.strftime("%Y-%m-%d") for d in aligned.index]

        df = pd.DataFrame({
            "date": dates,
            "copper": aligned["copper"].values,
            "gold": aligned["gold"].values,
            "source": "yfinance",
        })
        # Enforce date bounds
        df = df[(df["date"] >= start) & (df["date"] <= end)].reset_index(drop=True)
        return {"commodity_prices": df}

    def fetch_all(
        self, symbols: list[str], start: str, end: str,
    ) -> dict[str, pd.DataFrame]:
        """Single fetch regardless of symbols list -- market-wide series."""
        return self.fetch("", start, end)
