"""pytrends fetcher — Google Trends SVI for "Bitcoin" (market-wide)."""

from __future__ import annotations

import logging

import pandas as pd

from src.data.fetchers.base import BaseFetcher

log = logging.getLogger(__name__)


class GoogleTrendsFetcher(BaseFetcher):
    """Fetch Bitcoin Google Trends SVI via pytrends (market-wide).

    Data is weekly resolution. The full 5-year history is fetched in a
    single call. ``fetch_all()`` is overridden to make a single call
    regardless of the symbols list.

    **Raw SVI values (0–100) are stored without z-scoring.** The downstream
    FeatureStore computes ``pct_change(4)`` and z-scores that instead.

    Partial data rows (where ``isPartial`` is True) are excluded.

    Tables produced
    ---------------
    google_trends  — date, svi, source
    """

    source_name: str = "pytrends"
    tables: list[str] = ["google_trends"]
    requires_api_key: bool = False
    rate_limit_delay: float = 0.0

    # Keyword always fixed — PRISM only tracks BTC sentiment via Google
    _KEYWORD = "Bitcoin"
    _TIMEFRAME = "today 5-y"

    # ------------------------------------------------------------------
    # Primary interface
    # ------------------------------------------------------------------

    def fetch(self, symbol: str, start: str, end: str) -> dict[str, pd.DataFrame]:
        """Fetch Google Trends SVI for "Bitcoin".

        The ``symbol`` parameter is ignored — this is a market-wide series.
        The ``start`` / ``end`` parameters filter the returned data.

        Parameters
        ----------
        symbol:
            Ignored.
        start:
            ISO-8601 start date (inclusive).
        end:
            ISO-8601 end date (inclusive).

        Returns
        -------
        dict
            ``{"google_trends": DataFrame}``
        """
        # Lazy import — the fetchers package __init__ eagerly imports every
        # fetcher, so a module-level pytrends import would load it into the
        # import graph of anything touching src.data.fetchers (e.g. the books).
        try:
            from pytrends.request import TrendReq
        except ImportError as exc:  # pragma: no cover
            raise ImportError("pytrends is required: pip install pytrends") from exc

        pytrends = TrendReq(hl="en-US", tz=0)
        pytrends.build_payload([self._KEYWORD], timeframe=self._TIMEFRAME)
        raw: pd.DataFrame = pytrends.interest_over_time()

        if raw.empty:
            return {"google_trends": pd.DataFrame()}

        # Drop partial data rows (last row of live pull is typically partial)
        if "isPartial" in raw.columns:
            raw = raw[~raw["isPartial"]].copy()

        if self._KEYWORD not in raw.columns:
            return {"google_trends": pd.DataFrame()}

        df = pd.DataFrame({
            "date": raw.index.strftime("%Y-%m-%d"),
            "svi": raw[self._KEYWORD].values,
        })

        df = df[(df["date"] >= start) & (df["date"] <= end)].copy()
        df["source"] = "pytrends"
        df = df[["date", "svi", "source"]].reset_index(drop=True)

        return {"google_trends": df}

    def fetch_all(
        self, symbols: list[str], start: str, end: str
    ) -> dict[str, pd.DataFrame]:
        """Single fetch regardless of symbols — market-wide series.

        Overrides :meth:`BaseFetcher.fetch_all` to avoid redundant calls.
        """
        return self.fetch("", start, end)
