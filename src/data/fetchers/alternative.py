"""Alternative.me fetcher — Fear & Greed Index (market-wide)."""

from __future__ import annotations

import logging
from datetime import datetime, timezone

import httpx
import pandas as pd

from src.data.fetchers.base import BaseFetcher

log = logging.getLogger(__name__)

_URL = "https://api.alternative.me/fng/?limit=0&format=json"


class AlternativeMeFetcher(BaseFetcher):
    """Fetch the Crypto Fear & Greed Index from alternative.me.

    This is a market-wide metric — there is no per-symbol dimension.
    ``fetch_all()`` is overridden to make a single API call regardless of
    the symbols list.

    Tables produced
    ---------------
    fear_greed  — date, value, value_classification, source
    """

    source_name: str = "alternative"
    tables: list[str] = ["fear_greed"]
    requires_api_key: bool = False
    rate_limit_delay: float = 0.0

    # ------------------------------------------------------------------
    # Primary interface
    # ------------------------------------------------------------------

    def fetch(self, symbol: str, start: str, end: str) -> dict[str, pd.DataFrame]:
        """Fetch Fear & Greed Index history.

        The ``symbol`` parameter is ignored — this is a market-wide series.

        Parameters
        ----------
        symbol:
            Ignored. Fear & Greed is market-wide.
        start:
            ISO-8601 start date (inclusive). Used to filter full history.
        end:
            ISO-8601 end date (inclusive). Used to filter full history.

        Returns
        -------
        dict
            ``{"fear_greed": DataFrame}``
        """
        resp = httpx.get(_URL, timeout=30)
        resp.raise_for_status()
        payload = resp.json()

        items = payload.get("data", [])
        if not items:
            return {"fear_greed": pd.DataFrame()}

        rows = []
        for item in items:
            ts = int(item["timestamp"])
            date_str = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")
            rows.append({
                "date": date_str,
                "value": int(item["value"]),
                "value_classification": item.get("value_classification", ""),
            })

        df = pd.DataFrame(rows)
        df = df.sort_values("date").drop_duplicates(subset=["date"], keep="last")
        df = df[(df["date"] >= start) & (df["date"] <= end)].copy()
        df["source"] = "alternative"
        df = df[["date", "value", "value_classification", "source"]].reset_index(drop=True)

        return {"fear_greed": df}

    def fetch_all(
        self, symbols: list[str], start: str, end: str
    ) -> dict[str, pd.DataFrame]:
        """Single fetch regardless of symbols list — market-wide series.

        Overrides :meth:`BaseFetcher.fetch_all` to avoid redundant API calls.
        """
        return self.fetch("", start, end)
