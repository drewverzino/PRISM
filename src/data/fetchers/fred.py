"""FRED API fetcher — TIPS 10Y real yield, recession probability, and credit spreads.

Series fetched
--------------
DFII10          — Market Yield on U.S. Treasury Securities at 10-Year Constant
                  Maturity, Inflation-Indexed (daily). Stored as yield_value (%).
RECPROUSM156N   — Smoothed U.S. Recession Probabilities, Chauvet & Hamilton
                  (monthly). Forward-filled to daily. Stored as prob (0–100).
BAMLH0A0HYM2    — ICE BofA US High Yield Option-Adjusted Spread (daily).
                  Stored as oas (%).
"""

from __future__ import annotations

import logging

import httpx
import pandas as pd

from src.config import FRED_API_KEY
from src.data.fetchers.base import BaseFetcher

log = logging.getLogger(__name__)

_BASE_URL = "https://api.stlouisfed.org/fred/series/observations"
_TIPS_SERIES = "DFII10"
_RECESSION_SERIES = "RECPROUSM156N"
_CREDIT_SPREAD_SERIES = "BAMLH0A0HYM2"
_DFF_SERIES = "DFF"  # Effective Federal Funds Rate (daily, %). Idle-cash yield = DFF - 10bps.


def _fetch_series(series_id: str, start: str, end: str) -> pd.Series:
    """Fetch a FRED series and return a date-indexed Series of float values.

    Missing values (FRED encodes as ``"."```) are dropped.
    """
    params = {
        "series_id": series_id,
        "api_key": FRED_API_KEY,
        "file_type": "json",
        "observation_start": start,
        "observation_end": end,
    }
    resp = httpx.get(_BASE_URL, params=params, timeout=30)
    resp.raise_for_status()
    observations = resp.json().get("observations", [])

    rows = {}
    for obs in observations:
        val = obs.get("value", ".")
        if val == ".":
            continue
        rows[obs["date"]] = float(val)

    return pd.Series(rows, name="value")


class FredFetcher(BaseFetcher):
    """Fetch TIPS 10Y real yield, recession probability, and credit spreads from FRED.

    All series are market-wide — the ``symbol`` parameter is ignored.
    ``fetch_all()`` is overridden to make a single set of API calls
    regardless of the symbols list.

    Tables produced
    ---------------
    tips_10y       — date, yield_value, source
    recession_prob — date, prob, source
    credit_spread  — date, oas, source
    """

    source_name: str = "fred"
    tables: list[str] = ["tips_10y", "recession_prob", "credit_spread", "risk_free_rate"]
    requires_api_key: bool = True
    rate_limit_delay: float = 0.0

    def fetch(self, symbol: str, start: str, end: str) -> dict[str, pd.DataFrame]:
        """Fetch TIPS 10Y, recession probability, and credit spreads from FRED.

        Parameters
        ----------
        symbol:
            Ignored — FRED series are market-wide.
        start:
            ISO-8601 start date (inclusive).
        end:
            ISO-8601 end date (inclusive).

        Returns
        -------
        dict
            ``{"tips_10y": DataFrame, "recession_prob": DataFrame,
            "credit_spread": DataFrame}``.
            All are empty when FRED_API_KEY is absent.
        """
        if not FRED_API_KEY:
            log.warning(
                "FredFetcher: FRED_API_KEY not set — skipping FRED data. "
                "Set FRED_API_KEY in .env to enable TIPS 10Y / recession prob / credit spread fetching."
            )
            return {t: pd.DataFrame() for t in self.tables}

        tips_df = self._fetch_tips(start, end)
        recession_df = self._fetch_recession(start, end)
        credit_df = self._fetch_credit_spread(start, end)
        rf_df = self._fetch_dff(start, end)

        return {
            "tips_10y": tips_df,
            "recession_prob": recession_df,
            "credit_spread": credit_df,
            "risk_free_rate": rf_df,
        }

    def fetch_all(
        self, symbols: list[str], start: str, end: str
    ) -> dict[str, pd.DataFrame]:
        """Single fetch regardless of symbols list — market-wide series."""
        return self.fetch("", start, end)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _fetch_tips(self, start: str, end: str) -> pd.DataFrame:
        """Fetch DFII10 (10-year TIPS real yield, daily)."""
        series = _fetch_series(_TIPS_SERIES, start, end)
        if series.empty:
            return pd.DataFrame()

        df = series.reset_index()
        df.columns = ["date", "yield_value"]
        df = df[(df["date"] >= start) & (df["date"] <= end)].copy()
        df["source"] = "fred"
        return df[["date", "yield_value", "source"]].reset_index(drop=True)

    def _fetch_dff(self, start: str, end: str) -> pd.DataFrame:
        """Fetch DFF (Effective Federal Funds Rate, daily, percent). Stored as ``rate`` (%).

        Powers the idle-cash yield (spec §8.3): idle collateral earns DFF − 10bps. Weekends/
        holidays carry the prior business-day rate (consumed via forward-fill downstream).
        """
        series = _fetch_series(_DFF_SERIES, start, end)
        if series.empty:
            return pd.DataFrame()
        df = series.reset_index()
        df.columns = ["date", "rate"]
        df = df[(df["date"] >= start) & (df["date"] <= end)].copy()
        df["source"] = "fred"
        return df[["date", "rate", "source"]].reset_index(drop=True)

    def _fetch_recession(self, start: str, end: str) -> pd.DataFrame:
        """Fetch RECPROUSM156N (monthly recession prob) and forward-fill to daily."""
        # Pull one month before start to ensure we have a value to forward-fill from
        extended_start = (
            pd.Timestamp(start) - pd.DateOffset(months=1)
        ).strftime("%Y-%m-%d")

        series = _fetch_series(_RECESSION_SERIES, extended_start, end)
        if series.empty:
            return pd.DataFrame()

        # Forward-fill monthly observations to a daily index
        daily_index = pd.date_range(start=start, end=end, freq="D")
        series.index = pd.to_datetime(series.index)
        series = series.reindex(daily_index, method="ffill")
        series = series.dropna()

        if series.empty:
            return pd.DataFrame()

        df = series.reset_index()
        df.columns = ["date", "prob"]
        df["date"] = df["date"].dt.strftime("%Y-%m-%d")
        df = df[(df["date"] >= start) & (df["date"] <= end)].copy()
        df["source"] = "fred"
        return df[["date", "prob", "source"]].reset_index(drop=True)

    def _fetch_credit_spread(self, start: str, end: str) -> pd.DataFrame:
        """Fetch BAMLH0A0HYM2 (ICE BofA US High Yield OAS, daily)."""
        series = _fetch_series(_CREDIT_SPREAD_SERIES, start, end)
        if series.empty:
            return pd.DataFrame()

        df = series.reset_index()
        df.columns = ["date", "oas"]
        df = df[(df["date"] >= start) & (df["date"] <= end)].copy()
        df["source"] = "fred"
        return df[["date", "oas", "source"]].reset_index(drop=True)
