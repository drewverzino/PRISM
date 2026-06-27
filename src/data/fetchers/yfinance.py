"""YFinance-backed fetcher for OHLCV spot, VIX, DXY, and CME basis."""

from __future__ import annotations

import pandas as pd

from src.config import YF_SYMBOL_MAP
from src.data.fetchers.base import BaseFetcher


def _import_yf():
    """Lazily import yfinance.

    Kept out of module scope so importing this fetcher — and therefore the
    whole ``src.data.fetchers`` package, whose ``__init__`` eagerly imports
    every fetcher — does not drag yfinance's large submodule tree into the
    import graph of anything that touches the package (e.g. the signal books).
    """
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover
        raise ImportError("yfinance is required: pip install yfinance") from exc
    return yf


class YFinanceFetcher(BaseFetcher):
    """Fetch crypto OHLCV, VIX, DXY (UUP), and CME BTC basis via yfinance.

    Tables produced
    ---------------
    ohlcv_spot  — one row per symbol × date (columns: symbol, date, open, high,
                  low, close, volume, source)
    vix         — date, close, source
    dxy         — date, close, source
    cme_basis   — date, basis (annualised), source
    """

    source_name: str = "yfinance"
    tables: list[str] = ["ohlcv_spot", "vix", "dxy", "cme_basis"]
    requires_api_key: bool = False
    rate_limit_delay: float = 0.0

    # ------------------------------------------------------------------
    # Primary interface
    # ------------------------------------------------------------------

    def fetch(self, symbol: str, start: str, end: str) -> dict[str, pd.DataFrame]:
        """Fetch OHLCV for a single crypto symbol.

        Parameters
        ----------
        symbol:
            PRISM symbol (e.g. ``"BTC"``).  Mapped to a yfinance ticker via
            :data:`~src.config.YF_SYMBOL_MAP`.
        start:
            ISO-8601 start date (inclusive).
        end:
            ISO-8601 end date (inclusive).

        Returns
        -------
        dict
            ``{"ohlcv_spot": DataFrame}``  —  empty DataFrame when yfinance
            returns nothing.
        """
        yf = _import_yf()
        yf_ticker = YF_SYMBOL_MAP.get(symbol, f"{symbol}-USD")
        raw = yf.download(
            yf_ticker,
            start=start,
            end=end,
            progress=False,
            auto_adjust=True,
        )
        if raw.empty:
            return {"ohlcv_spot": pd.DataFrame()}

        df = self._normalize_ohlcv(raw, symbol)
        return {"ohlcv_spot": df}

    def fetch_all(
        self, symbols: list[str], start: str, end: str
    ) -> dict[str, pd.DataFrame]:
        """Fetch OHLCV for all symbols plus VIX, DXY, and CME basis.

        Overrides :meth:`BaseFetcher.fetch_all` to avoid redundant yfinance
        calls for market-wide series.

        Returns
        -------
        dict
            Keys: ``"ohlcv_spot"``, ``"vix"``, ``"dxy"``, ``"cme_basis"``.
        """
        ohlcv_frames: list[pd.DataFrame] = []
        for symbol in symbols:
            result = self.fetch(symbol, start, end)
            df = result.get("ohlcv_spot")
            if df is not None and not df.empty:
                ohlcv_frames.append(df)

        output: dict[str, pd.DataFrame] = {}
        if ohlcv_frames:
            output["ohlcv_spot"] = pd.concat(ohlcv_frames, ignore_index=True)
        else:
            output["ohlcv_spot"] = pd.DataFrame()

        vix_df = self.fetch_vix(start, end)
        if not vix_df.empty:
            output["vix"] = vix_df

        dxy_df = self.fetch_dxy(start, end)
        if not dxy_df.empty:
            output["dxy"] = dxy_df

        cme_df = self.fetch_cme_basis(start, end)
        if not cme_df.empty:
            output["cme_basis"] = cme_df

        return output

    # ------------------------------------------------------------------
    # Market-wide series
    # ------------------------------------------------------------------

    def fetch_vix(self, start: str, end: str) -> pd.DataFrame:
        """Fetch CBOE VIX index close prices.

        Returns
        -------
        pd.DataFrame
            Columns: ``date``, ``close``, ``source``.  Empty on failure.
        """
        yf = _import_yf()
        raw = yf.download("^VIX", start=start, end=end, progress=False, auto_adjust=True)
        if raw.empty:
            return pd.DataFrame()

        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)

        dates = self._dates_to_str(raw.index)
        return pd.DataFrame({
            "date": dates,
            "close": raw["Close"].values,
            "source": "yfinance",
        })

    def fetch_dxy(self, start: str, end: str) -> pd.DataFrame:
        """Fetch UUP ETF as a DXY proxy.

        Returns
        -------
        pd.DataFrame
            Columns: ``date``, ``close``, ``source``.  Empty on failure.
        """
        yf = _import_yf()
        raw = yf.download("UUP", start=start, end=end, progress=False, auto_adjust=True)
        if raw.empty:
            return pd.DataFrame()

        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)

        dates = self._dates_to_str(raw.index)
        return pd.DataFrame({
            "date": dates,
            "close": raw["Close"].values,
            "source": "yfinance",
        })

    def fetch_cme_basis(self, start: str, end: str) -> pd.DataFrame:
        """Fetch BTC CME futures basis: annualised ``(futures/spot - 1) × (365/30)``.

        Downloads ``BTC=F`` (CME futures) and ``BTC-USD`` (spot), aligns on
        dates, and computes the raw and annualised basis.  The ``cme_basis``
        table stores only the annualised value.

        Returns
        -------
        pd.DataFrame
            Columns: ``date``, ``basis``, ``source``.  Empty on failure.
        """
        yf = _import_yf()
        raw_futures = yf.download(
            "BTC=F", start=start, end=end, progress=False, auto_adjust=True
        )
        raw_spot = yf.download(
            "BTC-USD", start=start, end=end, progress=False, auto_adjust=True
        )

        if raw_futures.empty or raw_spot.empty:
            return pd.DataFrame()

        if isinstance(raw_futures.columns, pd.MultiIndex):
            raw_futures.columns = raw_futures.columns.get_level_values(0)
        if isinstance(raw_spot.columns, pd.MultiIndex):
            raw_spot.columns = raw_spot.columns.get_level_values(0)

        futures_close = raw_futures["Close"].rename("futures")
        spot_close = raw_spot["Close"].rename("spot")

        aligned = pd.concat([futures_close, spot_close], axis=1).dropna()
        if aligned.empty:
            return pd.DataFrame()

        basis_raw = aligned["futures"] / aligned["spot"] - 1
        basis_ann = basis_raw * (365.0 / 30.0)

        dates = self._dates_to_str(aligned.index)
        return pd.DataFrame({
            "date": dates,
            "basis": basis_ann.values,
            "source": "yfinance",
        })

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _dates_to_str(index: pd.DatetimeIndex) -> list[str]:
        """Convert a DatetimeIndex to a list of ISO date strings (YYYY-MM-DD).

        Strips any timezone information before formatting.
        """
        if index.tz is not None:
            index = index.tz_localize(None)
        return [d.strftime("%Y-%m-%d") for d in index]

    @staticmethod
    def _normalize_ohlcv(raw: pd.DataFrame, symbol: str) -> pd.DataFrame:
        """Convert a raw yfinance download result to the ``ohlcv_spot`` schema.

        Handles the MultiIndex columns that yfinance >= 0.2.x returns for
        single-ticker downloads.

        Parameters
        ----------
        raw:
            DataFrame as returned by :func:`yfinance.download`.
        symbol:
            PRISM symbol string (e.g. ``"BTC"``).

        Returns
        -------
        pd.DataFrame
            Columns: ``symbol``, ``date``, ``open``, ``high``, ``low``,
            ``close``, ``volume``, ``source``.
        """
        if isinstance(raw.columns, pd.MultiIndex):
            raw = raw.copy()
            raw.columns = raw.columns.get_level_values(0)

        dates = YFinanceFetcher._dates_to_str(raw.index)

        return pd.DataFrame({
            "symbol": symbol,
            "date": dates,
            "open": raw["Open"].values,
            "high": raw["High"].values,
            "low": raw["Low"].values,
            "close": raw["Close"].values,
            "volume": raw["Volume"].values,
            "source": "yfinance",
        })
