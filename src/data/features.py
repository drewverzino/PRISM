"""FeatureStore: lazy, cached feature computation over DataStore raw tables.

Design principles
-----------------
* Computes on demand — nothing is persisted to disk between sessions.
* Caches raw table loads in memory to avoid redundant SQLite queries within
  a single session. Call ``clear_cache()`` to force re-query.
* Module-level normalization functions (``z_score_normalize``,
  ``cross_sectional_rank``) are the canonical implementations imported by
  all signal books. They are also exposed as staticmethods on the class.
* Books own their signal logic; FeatureStore owns raw data access and
  fundamental derived quantities (log returns, Parkinson vol, breadth).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.data.store import DataStore

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Normalization utilities — imported directly by signal books
# ---------------------------------------------------------------------------

def z_score_normalize(
    series: pd.Series,
    window: int,
    min_periods: int | None = None,
) -> pd.Series:
    """Rolling z-score followed by tanh squashing to [-1, +1].

    Parameters
    ----------
    series:
        Raw signal Series (date-indexed).
    window:
        Rolling window in days.
    min_periods:
        Minimum observations required before computing.
        Default: ``max(window // 2, 10)``.

    Returns
    -------
    pd.Series
        Values in (-1, +1). NaN where insufficient history.
    """
    if min_periods is None:
        min_periods = max(window // 2, 10)
    mu = series.rolling(window, min_periods=min_periods).mean()
    sig = series.rolling(window, min_periods=min_periods).std()
    z = (series - mu) / (sig + 1e-8)
    return np.tanh(z / 2)  # tanh maps roughly (-3, +3) → (-1, +1)


def cross_sectional_rank(df_wide: pd.DataFrame) -> pd.DataFrame:
    """Rank assets cross-sectionally per row, rescaled to [-1, +1].

    Parameters
    ----------
    df_wide:
        DataFrame of shape (dates × assets). NaN columns preserved as NaN.

    Returns
    -------
    pd.DataFrame
        Same shape as input. Values in [-1, +1], where +1 = top-ranked asset
        and -1 = bottom-ranked asset on that date.
    """
    return 2 * df_wide.rank(axis=1, pct=True, na_option="keep") - 1


def frac_diff_weights(d: float, threshold: float = 1e-3) -> np.ndarray:
    """Compute weights for the fractional differentiation operator.

    ``w_k = product_{j=1}^{k} (d - j + 1) / j``, with sign alternating.
    Truncate when ``|w_k| < threshold``.

    At d=0.4, threshold=1e-3: generates ~54 lags, achieves stationarity
    (ADF p < 0.05 on real MVRV data), loses ~54 observations to warmup.
    (threshold=0.01 only gives ~10 lags and fails ADF — insufficient.)

    Source: López de Prado, *Advances in Financial Machine Learning*, Ch. 5.
    """
    weights = [1.0]
    k = 1
    while True:
        w = -weights[-1] * (d - k + 1) / k
        if abs(w) < threshold:
            break
        weights.append(w)
        k += 1
    return np.array(weights[::-1])


def frac_diff(
    series: pd.Series,
    d: float = 0.4,
    threshold: float = 1e-3,
) -> pd.Series:
    """Apply fractional differentiation to a time series.

    Returns a stationary series preserving long-run memory.
    First ~54 observations are NaN (warmup cost at d=0.4, threshold=1e-3).

    Use ONLY on: mvrv, nupl (on-chain cycle indicators).
    Do NOT use on: price returns, funding rates, OI, or any other signal.
    d=0.4 is fixed from literature — do not optimize.

    Source: López de Prado, *Advances in Financial Machine Learning*, Ch. 5.
    """
    weights = frac_diff_weights(d, threshold)
    width = len(weights) - 1
    result = series.copy() * np.nan
    for i in range(width, len(series)):
        result.iloc[i] = np.dot(
            weights,
            series.iloc[i - width: i + 1].values,
        )
    return result


# ---------------------------------------------------------------------------
# FeatureStore
# ---------------------------------------------------------------------------

class FeatureStore:
    """Lazy feature layer over DataStore.

    Loads raw data on first access and caches it for the session lifetime.
    All normalization and derived quantities are computed here; nothing is
    written back to SQLite or disk.

    Parameters
    ----------
    store:
        Open :class:`~src.data.store.DataStore` instance.
    symbols:
        Universe of asset tickers (e.g. ``["BTC", "ETH", "SOL", "AVAX", "LINK"]``).
    start:
        ISO-8601 start date for all data loads (inclusive).
    end:
        ISO-8601 end date for all data loads (inclusive).
    """

    # Expose normalization utilities as staticmethods for convenience
    z_score_normalize = staticmethod(z_score_normalize)
    cross_sectional_rank = staticmethod(cross_sectional_rank)

    def __init__(
        self,
        store: DataStore,
        symbols: list[str],
        start: str,
        end: str,
    ) -> None:
        self._store = store
        self._symbols = list(symbols)
        self._start = start
        self._end = end
        self._cache: dict[str, pd.Series | pd.DataFrame] = {}

    @property
    def store(self) -> DataStore:
        """The underlying :class:`DataStore` (read-only handle).

        Consumers that need raw tables not surfaced as FeatureStore accessors
        (e.g. the empirical cost model's realized_vol / order_flow /
        spread_estimate inputs) read through this rather than the private
        ``_store`` attribute.
        """
        return self._store

    @property
    def date_range(self) -> tuple[str, str]:
        """The (start, end) ISO date strings this store was scoped to."""
        return self._start, self._end

    # ------------------------------------------------------------------
    # Bulk pre-loading — reduces N per-symbol queries to 1 per table
    # ------------------------------------------------------------------

    def _bulk_load_ohlcv(self) -> None:
        """Pre-populate per-symbol ohlcv caches with a single SQL round-trip."""
        uncached = [s for s in self._symbols if f"ohlcv_{s}" not in self._cache]
        if not uncached:
            return
        bulk = self._store.query_bulk(
            "ohlcv_spot", uncached, start=self._start, end=self._end
        )
        for sym, df in bulk.items():
            key = f"ohlcv_{sym}"
            if key not in self._cache:
                self._cache[key] = df.drop(columns=["symbol", "source"], errors="ignore")

    def _bulk_load_single_col(
        self, table: str, col: str, cache_prefix: str,
    ) -> None:
        """Pre-populate per-symbol caches for a single-value-column table."""
        uncached = [s for s in self._symbols if f"{cache_prefix}_{s}" not in self._cache]
        if not uncached:
            return
        bulk = self._store.query_bulk(
            table, uncached, start=self._start, end=self._end, columns=[col],
        )
        for sym, df in bulk.items():
            key = f"{cache_prefix}_{sym}"
            if key not in self._cache:
                self._cache[key] = (
                    df[col] if not df.empty else pd.Series(dtype=float, name=col)
                )

    # ------------------------------------------------------------------
    # Raw data accessors — per-symbol tables
    # ------------------------------------------------------------------

    def ohlcv(self, symbol: str) -> pd.DataFrame:
        """OHLCV DataFrame for *symbol* (columns: open, high, low, close, volume)."""
        key = f"ohlcv_{symbol}"
        if key not in self._cache:
            df = self._store.query(
                "ohlcv_spot", symbol=symbol, start=self._start, end=self._end
            )
            self._cache[key] = df.drop(columns=["symbol", "source"], errors="ignore")
        return self._cache[key]  # type: ignore[return-value]

    def close(self, symbol: str) -> pd.Series:
        """Daily close price Series for *symbol*."""
        ohlcv = self.ohlcv(symbol)
        return ohlcv["close"] if not ohlcv.empty else pd.Series(dtype=float, name="close")

    def funding_rate(self, symbol: str) -> pd.Series:
        """Daily average funding rate for *symbol* (column: rate).

        Values are the average of the 8-hour funding payments within each day.
        """
        key = f"funding_rate_{symbol}"
        if key not in self._cache:
            df = self._store.query(
                "funding_rate", symbol=symbol, start=self._start, end=self._end
            )
            self._cache[key] = (
                df["rate"] if not df.empty else pd.Series(dtype=float, name="rate")
            )
        return self._cache[key]  # type: ignore[return-value]

    def open_interest(self, symbol: str) -> pd.Series:
        """Daily open interest for *symbol* (column: oi, in USD notional)."""
        key = f"open_interest_{symbol}"
        if key not in self._cache:
            df = self._store.query(
                "open_interest", symbol=symbol, start=self._start, end=self._end
            )
            self._cache[key] = (
                df["oi"] if not df.empty else pd.Series(dtype=float, name="oi")
            )
        return self._cache[key]  # type: ignore[return-value]

    def liquidations(self, symbol: str) -> pd.DataFrame:
        """Daily liquidations for *symbol* (columns: liq_long, liq_short, liq_total)."""
        key = f"liquidations_{symbol}"
        if key not in self._cache:
            df = self._store.query(
                "liquidations", symbol=symbol, start=self._start, end=self._end
            )
            cols = ["liq_long", "liq_short", "liq_total"]
            self._cache[key] = (
                df[cols]
                if not df.empty
                else pd.DataFrame(dtype=float, columns=cols)
            )
        return self._cache[key]  # type: ignore[return-value]

    def order_flow(self, symbol: str) -> pd.DataFrame:
        """Daily order-flow for *symbol* (taker_buy_ratio, net_taker_base, quote_volume).

        From the 5m-derived ``order_flow`` table. ``taker_buy_ratio`` in [0,1] is the
        daily aggressor balance; ``net_taker_base`` is the daily CVD increment.
        """
        key = f"order_flow_{symbol}"
        if key not in self._cache:
            df = self._store.query(
                "order_flow", symbol=symbol, start=self._start, end=self._end
            )
            cols = ["taker_buy_ratio", "net_taker_base", "quote_volume"]
            self._cache[key] = (
                df[cols]
                if not df.empty
                else pd.DataFrame(dtype=float, columns=cols)
            )
        return self._cache[key]  # type: ignore[return-value]

    def long_short_ratio(self, symbol: str) -> pd.Series:
        """Daily long/short account ratio for *symbol* (column: ratio)."""
        key = f"long_short_ratio_{symbol}"
        if key not in self._cache:
            df = self._store.query(
                "long_short_ratio", symbol=symbol, start=self._start, end=self._end
            )
            self._cache[key] = (
                df["ratio"] if not df.empty else pd.Series(dtype=float, name="ratio")
            )
        return self._cache[key]  # type: ignore[return-value]

    def mvrv(self, symbol: str) -> pd.Series:
        """MVRV Series for *symbol* (BTC/ETH only; empty Series for others).

        Forward-filled up to 5 days to bridge on-chain reporting lag.
        """
        key = f"mvrv_{symbol}"
        if key not in self._cache:
            df = self._store.query(
                "mvrv", symbol=symbol, start=self._start, end=self._end
            )
            self._cache[key] = (
                df["mvrv"].ffill(limit=5)
                if not df.empty
                else pd.Series(dtype=float, name="mvrv")
            )
        return self._cache[key]  # type: ignore[return-value]

    def nupl(self, symbol: str) -> pd.Series:
        """NUPL Series for *symbol* (BTC/ETH only; empty Series for others).

        Forward-filled up to 5 days to bridge on-chain reporting lag.
        """
        key = f"nupl_{symbol}"
        if key not in self._cache:
            df = self._store.query(
                "nupl", symbol=symbol, start=self._start, end=self._end
            )
            self._cache[key] = (
                df["nupl"].ffill(limit=5)
                if not df.empty
                else pd.Series(dtype=float, name="nupl")
            )
        return self._cache[key]  # type: ignore[return-value]

    def mvrv_fd(self, symbol: str, d: float = 0.4) -> pd.Series:
        """Fractionally-differenced MVRV for *symbol* (BTC/ETH only).

        Preserves long-run cycle memory while achieving stationarity.
        First ~150 observations are NaN (frac-diff warmup).
        d=0.4 is fixed from literature — do not optimize.
        """
        key = f"mvrv_fd_{symbol}"
        if key not in self._cache:
            raw = self.mvrv(symbol)
            self._cache[key] = (
                frac_diff(raw, d=d) if not raw.empty else pd.Series(dtype=float)
            )
        return self._cache[key]  # type: ignore[return-value]

    def nupl_fd(self, symbol: str, d: float = 0.4) -> pd.Series:
        """Fractionally-differenced NUPL for *symbol* (BTC/ETH only).

        Same rationale as mvrv_fd: preserves cycle memory, achieves stationarity.
        """
        key = f"nupl_fd_{symbol}"
        if key not in self._cache:
            raw = self.nupl(symbol)
            self._cache[key] = (
                frac_diff(raw, d=d) if not raw.empty else pd.Series(dtype=float)
            )
        return self._cache[key]  # type: ignore[return-value]

    def dvol(self, symbol: str) -> pd.Series:
        """Deribit 30-day implied vol index for *symbol* (BTC/ETH only)."""
        key = f"dvol_{symbol}"
        if key not in self._cache:
            df = self._store.query(
                "dvol", symbol=symbol, start=self._start, end=self._end
            )
            self._cache[key] = (
                df["dvol"] if not df.empty else pd.Series(dtype=float, name="dvol")
            )
        return self._cache[key]  # type: ignore[return-value]

    # ------------------------------------------------------------------
    # Spec #2 data-expansion accessors (Phase-2 ML feature library).
    # Raw daily series only — no .shift()/.ffill(); causality is the recipe's job.
    # ------------------------------------------------------------------

    def intraday_daily(self, symbol: str, lake_dir=None) -> pd.DataFrame:
        """Cached 5m-derived daily intraday features for *symbol* (string-date-indexed).

        Reads ``<lake_dir>/intraday_daily/symbol=<symbol>`` (built by
        ``src.data.lake.intraday_features.build_intraday_daily``). Returns an empty
        DataFrame when the cache is absent. Raw daily values — no ``.shift()``/``.ffill()``;
        causality is the recipe's job (feature@t is a complete-day-t statistic).
        """
        from pathlib import Path

        from src.config import LAKE_DIR

        key = f"intraday_daily_{symbol}"
        if key not in self._cache:
            root = Path(lake_dir) if lake_dir is not None else Path(LAKE_DIR)
            part = root / "intraday_daily" / f"symbol={symbol}"
            if not part.exists():
                self._cache[key] = pd.DataFrame()
            else:
                df = pd.read_parquet(part)
                df["date"] = df["date"].astype(str)
                df = df.set_index("date").sort_index()
                df = df.loc[(df.index >= self._start) & (df.index <= self._end)]
                drop = [c for c in ("symbol", "year", "source") if c in df.columns]
                self._cache[key] = df.drop(columns=drop)
        return self._cache[key]  # type: ignore[return-value]

    def perp_basis(self, symbol: str) -> pd.Series:
        """Daily perp-spot basis (perp_close-spot_close)/spot_close for *symbol* (column: basis)."""
        key = f"perp_basis_{symbol}"
        if key not in self._cache:
            df = self._store.query("perp_basis", symbol=symbol, start=self._start, end=self._end)
            self._cache[key] = df["basis"] if not df.empty else pd.Series(dtype=float, name="basis")
        return self._cache[key]  # type: ignore[return-value]

    def book_depth(self, symbol: str) -> pd.DataFrame:
        """Daily order-book depth for *symbol* (bid_notional, ask_notional, depth_imbalance). 2023-06+."""
        key = f"book_depth_{symbol}"
        if key not in self._cache:
            df = self._store.query("book_depth", symbol=symbol, start=self._start, end=self._end)
            cols = ["bid_notional", "ask_notional", "depth_imbalance"]
            self._cache[key] = df[cols] if not df.empty else pd.DataFrame(dtype=float, columns=cols)
        return self._cache[key]  # type: ignore[return-value]

    def spread_estimate(self, symbol: str) -> pd.DataFrame:
        """Daily effective-spread estimates (bps) for *symbol* (cs_spread_bps, ar_spread_bps)."""
        key = f"spread_estimate_{symbol}"
        if key not in self._cache:
            df = self._store.query("spread_estimate", symbol=symbol, start=self._start, end=self._end)
            cols = ["cs_spread_bps", "ar_spread_bps"]
            self._cache[key] = df[cols] if not df.empty else pd.DataFrame(dtype=float, columns=cols)
        return self._cache[key]  # type: ignore[return-value]

    def realized_vol_5m(self, symbol: str) -> pd.DataFrame:
        """Daily 5m realized vol for *symbol* (rv_5m annualized, n_bars quality flag). Raw — no n_bars gate.

        Renamed from ``realized_vol`` to ``realized_vol_5m`` to resolve a method-name
        collision with the vol-estimator ``realized_vol(symbol, window=21) -> Series``
        (defined later in this class, which shadowed this raw DataFrame accessor and
        broke ``build_feature_library`` on real data). This is the raw (rv_5m, n_bars)
        table accessor used by the Phase-2 feature recipes; the Series estimator keeps
        the ``realized_vol`` name for ``pipeline_v4``/``hmm``/``vol_forecast`` callers.
        """
        key = f"realized_vol_5m_{symbol}"
        if key not in self._cache:
            df = self._store.query("realized_vol", symbol=symbol, start=self._start, end=self._end)
            cols = ["rv_5m", "n_bars"]
            self._cache[key] = df[cols] if not df.empty else pd.DataFrame(dtype=float, columns=cols)
        return self._cache[key]  # type: ignore[return-value]

    def exchange_flow(self, symbol: str) -> pd.DataFrame:
        """Daily on-chain exchange flows for *symbol* (flow_in_usd, flow_out_usd). BTC/ETH only."""
        key = f"exchange_flow_{symbol}"
        if key not in self._cache:
            df = self._store.query("exchange_flow", symbol=symbol, start=self._start, end=self._end)
            cols = ["flow_in_usd", "flow_out_usd"]
            self._cache[key] = df[cols] if not df.empty else pd.DataFrame(dtype=float, columns=cols)
        return self._cache[key]  # type: ignore[return-value]

    # ------------------------------------------------------------------
    # Raw data accessors — market-wide tables
    # ------------------------------------------------------------------

    def stablecoin_supply(self) -> pd.DataFrame:
        """Market-wide stablecoin circulating supply (usdt, usdc, total). Date-indexed."""
        key = "stablecoin_supply"
        if key not in self._cache:
            df = self._store.query("stablecoin_supply", start=self._start, end=self._end)
            cols = ["usdt", "usdc", "total"]
            self._cache[key] = df[cols] if not df.empty else pd.DataFrame(dtype=float, columns=cols)
        return self._cache[key]  # type: ignore[return-value]

    def crypto_macro(self) -> pd.DataFrame:
        """Market-wide crypto-macro conditioners (btc_mcap_usd, btc_dominance_proxy, eth_btc)."""
        key = "crypto_macro"
        if key not in self._cache:
            df = self._store.query("crypto_macro", start=self._start, end=self._end)
            cols = ["btc_mcap_usd", "btc_dominance_proxy", "eth_btc"]
            self._cache[key] = df[cols] if not df.empty else pd.DataFrame(dtype=float, columns=cols)
        return self._cache[key]  # type: ignore[return-value]

    def fear_greed(self) -> pd.Series:
        """Crypto Fear & Greed Index (Alternative.me), daily, 0–100."""
        key = "fear_greed"
        if key not in self._cache:
            df = self._store.query("fear_greed", start=self._start, end=self._end)
            self._cache[key] = (
                df["value"].astype(float)
                if not df.empty
                else pd.Series(dtype=float, name="value")
            )
        return self._cache[key]  # type: ignore[return-value]

    def google_trends(self) -> pd.Series:
        """Google Trends SVI for "Bitcoin", weekly, 0–100.

        Returned as a sparse weekly Series. Books should compute
        ``pct_change(4)`` and then ``z_score_normalize`` before use —
        do not z-score the raw SVI values directly.
        """
        key = "google_trends"
        if key not in self._cache:
            df = self._store.query("google_trends", start=self._start, end=self._end)
            self._cache[key] = (
                df["svi"].astype(float)
                if not df.empty
                else pd.Series(dtype=float, name="svi")
            )
        return self._cache[key]  # type: ignore[return-value]

    def vix(self) -> pd.Series:
        """VIX close (equity implied vol proxy, weekdays only)."""
        key = "vix"
        if key not in self._cache:
            df = self._store.query("vix", start=self._start, end=self._end)
            self._cache[key] = (
                df["close"].astype(float)
                if not df.empty
                else pd.Series(dtype=float, name="close")
            )
        return self._cache[key]  # type: ignore[return-value]

    def dxy(self) -> pd.Series:
        """DXY close (US Dollar Index proxy via UUP ETF, weekdays only)."""
        key = "dxy"
        if key not in self._cache:
            df = self._store.query("dxy", start=self._start, end=self._end)
            self._cache[key] = (
                df["close"].astype(float)
                if not df.empty
                else pd.Series(dtype=float, name="close")
            )
        return self._cache[key]  # type: ignore[return-value]

    def cme_basis(self) -> pd.Series:
        """CME BTC futures basis (futures premium / spot - 1), weekdays only.

        Positive basis = contango = institutional demand for long BTC exposure.
        Negative basis = backwardation = institutional selling pressure.
        BTC-only data (from BTC=F futures contract via yfinance).
        """
        key = "cme_basis"
        if key not in self._cache:
            df = self._store.query("cme_basis", start=self._start, end=self._end)
            self._cache[key] = (
                df["basis"].astype(float)
                if not df.empty
                else pd.Series(dtype=float, name="basis")
            )
        return self._cache[key]  # type: ignore[return-value]

    def tips_10y(self) -> pd.Series:
        """TIPS 10Y real yield (FRED: DFII10), in percent, weekdays only."""
        key = "tips_10y"
        if key not in self._cache:
            df = self._store.query("tips_10y", start=self._start, end=self._end)
            self._cache[key] = (
                df["yield_value"].astype(float)
                if not df.empty
                else pd.Series(dtype=float, name="yield_value")
            )
        return self._cache[key]  # type: ignore[return-value]

    def risk_free_rate(self) -> pd.Series:
        """Effective Federal Funds Rate (FRED: DFF) as an annualised DECIMAL, daily.

        Stored in percent; returned /100 (e.g. 5.33% -> 0.0533). Empty when the
        ``risk_free_rate`` table has not been backfilled — callers (idle-cash accounting)
        then fall back to the documented annual-average path.
        """
        key = "risk_free_rate"
        if key not in self._cache:
            df = self._store.query("risk_free_rate", start=self._start, end=self._end)
            self._cache[key] = (
                (df["rate"].astype(float) / 100.0).rename("risk_free_rate")
                if not df.empty
                else pd.Series(dtype=float, name="risk_free_rate")
            )
        return self._cache[key]  # type: ignore[return-value]

    def recession_prob(self) -> pd.Series:
        """Smoothed US recession probability (FRED: RECPROUSM156N), 0–100, daily."""
        key = "recession_prob"
        if key not in self._cache:
            df = self._store.query("recession_prob", start=self._start, end=self._end)
            self._cache[key] = (
                df["prob"].astype(float)
                if not df.empty
                else pd.Series(dtype=float, name="prob")
            )
        return self._cache[key]  # type: ignore[return-value]

    def copper_gold_ratio(self) -> pd.Series:
        """Copper/gold ratio 12-week momentum, z-scored.

        Captures global growth expectations vs. safe-haven demand.
        3-6 month documented lead from copper/gold reversals to BTC trend
        changes (Chen, Stanford, J Alternative Investments).

        Construction: weekly Friday-sampled ratio momentum, 104-week z-score.
        Returns tanh-squashed values in (-1, +1).
        """
        key = "copper_gold_ratio"
        if key not in self._cache:
            df = self._store.query(
                "commodity_prices", start=self._start, end=self._end
            )
            if df.empty or "copper" not in df.columns or "gold" not in df.columns:
                self._cache[key] = pd.Series(dtype=float, name="copper_gold_ratio")
            else:
                # Convert string date index to DatetimeIndex for resampling
                df.index = pd.to_datetime(df.index)
                ratio = df["copper"] / df["gold"]
                # Resample to weekly (Friday) to match rebalance cadence
                ratio_weekly = ratio.resample("W-FRI").last().dropna()
                # 12-week momentum (matches documented 3-6mo lead time)
                ratio_mom = ratio_weekly.pct_change(12)
                # 2-year (104-week) z-score baseline
                self._cache[key] = z_score_normalize(
                    ratio_mom, window=104
                ).rename("copper_gold_ratio")
        return self._cache[key]  # type: ignore[return-value]

    def credit_spread(self) -> pd.Series:
        """HY OAS credit spread signal, z-scored and inverted.

        Blends 10-year percentile rank with 4-week change z-score.
        Inverted: tight spreads (low OAS) = bullish, wide = bearish.
        Lee (2026, European Financial Management): state-dependent BTC-credit
        relationship; BTC bottoms 3-6 months after widening begins.

        Returns tanh-squashed values in (-1, +1).
        Positive = tight (risk-on), negative = wide (risk-off).
        """
        key = "credit_spread_signal"
        if key not in self._cache:
            df = self._store.query(
                "credit_spread", start=self._start, end=self._end
            )
            if df.empty or "oas" not in df.columns:
                self._cache[key] = pd.Series(dtype=float, name="credit_spread")
            else:
                # Convert string date index to DatetimeIndex for resampling
                df.index = pd.to_datetime(df.index)
                oas = df["oas"].astype(float)
                # Resample to weekly (Friday)
                oas_weekly = oas.resample("W-FRI").last().dropna()
                # 10-year (520-week) percentile rank -- long-term context
                hy_percentile = oas_weekly.rolling(
                    520, min_periods=52
                ).rank(pct=True)
                # 4-week change, z-scored over 2-year window
                hy_change_z = z_score_normalize(oas_weekly.diff(4), window=104)
                # Inverted composite: tight = positive, wide = negative
                # 0.5/0.5 blend (literature-derived from Lee 2026)
                composite = -0.5 * hy_percentile - 0.5 * hy_change_z
                self._cache[key] = z_score_normalize(
                    composite, window=104
                ).rename("credit_spread")
        return self._cache[key]  # type: ignore[return-value]

    # ------------------------------------------------------------------
    # Derived features
    # ------------------------------------------------------------------

    def log_returns(self, symbol: str, horizon: int = 1) -> pd.Series:
        """Log returns over *horizon* days: ``ln(close_t / close_{t-horizon})``.

        Parameters
        ----------
        symbol:
            Asset ticker.
        horizon:
            Look-back in calendar days (1 = daily, 7 = weekly, etc.).
        """
        c = self.close(symbol)
        if c.empty:
            return pd.Series(dtype=float, name=f"log_ret_{horizon}d")
        return np.log(c / c.shift(horizon)).rename(f"log_ret_{horizon}d")

    def parkinson_vol(self, symbol: str, window: int = 21) -> pd.Series:
        """Annualized Parkinson volatility for *symbol*.

        Formula: σ²_daily = (1 / (4 × ln(2))) × (ln(H / L))²
        Annualized: sqrt(mean(σ²_daily, window) × 252)

        Parkinson is ~5× more efficient than close-to-close vol for 24/7
        assets because it captures intra-day range information.

        Parameters
        ----------
        symbol:
            Asset ticker.
        window:
            Rolling window in days (default: 21).
        """
        ohlcv = self.ohlcv(symbol)
        if ohlcv.empty or "high" not in ohlcv.columns or "low" not in ohlcv.columns:
            return pd.Series(dtype=float, name="parkinson_vol")

        daily_var = (1.0 / (4.0 * np.log(2))) * (
            np.log(ohlcv["high"] / ohlcv["low"]) ** 2
        )
        ann_vol = np.sqrt(
            daily_var.rolling(window, min_periods=max(window // 2, 5)).mean() * 252
        )
        return ann_vol.rename("parkinson_vol")

    def price_panel(self) -> pd.DataFrame:
        """Wide close-price DataFrame: rows=dates, columns=symbols.

        Used for cross-sectional signals (XSMOM, breadth). Symbols with no
        data appear as all-NaN columns.
        """
        key = "_price_panel"
        if key not in self._cache:
            self._bulk_load_ohlcv()  # single SQL round-trip for all symbols
            self._cache[key] = pd.DataFrame(
                {sym: self.close(sym) for sym in self._symbols}
            )
        return self._cache[key]  # type: ignore[return-value]

    def log_returns_panel(self, horizon: int = 1) -> pd.DataFrame:
        """Wide log-returns DataFrame: rows=dates, columns=symbols.

        Parameters
        ----------
        horizon:
            Look-back in calendar days.
        """
        key = f"_log_returns_panel_{horizon}"
        if key not in self._cache:
            self._bulk_load_ohlcv()  # single SQL round-trip for all symbols
            self._cache[key] = pd.DataFrame(
                {sym: self.log_returns(sym, horizon) for sym in self._symbols}
            )
        return self._cache[key]  # type: ignore[return-value]

    def breadth(self, ma_window: int = 50) -> pd.Series:
        """Fraction of universe assets trading above their *ma_window*-day MA.

        Returns a daily Series in [0, 1]. Apply ``z_score_normalize`` in
        the book before using as a signal.

        Parameters
        ----------
        ma_window:
            Moving-average period. TFL uses 50, TFS uses 20.
        """
        panel = self.price_panel()
        ma = panel.rolling(ma_window, min_periods=max(ma_window // 2, 10)).mean()
        above = (panel > ma).mean(axis=1)
        return above.rename(f"breadth_{ma_window}d")

    def parkinson_vol_panel(self, window: int = 21) -> pd.DataFrame:
        """Wide Parkinson vol DataFrame: rows=dates, columns=symbols.

        Cached per window size. Useful for pipeline_v4 which needs vol
        for all trading_symbols at each rebalance date.
        """
        key = f"_parkinson_vol_panel_{window}"
        if key not in self._cache:
            self._bulk_load_ohlcv()  # parkinson_vol needs high/low from ohlcv
            self._cache[key] = pd.DataFrame(
                {sym: self.parkinson_vol(sym, window) for sym in self._symbols}
            )
        return self._cache[key]  # type: ignore[return-value]

    def realized_vol(self, symbol: str, window: int = 21) -> pd.Series:
        """Annualized 5-minute realized volatility for *symbol*, on the 252 clock.

        Reads the precomputed ``realized_vol`` table (``rv_5m`` =
        ``sqrt(mean(daily realized variance, 21d) * 365)``; Andersen-Bollerslev RV
        from 5-minute log returns — see ``src/data/lake/refine.py``). The stored
        value is annualized on the 365-day crypto clock; this accessor rescales by
        ``sqrt(252/365)`` so it is a drop-in, leverage-neutral replacement for
        ``parkinson_vol`` (which annualizes on 252). Where ``rv_5m`` is missing for
        a ``(symbol, date)``, falls back to Parkinson vol so the series has no extra
        gaps beyond Parkinson's own warm-up.

        Only ``window == 21`` is supported: ``rv_5m`` is already a 21-day rolling
        annualized vol; other windows would require re-rolling the raw daily
        variance, which is not stored. Fail fast rather than silently return 21d.
        """
        if window != 21:
            raise NotImplementedError(
                "realized_vol supports window=21 only (the precomputed rv_5m series); "
                f"got window={window}. Extend src/data/lake/refine.py for other windows."
            )
        key = f"realized_vol_{symbol}_{window}"
        if key not in self._cache:
            pk = self.parkinson_vol(symbol, window)  # fallback + warm-up semantics
            df = self._store.query(
                "realized_vol", symbol=symbol, start=self._start, end=self._end
            )
            if df.empty or "rv_5m" not in df.columns:
                out = pk
            else:
                rv = df["rv_5m"].astype(float) * np.sqrt(252.0 / 365.0)
                out = rv.combine_first(pk)  # rv where present, parkinson where gapped
            self._cache[key] = out.rename("realized_vol")
        return self._cache[key]  # type: ignore[return-value]

    def realized_vol_panel(self, window: int = 21) -> pd.DataFrame:
        """Wide realized-vol DataFrame: rows=dates, columns=symbols.

        Mirrors ``parkinson_vol_panel``; cached per window. Parkinson fallback
        inside ``realized_vol`` needs OHLCV, so pre-warm it.
        """
        key = f"_realized_vol_panel_{window}"
        if key not in self._cache:
            self._bulk_load_ohlcv()
            self._cache[key] = pd.DataFrame(
                {sym: self.realized_vol(sym, window) for sym in self._symbols}
            )
        return self._cache[key]  # type: ignore[return-value]

    def funding_rate_panel(self) -> pd.DataFrame:
        """Wide funding rate DataFrame: rows=dates, columns=symbols.

        Each cell is the raw daily funding rate (not annualized).
        Symbols with no funding data appear as all-NaN columns.
        """
        key = "_funding_rate_panel"
        if key not in self._cache:
            self._bulk_load_single_col("funding_rate", "rate", "funding_rate")
            self._cache[key] = pd.DataFrame(
                {sym: self.funding_rate(sym) for sym in self._symbols}
            )
        return self._cache[key]  # type: ignore[return-value]

    def open_interest_panel(self) -> pd.DataFrame:
        """Wide open interest DataFrame: rows=dates, columns=symbols."""
        key = "_open_interest_panel"
        if key not in self._cache:
            self._bulk_load_single_col("open_interest", "oi", "open_interest")
            self._cache[key] = pd.DataFrame(
                {sym: self.open_interest(sym) for sym in self._symbols}
            )
        return self._cache[key]  # type: ignore[return-value]

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def warmup_panels(self, horizons: list[int] | None = None) -> None:
        """Pre-populate panel caches for thread-safe parallel access.

        Call this before spawning threads that read from FeatureStore to
        ensure all panel caches are populated (single-threaded) so
        concurrent readers never trigger concurrent first-writes.
        """
        if horizons is None:
            horizons = [1, 7, 14, 21, 63]
        self.price_panel()
        for h in horizons:
            self.log_returns_panel(horizon=h)
        self.parkinson_vol_panel(window=21)
        self.funding_rate_panel()
        self.open_interest_panel()

    def clear_cache(self) -> None:
        """Discard all cached data (forces re-query on next access)."""
        self._cache.clear()
