"""Market-wide data expansion: stablecoin supply and crypto-macro conditioners.

Both via the free CoinMetrics Community API (verified 2026-06-27):
* Stablecoin circulating supply (USDT/USDC ``SplyCur``) — liquidity / dry-powder.
* Crypto-macro: BTC market cap + a within-universe BTC-dominance PROXY
  (``CapMrktEstUSD`` summed across the 18 assets) + ETH/BTC price ratio.

NOTE on dominance: true all-market dominance/total-mcap history is paid
(CoinGecko PRO). ``btc_dominance_proxy`` is BTC's share of the 18-asset universe
market cap — a defensible free proxy for the BTC-vs-alts rotation regime, not the
literal market figure. Labeled as such in the schema and report.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

import httpx
import pandas as pd

from src.config import DB_PATH, DEFAULT_SYMBOLS
from src.data.store import DataStore

log = logging.getLogger(__name__)

_BASE_URL = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"
_PAGE_SIZE = 10000
STABLES = {"usdt": "USDT", "usdc": "USDC"}


def _paginate(assets: list[str], metric: str, start: str, end: str) -> pd.DataFrame:
    rows: list[dict] = []
    params: dict = {"assets": ",".join(assets), "metrics": metric, "frequency": "1d",
                    "start_time": start, "end_time": end, "page_size": _PAGE_SIZE}
    while True:
        resp = httpx.get(_BASE_URL, params=params, timeout=60)
        resp.raise_for_status()
        payload = resp.json()
        rows.extend(payload.get("data", []))
        token = payload.get("next_page_token")
        if not token:
            break
        params["next_page_token"] = token
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["time"]).dt.strftime("%Y-%m-%d")
    df["value"] = pd.to_numeric(df[metric], errors="coerce")
    return df[["asset", "date", "value"]].dropna(subset=["value"])


def expand_stablecoins(db_path=None, start: str = "2018-01-01", end: str | None = None) -> int:
    """Fetch USDT/USDC circulating supply -> stablecoin_supply (market-wide)."""
    db_path = db_path or DB_PATH
    end = end or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    df = _paginate(list(STABLES), "SplyCur", start, end)
    if df.empty:
        log.warning("stablecoins: no data returned")
        return 0
    wide = df.pivot_table(index="date", columns="asset", values="value", aggfunc="last")
    wide = wide.rename(columns={"usdt": "usdt", "usdc": "usdc"})
    for c in ("usdt", "usdc"):
        if c not in wide.columns:
            wide[c] = pd.NA
    wide["total"] = wide[["usdt", "usdc"]].sum(axis=1, min_count=1)
    wide = wide.dropna(subset=["total"]).reset_index()
    wide["source"] = "coinmetrics"
    store = DataStore(db_path)
    try:
        n = store.upsert("stablecoin_supply", wide[["date", "usdt", "usdc", "total", "source"]])
    finally:
        store.close()
    log.info("stablecoin_supply: %d rows (%s..%s)", n, wide["date"].min(), wide["date"].max())
    return n


def expand_crypto_macro(db_path=None, start: str = "2019-01-01", end: str | None = None) -> int:
    """BTC mcap + within-universe dominance proxy + ETH/BTC -> crypto_macro."""
    db_path = db_path or DB_PATH
    end = end or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    assets = [s.lower() for s in DEFAULT_SYMBOLS]
    mcap = _paginate(assets, "CapMrktEstUSD", start, end)
    if mcap.empty:
        log.warning("crypto_macro: no mcap data")
        return 0
    total = mcap.groupby("date")["value"].sum().rename("universe_mcap")
    btc = mcap[mcap["asset"] == "btc"].set_index("date")["value"].rename("btc_mcap_usd")
    macro = pd.concat([btc, total], axis=1).dropna(subset=["universe_mcap"])
    macro["btc_dominance_proxy"] = macro["btc_mcap_usd"] / macro["universe_mcap"]

    # ETH/BTC ratio from existing daily closes in the store.
    store = DataStore(db_path)
    try:
        closes = store.query_bulk("ohlcv_spot", ["BTC", "ETH"], columns=["close"])
        btc_c = closes.get("BTC", pd.DataFrame()).get("close")
        eth_c = closes.get("ETH", pd.DataFrame()).get("close")
        if btc_c is not None and eth_c is not None:
            ratio = (eth_c / btc_c).rename("eth_btc")
            macro = macro.join(ratio, how="left")
        else:
            macro["eth_btc"] = pd.NA

        macro = macro.reset_index().rename(columns={"index": "date"})
        macro["source"] = "coinmetrics"
        out = macro[["date", "btc_mcap_usd", "btc_dominance_proxy", "eth_btc", "source"]]
        n = store.upsert("crypto_macro", out)
    finally:
        store.close()
    log.info("crypto_macro: %d rows (%s..%s), latest dominance_proxy=%.3f",
             n, out["date"].min(), out["date"].max(), float(out["btc_dominance_proxy"].iloc[-1]))
    return n
