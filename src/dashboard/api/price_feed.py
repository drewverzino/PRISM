"""Live price feed via Coinbase Advanced Trade WebSocket.

Connects to wss://advanced-trade-ws.coinbase.com and subscribes to the
ticker channel for BTC-USD, ETH-USD, SOL-USD, AVAX-USD, LINK-USD.

No authentication required for public market data channels.

The feed maintains a dict of latest prices that the dashboard WebSocket
reads on each tick to compute mark-to-market NAV and unrealized P&L.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Optional

import websockets
from websockets.exceptions import ConnectionClosed

log = logging.getLogger(__name__)

COINBASE_WS_URL = "wss://advanced-trade-ws.coinbase.com"

# Map our internal symbols to Coinbase product IDs.
# All 18 universe assets that trade on Coinbase Advanced Trade.
# RUNE and INJ may not be available — they are included optimistically
# and will simply receive no price updates if Coinbase ignores them.
PRODUCT_IDS = {
    "BTC-USD": "BTC",
    "ETH-USD": "ETH",
    "SOL-USD": "SOL",
    "AVAX-USD": "AVAX",
    "LINK-USD": "LINK",
    "XRP-USD": "XRP",
    "DOT-USD": "DOT",
    "DOGE-USD": "DOGE",
    "LTC-USD": "LTC",
    "ADA-USD": "ADA",
    "BCH-USD": "BCH",
    "UNI-USD": "UNI",
    "NEAR-USD": "NEAR",
    "AAVE-USD": "AAVE",
    "FIL-USD": "FIL",
    "ICP-USD": "ICP",
    "RUNE-USD": "RUNE",
    "INJ-USD": "INJ",
}

SUBSCRIBE_MSG = {
    "type": "subscribe",
    "product_ids": list(PRODUCT_IDS.keys()),
    "channel": "ticker",
}


class PriceFeed:
    """Manages a live WebSocket connection to Coinbase for price data.

    Usage::

        feed = PriceFeed()
        asyncio.create_task(feed.run())  # starts in background
        prices = feed.get_prices()       # {"BTC": 84500.0, "ETH": 3200.0, ...}
    """

    def __init__(self) -> None:
        self._prices: dict[str, float] = {}
        self._last_update: dict[str, float] = {}  # symbol -> unix timestamp
        self._connected = False
        self._running = False

    @property
    def connected(self) -> bool:
        return self._connected

    def get_prices(self) -> dict[str, float]:
        """Return latest prices. Keys are internal symbols (BTC, ETH, ...)."""
        return dict(self._prices)

    def get_price(self, symbol: str) -> Optional[float]:
        return self._prices.get(symbol)

    def get_last_update_time(self) -> Optional[float]:
        """Return the most recent update timestamp, or None if no data."""
        if not self._last_update:
            return None
        return max(self._last_update.values())

    async def run(self) -> None:
        """Connect and stream prices forever, with auto-reconnect."""
        self._running = True
        while self._running:
            try:
                await self._connect_and_stream()
            except Exception as exc:
                log.warning("Price feed error: %s. Reconnecting in 5s...", exc)
                self._connected = False
                await asyncio.sleep(5)

    async def stop(self) -> None:
        self._running = False

    async def _connect_and_stream(self) -> None:
        log.info("Connecting to Coinbase WebSocket at %s", COINBASE_WS_URL)
        async with websockets.connect(
            COINBASE_WS_URL,
            ping_interval=20,
            ping_timeout=10,
            close_timeout=5,
        ) as ws:
            # Subscribe to ticker channel
            await ws.send(json.dumps(SUBSCRIBE_MSG))
            self._connected = True
            log.info("Subscribed to ticker for %s", list(PRODUCT_IDS.keys()))

            async for raw_msg in ws:
                if not self._running:
                    break
                try:
                    msg = json.loads(raw_msg)
                    self._handle_message(msg)
                except (json.JSONDecodeError, KeyError, ValueError) as exc:
                    log.debug("Ignoring malformed message: %s", exc)

        self._connected = False

    def _handle_message(self, msg: dict) -> None:
        """Parse a Coinbase ticker message and update prices."""
        channel = msg.get("channel")
        if channel != "ticker":
            return

        events = msg.get("events", [])
        for event in events:
            tickers = event.get("tickers", [])
            for ticker in tickers:
                product_id = ticker.get("product_id")
                price_str = ticker.get("price")
                if product_id in PRODUCT_IDS and price_str:
                    symbol = PRODUCT_IDS[product_id]
                    self._prices[symbol] = float(price_str)
                    self._last_update[symbol] = time.time()


# Singleton instance — shared across the app
_feed: Optional[PriceFeed] = None


def get_price_feed() -> PriceFeed:
    """Get the singleton PriceFeed instance."""
    global _feed
    if _feed is None:
        _feed = PriceFeed()
    return _feed
