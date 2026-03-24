"""Async WebSocket client for Binance bookTicker and aggTrade streams."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Awaitable, Callable, Optional

import structlog
import websockets
from websockets.asyncio.client import ClientConnection

from src.models.domain import ConnectionState

logger = structlog.get_logger(__name__)

# Type alias for async callbacks
AsyncCallback = Callable[[dict[str, Any]], Awaitable[None]]


class BinanceWebSocketClient:
    """Manages a combined Binance WebSocket stream with automatic reconnection.

    Connects to bookTicker and aggTrade streams for a given symbol via the
    combined stream endpoint.  Dispatches parsed messages to async callbacks
    and tracks connection health.
    """

    def __init__(
        self,
        symbol: str,
        base_ws_url: str,
        on_book_ticker: AsyncCallback,
        on_agg_trade: AsyncCallback,
        stale_threshold_ms: int = 3000,
        reconnect_delay: float = 1.0,
        max_reconnect_delay: float = 30.0,
        backoff_factor: float = 2.0,
    ) -> None:
        self.symbol = symbol
        self.base_ws_url = base_ws_url.rstrip("/")
        self._on_book_ticker = on_book_ticker
        self._on_agg_trade = on_agg_trade

        # Reconnection parameters
        self._reconnect_delay = reconnect_delay
        self._max_reconnect_delay = max_reconnect_delay
        self._backoff_factor = backoff_factor

        # Stale detection
        self._stale_threshold_ms = stale_threshold_ms
        self._last_message_time: float = 0.0

        # Connection state
        self._state = ConnectionState.DISCONNECTED
        self._ws: Optional[ClientConnection] = None
        self._running = False
        self._connect_task: Optional[asyncio.Task[None]] = None

        # Build combined stream URL
        sym = symbol.lower()
        self._url = f"{self.base_ws_url}/{sym}@bookTicker/{sym}@aggTrade"

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def state(self) -> ConnectionState:
        return self._state

    @property
    def last_message_time(self) -> float:
        return self._last_message_time

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def connect(self) -> None:
        """Start the WebSocket connection loop with automatic reconnection.

        This coroutine runs until :meth:`close` is called.  On each
        disconnect it waits with exponential backoff before retrying.
        """
        self._running = True
        current_delay = self._reconnect_delay

        while self._running:
            try:
                self._state = ConnectionState.CONNECTING
                logger.info(
                    "ws.connecting",
                    url=self._url,
                    symbol=self.symbol,
                )

                async with websockets.connect(
                    self._url,
                    ping_interval=20,
                    ping_timeout=10,
                    close_timeout=5,
                ) as ws:
                    self._ws = ws
                    self._state = ConnectionState.CONNECTED
                    current_delay = self._reconnect_delay  # reset on success
                    logger.info(
                        "ws.connected",
                        symbol=self.symbol,
                    )

                    await self._handle_messages(ws)

            except websockets.ConnectionClosedError as exc:
                logger.warning(
                    "ws.connection_closed",
                    symbol=self.symbol,
                    code=exc.code,
                    reason=exc.reason,
                )
            except websockets.InvalidURI as exc:
                logger.error("ws.invalid_uri", url=self._url, error=str(exc))
                self._state = ConnectionState.CLOSED
                return
            except OSError as exc:
                logger.warning(
                    "ws.os_error",
                    symbol=self.symbol,
                    error=str(exc),
                )
            except asyncio.CancelledError:
                logger.info("ws.cancelled", symbol=self.symbol)
                break
            except Exception:
                logger.exception("ws.unexpected_error", symbol=self.symbol)
            finally:
                self._ws = None

            if not self._running:
                break

            # Exponential backoff
            self._state = ConnectionState.RECONNECTING
            logger.info(
                "ws.reconnecting",
                symbol=self.symbol,
                delay_s=current_delay,
            )
            await asyncio.sleep(current_delay)
            current_delay = min(current_delay * self._backoff_factor, self._max_reconnect_delay)

        self._state = ConnectionState.CLOSED
        logger.info("ws.loop_exited", symbol=self.symbol)

    async def _handle_messages(self, ws: ClientConnection) -> None:
        """Read messages from *ws*, parse JSON, and dispatch to callbacks."""
        async for raw in ws:
            if not self._running:
                break

            now = time.time()
            self._last_message_time = now

            try:
                data: dict[str, Any] = json.loads(raw)
            except (json.JSONDecodeError, TypeError) as exc:
                logger.warning(
                    "ws.parse_error",
                    symbol=self.symbol,
                    error=str(exc),
                    raw=str(raw)[:200],
                )
                continue

            # Binance combined stream wraps payload in {"stream": ..., "data": ...}
            # but the bare multi-stream endpoint sends flat messages.
            event_type = data.get("e")

            try:
                if event_type == "bookTicker":
                    await self._on_book_ticker(data)
                elif event_type == "aggTrade":
                    await self._on_agg_trade(data)
                else:
                    logger.debug(
                        "ws.unknown_event",
                        symbol=self.symbol,
                        event_type=event_type,
                    )
            except Exception:
                logger.exception(
                    "ws.callback_error",
                    symbol=self.symbol,
                    event_type=event_type,
                )

    def is_stale(self) -> bool:
        """Return ``True`` if no message has been received within the stale threshold."""
        if self._last_message_time == 0.0:
            # Never received a message — not yet stale (still connecting).
            return False
        elapsed_ms = (time.time() - self._last_message_time) * 1000.0
        return elapsed_ms > self._stale_threshold_ms

    async def close(self) -> None:
        """Gracefully shut down the WebSocket connection and stop the loop."""
        logger.info("ws.closing", symbol=self.symbol)
        self._running = False

        if self._ws is not None:
            try:
                await self._ws.close()
            except Exception:
                logger.debug("ws.close_error", symbol=self.symbol, exc_info=True)

        self._state = ConnectionState.CLOSED
        logger.info("ws.closed", symbol=self.symbol)
