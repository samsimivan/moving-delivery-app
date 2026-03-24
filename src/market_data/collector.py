"""Orchestrates market data components: WebSocket, order book, trade buffer."""

from __future__ import annotations

import asyncio
import time
from typing import Any, Callable, Optional

import structlog

from src.market_data.book import OrderBookTop
from src.market_data.trade_buffer import TradeBuffer
from src.market_data.ws_client import BinanceWebSocketClient
from src.models.domain import MarketSnapshot

logger = structlog.get_logger(__name__)


class MarketDataCollector:
    """Top-level market data orchestrator.

    Wires the WebSocket client to the order book and trade buffer.
    Provides a unified MarketSnapshot and stale detection.
    """

    def __init__(self, config) -> None:
        self.symbol = config.exchange.symbol
        self._config = config

        # Determine URLs
        if config.exchange.testnet:
            ws_url = config.exchange.testnet_ws_url
        else:
            ws_url = config.exchange.prod_ws_url

        self._book = OrderBookTop(self.symbol)
        self._trade_buffer = TradeBuffer(max_age_s=60.0)
        self._last_snapshot: Optional[MarketSnapshot] = None
        self._snapshot_callbacks: list[Callable] = []

        self._ws = BinanceWebSocketClient(
            symbol=self.symbol,
            base_ws_url=ws_url,
            on_book_ticker=self._on_book_ticker,
            on_agg_trade=self._on_agg_trade,
            stale_threshold_ms=config.market_data.stale_threshold_ms,
            reconnect_delay=config.market_data.reconnect_delay_s,
            max_reconnect_delay=config.market_data.max_reconnect_delay_s,
            backoff_factor=config.market_data.reconnect_backoff_factor,
        )

    @property
    def book(self) -> OrderBookTop:
        return self._book

    @property
    def trade_buffer(self) -> TradeBuffer:
        return self._trade_buffer

    def on_snapshot(self, callback: Callable) -> None:
        """Register a callback for new market snapshots."""
        self._snapshot_callbacks.append(callback)

    async def start(self) -> asyncio.Task:
        """Start the WebSocket connection. Returns the connection task."""
        logger.info("collector.starting", symbol=self.symbol)
        task = asyncio.create_task(self._ws.connect())
        return task

    async def stop(self) -> None:
        """Stop the collector gracefully."""
        await self._ws.close()
        logger.info("collector.stopped")

    def snapshot(self) -> Optional[MarketSnapshot]:
        """Get current market snapshot with stale flag."""
        snap = self._book.snapshot()
        if snap is None:
            return None

        # Add stale flag
        is_stale = self._ws.is_stale()
        if is_stale != snap.is_stale:
            from dataclasses import replace
            snap = replace(snap, is_stale=is_stale)

        self._last_snapshot = snap
        return snap

    def is_stale(self) -> bool:
        return self._ws.is_stale()

    async def _on_book_ticker(self, data: dict[str, Any]) -> None:
        """Handle bookTicker update from WebSocket."""
        snap = self._book.update(data)
        if snap is not None:
            for cb in self._snapshot_callbacks:
                try:
                    result = cb(snap)
                    if asyncio.iscoroutine(result):
                        await result
                except Exception:
                    logger.exception("collector.snapshot_callback_error")

    async def _on_agg_trade(self, data: dict[str, Any]) -> None:
        """Handle aggTrade update from WebSocket."""
        self._trade_buffer.add_trade(data)
