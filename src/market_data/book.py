"""Top-of-book maintenance from Binance bookTicker updates."""

from __future__ import annotations

import threading
import time
from typing import Any, Optional

import structlog

from src.models.domain import MarketSnapshot

logger = structlog.get_logger(__name__)


class OrderBookTop:
    """Thread-safe best-bid / best-ask tracker.

    Receives raw bookTicker dicts from the WebSocket client and
    maintains the current top-of-book state.  Callers retrieve a
    frozen :class:`MarketSnapshot` via :meth:`snapshot`.
    """

    def __init__(self, symbol: str) -> None:
        self._symbol = symbol
        self._lock = threading.Lock()

        self._best_bid: float = 0.0
        self._best_ask: float = 0.0
        self._best_bid_qty: float = 0.0
        self._best_ask_qty: float = 0.0
        self._last_update: float = 0.0

    # ------------------------------------------------------------------
    # Update
    # ------------------------------------------------------------------

    def update(self, data: dict[str, Any]) -> Optional[MarketSnapshot]:
        """Apply a bookTicker message and return the resulting snapshot.

        Parameters
        ----------
        data:
            Raw bookTicker dict with keys ``b``, ``B``, ``a``, ``A``
            (best bid price, bid qty, best ask price, ask qty).

        Returns
        -------
        MarketSnapshot or None if the update is invalid.
        """
        try:
            bid = float(data["b"])
            ask = float(data["a"])
            bid_qty = float(data["B"])
            ask_qty = float(data["A"])
        except (KeyError, ValueError, TypeError) as exc:
            logger.warning("book.invalid_update", error=str(exc), data=data)
            return None

        if bid <= 0.0 or ask <= 0.0 or ask < bid:
            logger.warning(
                "book.nonsensical_prices",
                bid=bid,
                ask=ask,
            )
            return None

        now = time.time()

        with self._lock:
            self._best_bid = bid
            self._best_ask = ask
            self._best_bid_qty = bid_qty
            self._best_ask_qty = ask_qty
            self._last_update = now

            return self._build_snapshot()

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def snapshot(self) -> Optional[MarketSnapshot]:
        """Return the current top-of-book as a frozen snapshot, or None if unset."""
        with self._lock:
            if self._last_update == 0.0:
                return None
            return self._build_snapshot()

    @property
    def mid_price(self) -> float:
        with self._lock:
            if self._best_bid == 0.0 or self._best_ask == 0.0:
                return 0.0
            return (self._best_bid + self._best_ask) / 2.0

    @property
    def spread_bps(self) -> float:
        with self._lock:
            return self._spread_bps()

    @property
    def last_update(self) -> float:
        with self._lock:
            return self._last_update

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _build_snapshot(self) -> MarketSnapshot:
        """Must be called while holding ``self._lock``."""
        mid = (self._best_bid + self._best_ask) / 2.0
        return MarketSnapshot(
            symbol=self._symbol,
            best_bid=self._best_bid,
            best_ask=self._best_ask,
            best_bid_qty=self._best_bid_qty,
            best_ask_qty=self._best_ask_qty,
            mid_price=mid,
            spread_bps=self._spread_bps(),
            timestamp=self._last_update,
        )

    def _spread_bps(self) -> float:
        """Calculate spread in basis points.  Must hold lock."""
        if self._best_bid == 0.0 or self._best_ask == 0.0:
            return 0.0
        mid = (self._best_bid + self._best_ask) / 2.0
        if mid == 0.0:
            return 0.0
        return ((self._best_ask - self._best_bid) / mid) * 10_000.0
