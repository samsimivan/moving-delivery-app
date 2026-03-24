"""Ring buffer of recent aggregated trade events."""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any, Optional

import structlog

from src.models.domain import AggTrade

logger = structlog.get_logger(__name__)


class TradeBuffer:
    """Thread-safe ring buffer that stores recent :class:`AggTrade` events.

    Old trades are lazily evicted when they exceed *max_age_s*.
    """

    def __init__(self, max_age_s: float = 60.0, max_size: int = 50_000) -> None:
        self._max_age_s = max_age_s
        self._max_size = max_size
        self._buffer: deque[AggTrade] = deque(maxlen=max_size)
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # Mutation
    # ------------------------------------------------------------------

    def add_trade(self, data: dict[str, Any]) -> Optional[AggTrade]:
        """Parse a raw aggTrade dict and append to the buffer.

        Parameters
        ----------
        data:
            Raw Binance aggTrade message with keys ``p`` (price), ``q`` (qty),
            ``m`` (is_buyer_maker), ``T`` (trade time ms), ``a`` (agg trade id).

        Returns
        -------
        The parsed :class:`AggTrade`, or ``None`` on invalid input.
        """
        try:
            trade = AggTrade(
                price=float(data["p"]),
                qty=float(data["q"]),
                is_buyer_maker=bool(data["m"]),
                timestamp=int(data["T"]) / 1000.0,
                trade_id=int(data.get("a", 0)),
            )
        except (KeyError, ValueError, TypeError) as exc:
            logger.warning("trade_buffer.invalid_trade", error=str(exc), data=data)
            return None

        with self._lock:
            self._buffer.append(trade)
            self._evict_old()

        return trade

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def get_trades_in_window(self, seconds: float) -> list[AggTrade]:
        """Return trades from the last *seconds* seconds."""
        cutoff = time.time() - seconds
        with self._lock:
            self._evict_old()
            return [t for t in self._buffer if t.timestamp >= cutoff]

    def get_signed_volume(self, seconds: float) -> float:
        """Net signed volume in the window: buy volume minus sell volume.

        Buy trades (taker buys) have ``is_buyer_maker=False``.
        """
        trades = self.get_trades_in_window(seconds)
        volume = 0.0
        for t in trades:
            if t.is_buyer_maker:
                volume -= t.qty  # seller-initiated
            else:
                volume += t.qty  # buyer-initiated
        return volume

    def get_trade_count(self, seconds: float) -> int:
        """Number of trades in the last *seconds* seconds."""
        return len(self.get_trades_in_window(seconds))

    def get_total_volume(self, seconds: float) -> float:
        """Total (unsigned) volume in the window."""
        return sum(t.qty for t in self.get_trades_in_window(seconds))

    def get_buy_sell_volumes(self, seconds: float) -> tuple[float, float]:
        """Return ``(buy_volume, sell_volume)`` in the window.

        Buy = taker buys (is_buyer_maker=False).
        """
        trades = self.get_trades_in_window(seconds)
        buy_vol = 0.0
        sell_vol = 0.0
        for t in trades:
            if t.is_buyer_maker:
                sell_vol += t.qty
            else:
                buy_vol += t.qty
        return buy_vol, sell_vol

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._buffer)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _evict_old(self) -> None:
        """Remove trades older than max_age_s from the front. Must hold lock."""
        cutoff = time.time() - self._max_age_s
        while self._buffer and self._buffer[0].timestamp < cutoff:
            self._buffer.popleft()
