"""Domain models for the BTC/USDT scalper."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Optional

from src.models.enums import ExitReason, Side, SignalType


class ConnectionState(str, Enum):
    DISCONNECTED = "DISCONNECTED"
    CONNECTING = "CONNECTING"
    CONNECTED = "CONNECTED"
    RECONNECTING = "RECONNECTING"
    CLOSED = "CLOSED"


@dataclass(frozen=True, slots=True)
class MarketSnapshot:
    """Point-in-time view of top-of-book state."""

    symbol: str
    best_bid: float
    best_ask: float
    best_bid_qty: float
    best_ask_qty: float
    mid_price: float
    spread_bps: float
    timestamp: float  # epoch seconds
    is_stale: bool = False


@dataclass(frozen=True, slots=True)
class AggTrade:
    """A single aggregated trade event."""

    price: float
    qty: float
    is_buyer_maker: bool
    timestamp: float  # epoch seconds
    trade_id: int = 0


@dataclass(frozen=True, slots=True)
class FeatureSnapshot:
    """Computed features at a point in time."""

    spread_bps: float
    momentum: float
    imbalance: float
    volatility: float
    micro_impulse: float
    timestamp: float = field(default_factory=time.time)

    @property
    def is_valid(self) -> bool:
        """Check that no feature is NaN."""
        import math

        return not any(
            math.isnan(v)
            for v in (
                self.spread_bps,
                self.momentum,
                self.imbalance,
                self.volatility,
                self.micro_impulse,
            )
        )


@dataclass(frozen=True, slots=True)
class Signal:
    """Output of the signal engine evaluation."""

    signal_type: SignalType
    confidence: float
    features: FeatureSnapshot
    timestamp: float
    reason: str = ""


@dataclass(frozen=True, slots=True)
class TradeIntent:
    """A candidate trade before sizing and risk approval."""

    signal: Signal
    side: Side
    symbol: str
    entry_price: float
    stop_price: float
    take_profit_price: float
    candidate_size: float
    max_hold_s: float
    slippage_tolerance: float
    timestamp: float = field(default_factory=time.time)


@dataclass(slots=True)
class SizedIntent:
    """A trade intent after position sizing, pending risk approval."""

    trade_intent: TradeIntent
    final_size_base: float
    final_size_quote: float
    sizing_factors: Dict[str, Any]
    risk_approved: bool = False
    reject_reason: Optional[str] = None
