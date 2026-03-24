"""Transforms raw signals into structured TradeIntent objects."""

from __future__ import annotations

import time

import structlog

from src.models.domain import MarketSnapshot, Signal, TradeIntent
from src.models.enums import Side, SignalType

logger = structlog.get_logger(__name__)


class IntentBuilder:
    """Builds a TradeIntent from a Signal and current market state.

    Computes entry price, stop, take profit, and candidate size
    based on risk parameters. Only builds for LONG_ENTRY signals.
    """

    def __init__(self, config) -> None:
        self.symbol = config.exchange.symbol
        self.hard_stop_pct = config.loss_defense.hard_stop_pct / 100.0
        self.tp_trigger_pct = config.profit_protection.lock_step2_trigger_pct / 100.0
        self.max_hold_s = config.loss_defense.max_hold_time_s
        self.slippage_tolerance_bps = config.execution.slippage_tolerance_bps
        self.price_offset_bps = config.execution.price_offset_bps
        self.risk_per_trade_pct = config.sizing.risk_per_trade_pct / 100.0

    def build(self, signal: Signal, market: MarketSnapshot) -> TradeIntent | None:
        """Build a TradeIntent from a signal, or return None if no action."""
        if signal.signal_type != SignalType.LONG_ENTRY:
            return None

        if market.best_bid <= 0 or market.best_ask <= 0:
            logger.warning("intent.invalid_market", bid=market.best_bid, ask=market.best_ask)
            return None

        # Entry: place limit at best_bid + small offset to improve fill chance
        offset = market.best_bid * (self.price_offset_bps / 10_000.0)
        entry_price = market.best_bid + offset

        # Stop: entry minus hard_stop_pct
        stop_price = entry_price * (1.0 - self.hard_stop_pct)

        # Take profit: entry plus TP trigger pct
        tp_price = entry_price * (1.0 + self.tp_trigger_pct)

        # Candidate size: risk_amount / stop_distance (raw, before sizer adjustments)
        stop_distance = entry_price - stop_price
        if stop_distance <= 0:
            logger.warning("intent.zero_stop_distance")
            return None

        # Use a placeholder balance of 10000 for candidate size — real sizing comes later
        candidate_size = (10000.0 * self.risk_per_trade_pct) / stop_distance

        intent = TradeIntent(
            signal=signal,
            side=Side.BUY,
            symbol=self.symbol,
            entry_price=entry_price,
            stop_price=stop_price,
            take_profit_price=tp_price,
            candidate_size=candidate_size,
            max_hold_s=self.max_hold_s,
            slippage_tolerance=self.slippage_tolerance_bps,
            timestamp=time.time(),
        )

        logger.info(
            "intent.built",
            entry=entry_price,
            stop=stop_price,
            tp=tp_price,
            size=candidate_size,
            confidence=signal.confidence,
        )
        return intent
