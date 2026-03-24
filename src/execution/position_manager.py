"""Position lifecycle management with deterministic state machine."""

from __future__ import annotations

import time
from typing import Any, Optional

import structlog

from src.execution.order_manager import OrderRecord
from src.models.enums import ExitReason, OrderState, PositionState, Side

logger = structlog.get_logger(__name__)


class PositionStateMachine:
    """Deterministic position state transitions."""

    VALID_TRANSITIONS: dict[PositionState, set[PositionState]] = {
        PositionState.FLAT: {PositionState.ENTERING},
        PositionState.ENTERING: {PositionState.OPEN, PositionState.FLAT, PositionState.HALTED},
        PositionState.OPEN: {PositionState.EXITING, PositionState.HALTED},
        PositionState.EXITING: {PositionState.COOLDOWN, PositionState.FLAT, PositionState.HALTED},
        PositionState.COOLDOWN: {PositionState.FLAT, PositionState.HALTED},
        PositionState.HALTED: {PositionState.FLAT},
    }

    @staticmethod
    def can_transition(current: PositionState, target: PositionState) -> bool:
        return target in PositionStateMachine.VALID_TRANSITIONS.get(current, set())


class PositionData:
    """Mutable position tracking data."""

    __slots__ = (
        "symbol", "side", "entry_order_id", "exit_order_id",
        "entry_price", "entry_quantity", "entry_filled",
        "exit_price", "exit_filled",
        "max_favorable_excursion", "max_adverse_excursion",
        "entry_time", "exit_time", "exit_reason",
        "signal_context", "feature_context",
    )

    def __init__(self, symbol: str, side: str) -> None:
        self.symbol = symbol
        self.side = side
        self.entry_order_id: str = ""
        self.exit_order_id: str = ""
        self.entry_price: float = 0.0
        self.entry_quantity: float = 0.0
        self.entry_filled: float = 0.0
        self.exit_price: float = 0.0
        self.exit_filled: float = 0.0
        self.max_favorable_excursion: float = 0.0
        self.max_adverse_excursion: float = 0.0
        self.entry_time: float = 0.0
        self.exit_time: float = 0.0
        self.exit_reason: ExitReason | None = None
        self.signal_context: dict[str, Any] = {}
        self.feature_context: dict[str, Any] = {}


class TradeResult:
    """Completed trade result with PnL and execution quality metrics."""

    __slots__ = (
        "position", "gross_pnl", "net_pnl", "fees",
        "fill_delay_ms", "entry_slippage_bps", "exit_slippage_bps",
    )

    def __init__(self, position: PositionData) -> None:
        self.position = position
        self.gross_pnl: float = 0.0
        self.net_pnl: float = 0.0
        self.fees: float = 0.0
        self.fill_delay_ms: float = 0.0
        self.entry_slippage_bps: float = 0.0
        self.exit_slippage_bps: float = 0.0


class PositionManager:
    """Manages single-position lifecycle with state machine enforcement."""

    def __init__(self, symbol: str, cooldown_s: float = 5.0) -> None:
        self.symbol = symbol
        self._state = PositionState.FLAT
        self._position: PositionData | None = None
        self._cooldown_s = cooldown_s
        self._cooldown_until: float = 0.0
        self._last_trade_time: float = 0.0

    @property
    def state(self) -> PositionState:
        return self._state

    @property
    def position(self) -> PositionData | None:
        return self._position

    @property
    def last_trade_time(self) -> float:
        return self._last_trade_time

    def transition(self, target: PositionState) -> bool:
        """Attempt state transition. Returns True if successful."""
        if not PositionStateMachine.can_transition(self._state, target):
            logger.warning(
                "position.invalid_transition",
                current=self._state.value,
                target=target.value,
            )
            return False

        old = self._state
        self._state = target
        logger.info("position.transition", from_state=old.value, to_state=target.value)
        return True

    def begin_entry(self, order: OrderRecord, signal_ctx: dict, feature_ctx: dict) -> bool:
        """Start entering a position."""
        if not self.transition(PositionState.ENTERING):
            return False

        pos = PositionData(self.symbol, order.side)
        pos.entry_order_id = order.client_order_id
        pos.entry_price = order.price
        pos.entry_quantity = order.quantity
        pos.entry_time = time.time()
        pos.signal_context = signal_ctx
        pos.feature_context = feature_ctx
        self._position = pos
        return True

    def on_entry_fill(self, order: OrderRecord) -> None:
        """Handle entry order fill."""
        if self._position is None:
            return

        self._position.entry_filled = order.filled_quantity
        if order.filled_quantity > 0:
            # Use average fill price from exchange if available
            self._position.entry_price = order.price

        if order.state == OrderState.FILLED:
            self.transition(PositionState.OPEN)
            logger.info(
                "position.opened",
                entry_price=self._position.entry_price,
                filled=self._position.entry_filled,
            )

    def on_entry_failed(self) -> None:
        """Entry order rejected or fully canceled without fills."""
        if self._position and self._position.entry_filled > 0:
            # Partial fill — still have a position
            self.transition(PositionState.OPEN)
        else:
            self._position = None
            self.transition(PositionState.FLAT)

    def begin_exit(self) -> bool:
        """Start exiting the position."""
        return self.transition(PositionState.EXITING)

    def on_exit_fill(self, order: OrderRecord, exit_reason: ExitReason, fee_rate: float = 0.001) -> TradeResult | None:
        """Handle exit fill and compute trade result."""
        if self._position is None:
            return None

        self._position.exit_order_id = order.client_order_id
        self._position.exit_filled = order.filled_quantity
        self._position.exit_price = order.price if order.order_type == "LIMIT" else order.price
        self._position.exit_time = time.time()
        self._position.exit_reason = exit_reason

        # Compute PnL (long only for V1)
        entry_val = self._position.entry_filled * self._position.entry_price
        exit_val = self._position.exit_filled * self._position.exit_price

        result = TradeResult(self._position)
        result.gross_pnl = exit_val - entry_val
        result.fees = (entry_val + exit_val) * fee_rate
        result.net_pnl = result.gross_pnl - result.fees
        result.fill_delay_ms = (self._position.exit_time - self._position.entry_time) * 1000

        # Transition to cooldown
        self.transition(PositionState.COOLDOWN)
        self._cooldown_until = time.time() + self._cooldown_s
        self._last_trade_time = time.time()

        logger.info(
            "position.closed",
            gross_pnl=round(result.gross_pnl, 4),
            net_pnl=round(result.net_pnl, 4),
            exit_reason=exit_reason.value,
            hold_ms=round(result.fill_delay_ms, 0),
        )

        self._position = None
        return result

    def update_mfe_mae(self, current_price: float) -> None:
        """Track max favorable/adverse excursion while position is open."""
        if self._position is None or self._state != PositionState.OPEN:
            return

        entry = self._position.entry_price
        if entry <= 0:
            return

        pnl_pct = (current_price - entry) / entry

        if pnl_pct > self._position.max_favorable_excursion:
            self._position.max_favorable_excursion = pnl_pct

        if pnl_pct < 0 and abs(pnl_pct) > self._position.max_adverse_excursion:
            self._position.max_adverse_excursion = abs(pnl_pct)

    def check_cooldown(self) -> bool:
        """Check if cooldown has expired. Transitions to FLAT if so. Returns True if now FLAT."""
        if self._state != PositionState.COOLDOWN:
            return self._state == PositionState.FLAT

        if time.time() >= self._cooldown_until:
            self.transition(PositionState.FLAT)
            return True
        return False

    def can_accept_signal(self) -> bool:
        """Whether the position manager is ready for a new trade."""
        if self._state == PositionState.COOLDOWN:
            self.check_cooldown()
        return self._state == PositionState.FLAT

    def halt(self) -> None:
        """Emergency halt."""
        self.transition(PositionState.HALTED)

    def unhalt(self) -> None:
        """Resume from halt to flat."""
        if self._state == PositionState.HALTED:
            self._position = None
            self.transition(PositionState.FLAT)

    async def reconcile_on_startup(self, open_orders: list[dict], balance_btc: float) -> None:
        """Safe restart recovery — check if we have an unexpected position."""
        if balance_btc > 0.0001:  # Small threshold for dust
            logger.warning(
                "position.startup_balance_detected",
                btc_balance=balance_btc,
            )
            # We have BTC — mark as needing manual review
            self.transition(PositionState.HALTED)
        elif open_orders:
            logger.warning(
                "position.startup_open_orders",
                count=len(open_orders),
            )
            self.transition(PositionState.HALTED)
        else:
            logger.info("position.startup_clean")
