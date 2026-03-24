"""Order lifecycle management with deterministic state machine."""

from __future__ import annotations

import time
import uuid
from typing import Optional

import structlog

from src.execution.binance_client import BinanceAPIError, BinanceRestClient, SymbolFilters
from src.models.enums import OrderState, Side

logger = structlog.get_logger(__name__)


# ------------------------------------------------------------------
# Order record (mutable, tracks lifecycle)
# ------------------------------------------------------------------

class OrderRecord:
    """Tracks the full lifecycle of a single order."""

    __slots__ = (
        "client_order_id", "exchange_order_id", "symbol", "side",
        "order_type", "price", "quantity", "filled_quantity",
        "state", "created_at", "updated_at", "reject_reason",
    )

    def __init__(
        self,
        symbol: str,
        side: str,
        order_type: str,
        quantity: float,
        price: float = 0.0,
        client_order_id: str | None = None,
    ) -> None:
        self.client_order_id = client_order_id or f"sc_{uuid.uuid4().hex[:16]}"
        self.exchange_order_id: str | None = None
        self.symbol = symbol
        self.side = side
        self.order_type = order_type
        self.price = price
        self.quantity = quantity
        self.filled_quantity: float = 0.0
        self.state = OrderState.CREATED
        self.created_at = time.time()
        self.updated_at = self.created_at
        self.reject_reason: str | None = None


# ------------------------------------------------------------------
# Order state machine
# ------------------------------------------------------------------

class OrderStateMachine:
    """Deterministic order state transitions."""

    VALID_TRANSITIONS: dict[OrderState, set[OrderState]] = {
        OrderState.CREATED: {OrderState.SUBMITTED, OrderState.REJECTED},
        OrderState.SUBMITTED: {OrderState.ACKED, OrderState.REJECTED, OrderState.EXPIRED},
        OrderState.ACKED: {
            OrderState.PARTIALLY_FILLED, OrderState.FILLED,
            OrderState.CANCEL_PENDING, OrderState.CANCELED, OrderState.EXPIRED,
        },
        OrderState.PARTIALLY_FILLED: {
            OrderState.PARTIALLY_FILLED, OrderState.FILLED,
            OrderState.CANCEL_PENDING, OrderState.CANCELED,
        },
        OrderState.CANCEL_PENDING: {
            OrderState.CANCELED, OrderState.FILLED, OrderState.PARTIALLY_FILLED,
        },
    }

    @staticmethod
    def can_transition(current: OrderState, target: OrderState) -> bool:
        return target in OrderStateMachine.VALID_TRANSITIONS.get(current, set())

    @staticmethod
    def is_terminal(state: OrderState) -> bool:
        return state in {
            OrderState.FILLED, OrderState.CANCELED,
            OrderState.REJECTED, OrderState.EXPIRED,
        }

    @staticmethod
    def is_active(state: OrderState) -> bool:
        return state in {
            OrderState.CREATED, OrderState.SUBMITTED,
            OrderState.ACKED, OrderState.PARTIALLY_FILLED,
            OrderState.CANCEL_PENDING,
        }


# ------------------------------------------------------------------
# Binance status -> OrderState mapping
# ------------------------------------------------------------------

_BINANCE_STATUS_MAP: dict[str, OrderState] = {
    "NEW": OrderState.ACKED,
    "PARTIALLY_FILLED": OrderState.PARTIALLY_FILLED,
    "FILLED": OrderState.FILLED,
    "CANCELED": OrderState.CANCELED,
    "REJECTED": OrderState.REJECTED,
    "EXPIRED": OrderState.EXPIRED,
    "EXPIRED_IN_MATCH": OrderState.EXPIRED,
}


# ------------------------------------------------------------------
# Order manager
# ------------------------------------------------------------------

class OrderManager:
    """Manages order placement, cancellation, and state reconciliation."""

    def __init__(self, client: BinanceRestClient, symbol_filters: SymbolFilters) -> None:
        self._client = client
        self._filters = symbol_filters
        self._orders: dict[str, OrderRecord] = {}
        self._active_entry_id: str | None = None
        self._active_exit_id: str | None = None

    async def submit_entry(self, symbol: str, side: str, quantity: float, price: float) -> OrderRecord:
        """Submit an entry limit order after applying exchange filters."""
        qty = self._filters.round_quantity(quantity)
        px = self._filters.round_price(price)

        valid, reason = self._filters.validate_order(px, qty)
        if not valid:
            order = OrderRecord(symbol, side, "LIMIT", qty, px)
            order.state = OrderState.REJECTED
            order.reject_reason = reason
            self._orders[order.client_order_id] = order
            logger.warning("order.filter_reject", reason=reason)
            return order

        order = OrderRecord(symbol, side, "LIMIT", qty, px)
        self._orders[order.client_order_id] = order
        self._active_entry_id = order.client_order_id

        try:
            order.state = OrderState.SUBMITTED
            order.updated_at = time.time()

            result = await self._client.place_limit_order(
                symbol, side, qty, px, order.client_order_id
            )

            order.exchange_order_id = str(result.get("orderId", ""))
            binance_status = result.get("status", "NEW")
            new_state = _BINANCE_STATUS_MAP.get(binance_status, OrderState.ACKED)
            self._transition(order, new_state)
            order.filled_quantity = float(result.get("executedQty", 0))

            logger.info(
                "order.entry_submitted",
                client_id=order.client_order_id,
                exchange_id=order.exchange_order_id,
                state=order.state.value,
            )

        except BinanceAPIError as exc:
            self._transition(order, OrderState.REJECTED)
            order.reject_reason = exc.msg
            self._active_entry_id = None
            logger.error("order.entry_failed", error=exc.msg)

        except Exception as exc:
            self._transition(order, OrderState.REJECTED)
            order.reject_reason = str(exc)
            self._active_entry_id = None
            logger.error("order.entry_error", error=str(exc))

        return order

    async def submit_exit(
        self, symbol: str, side: str, quantity: float, price: float, is_emergency: bool = False
    ) -> OrderRecord:
        """Submit an exit order (limit or market for emergency)."""
        qty = self._filters.round_quantity(quantity)
        order_type = "MARKET" if is_emergency else "LIMIT"

        order = OrderRecord(symbol, side, order_type, qty, self._filters.round_price(price))
        self._orders[order.client_order_id] = order
        self._active_exit_id = order.client_order_id

        try:
            order.state = OrderState.SUBMITTED
            order.updated_at = time.time()

            if is_emergency:
                result = await self._client.place_market_order(
                    symbol, side, qty, order.client_order_id
                )
            else:
                px = self._filters.round_price(price)
                result = await self._client.place_limit_order(
                    symbol, side, qty, px, order.client_order_id
                )

            order.exchange_order_id = str(result.get("orderId", ""))
            binance_status = result.get("status", "NEW")
            new_state = _BINANCE_STATUS_MAP.get(binance_status, OrderState.ACKED)
            self._transition(order, new_state)
            order.filled_quantity = float(result.get("executedQty", 0))

            logger.info(
                "order.exit_submitted",
                client_id=order.client_order_id,
                emergency=is_emergency,
                state=order.state.value,
            )

        except BinanceAPIError as exc:
            self._transition(order, OrderState.REJECTED)
            order.reject_reason = exc.msg
            self._active_exit_id = None
            logger.error("order.exit_failed", error=exc.msg)

        except Exception as exc:
            self._transition(order, OrderState.REJECTED)
            order.reject_reason = str(exc)
            self._active_exit_id = None
            logger.error("order.exit_error", error=str(exc))

        return order

    async def cancel_order(self, client_order_id: str) -> OrderRecord | None:
        """Request cancellation of an active order."""
        order = self._orders.get(client_order_id)
        if order is None:
            logger.warning("order.cancel_not_found", client_id=client_order_id)
            return None

        if OrderStateMachine.is_terminal(order.state):
            return order

        if not OrderStateMachine.can_transition(order.state, OrderState.CANCEL_PENDING):
            logger.warning(
                "order.cancel_invalid_state",
                client_id=client_order_id,
                state=order.state.value,
            )
            return order

        self._transition(order, OrderState.CANCEL_PENDING)

        try:
            await self._client.cancel_order(
                order.symbol, client_order_id=order.client_order_id
            )
            self._transition(order, OrderState.CANCELED)
            self._clear_active(order)

        except BinanceAPIError as exc:
            # Order might already be filled — sync to find out
            logger.warning("order.cancel_error", error=exc.msg)
            await self.sync_order(client_order_id)

        return order

    async def sync_order(self, client_order_id: str) -> OrderRecord | None:
        """Query exchange and reconcile order state."""
        order = self._orders.get(client_order_id)
        if order is None:
            return None

        try:
            result = await self._client.get_order_status(
                order.symbol, client_order_id=order.client_order_id
            )
            binance_status = result.get("status", "")
            new_state = _BINANCE_STATUS_MAP.get(binance_status)
            if new_state and new_state != order.state:
                self._transition(order, new_state)

            order.filled_quantity = float(result.get("executedQty", 0))
            order.updated_at = time.time()

            if OrderStateMachine.is_terminal(order.state):
                self._clear_active(order)

        except Exception as exc:
            logger.error("order.sync_error", client_id=client_order_id, error=str(exc))

        return order

    def has_active_entry(self) -> bool:
        if self._active_entry_id is None:
            return False
        order = self._orders.get(self._active_entry_id)
        if order is None:
            return False
        return OrderStateMachine.is_active(order.state)

    def has_active_exit(self) -> bool:
        if self._active_exit_id is None:
            return False
        order = self._orders.get(self._active_exit_id)
        if order is None:
            return False
        return OrderStateMachine.is_active(order.state)

    def get_order(self, client_order_id: str) -> OrderRecord | None:
        return self._orders.get(client_order_id)

    def get_active_entry(self) -> OrderRecord | None:
        if self._active_entry_id:
            return self._orders.get(self._active_entry_id)
        return None

    def get_active_exit(self) -> OrderRecord | None:
        if self._active_exit_id:
            return self._orders.get(self._active_exit_id)
        return None

    def _transition(self, order: OrderRecord, target: OrderState) -> None:
        if order.state == target:
            return
        if not OrderStateMachine.can_transition(order.state, target):
            logger.warning(
                "order.invalid_transition",
                client_id=order.client_order_id,
                current=order.state.value,
                target=target.value,
            )
            return
        old = order.state
        order.state = target
        order.updated_at = time.time()
        logger.debug(
            "order.transition",
            client_id=order.client_order_id,
            from_state=old.value,
            to_state=target.value,
        )

    def _clear_active(self, order: OrderRecord) -> None:
        if self._active_entry_id == order.client_order_id:
            self._active_entry_id = None
        if self._active_exit_id == order.client_order_id:
            self._active_exit_id = None
