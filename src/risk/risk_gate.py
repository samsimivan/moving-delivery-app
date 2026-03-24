"""Pre-order risk validation gate."""

from __future__ import annotations

import time
from typing import Optional

import structlog

from src.models.domain import MarketSnapshot, SizedIntent
from src.models.enums import OrderState, PositionState, RiskRejectReason

logger = structlog.get_logger(__name__)


class RiskGate:
    """Validates all risk conditions before an order is submitted.

    Returns a SizedIntent with risk_approved=True or reject_reason set.
    """

    def __init__(self, config) -> None:
        self.max_daily_loss_usd = config.risk.max_daily_loss_usd
        self.max_daily_loss_pct = config.risk.max_daily_loss_pct
        self.max_consecutive_losses = config.risk.max_consecutive_losses
        self.cooldown_after_loss_s = config.risk.cooldown_after_loss_s
        self.cooldown_after_exit_s = config.risk.cooldown_after_exit_s
        self.max_api_failures = config.risk.max_api_failures
        self.api_failure_halt_s = config.risk.api_failure_halt_s
        self.desync_halt_s = config.risk.desync_halt_s

        self._daily_loss_usd: float = 0.0
        self._consecutive_losses: int = 0
        self._cooldown_until: float = 0.0
        self._api_failure_count: int = 0
        self._api_halt_until: float = 0.0
        self._desync_until: float = 0.0
        self._halted: bool = False

    def check(
        self,
        sized_intent: SizedIntent,
        position_state: PositionState,
        has_active_entry: bool,
        has_active_exit: bool,
        market: MarketSnapshot,
        balance_usd: float,
        symbol_min_notional: float = 0.0,
    ) -> SizedIntent:
        """Run all risk checks. Returns intent with risk_approved or reject_reason."""
        now = time.time()

        # Halted
        if self._halted:
            return self._reject(sized_intent, RiskRejectReason.HALTED)

        # Active position check
        if position_state not in (PositionState.FLAT,):
            return self._reject(sized_intent, RiskRejectReason.ACTIVE_POSITION)

        # Active entry order
        if has_active_entry:
            return self._reject(sized_intent, RiskRejectReason.ACTIVE_ENTRY_ORDER)

        # Cooldown
        if now < self._cooldown_until:
            return self._reject(sized_intent, RiskRejectReason.IN_COOLDOWN)

        # Daily loss limit
        if abs(self._daily_loss_usd) >= self.max_daily_loss_usd:
            return self._reject(sized_intent, RiskRejectReason.DAILY_LOSS_LIMIT)

        # Consecutive losses
        if self._consecutive_losses >= self.max_consecutive_losses:
            return self._reject(sized_intent, RiskRejectReason.CONSECUTIVE_LOSS_LIMIT)

        # Stale data
        if market.is_stale:
            return self._reject(sized_intent, RiskRejectReason.STALE_DATA)

        # API failure halt
        if now < self._api_halt_until:
            return self._reject(sized_intent, RiskRejectReason.API_FAILURE_HALT)

        # Desync halt
        if now < self._desync_until:
            return self._reject(sized_intent, RiskRejectReason.DESYNC)

        # Size validation
        if sized_intent.final_size_base <= 0:
            return self._reject(sized_intent, RiskRejectReason.SIZE_LIMIT)

        # Min notional check
        notional = sized_intent.final_size_base * sized_intent.trade_intent.entry_price
        if notional < symbol_min_notional:
            return self._reject(sized_intent, RiskRejectReason.EXCHANGE_FILTER)

        # Balance check
        required = sized_intent.final_size_quote
        if required > balance_usd:
            return self._reject(sized_intent, RiskRejectReason.INSUFFICIENT_BALANCE)

        # All checks passed
        sized_intent.risk_approved = True
        logger.info("risk.approved", size=sized_intent.final_size_base)
        return sized_intent

    def record_trade_result(self, pnl: float) -> None:
        """Update risk state after a trade completes."""
        now = time.time()

        if pnl < 0:
            self._daily_loss_usd += abs(pnl)
            self._consecutive_losses += 1
            self._cooldown_until = now + self.cooldown_after_loss_s
            logger.info(
                "risk.loss_recorded",
                pnl=pnl,
                daily_loss=self._daily_loss_usd,
                consecutive=self._consecutive_losses,
            )
        else:
            self._consecutive_losses = 0
            self._cooldown_until = now + self.cooldown_after_exit_s

    def record_api_failure(self) -> None:
        """Track API failures for halt logic."""
        self._api_failure_count += 1
        if self._api_failure_count >= self.max_api_failures:
            self._api_halt_until = time.time() + self.api_failure_halt_s
            logger.warning(
                "risk.api_halt",
                failures=self._api_failure_count,
                halt_s=self.api_failure_halt_s,
            )

    def record_api_success(self) -> None:
        self._api_failure_count = 0

    def record_desync(self) -> None:
        self._desync_until = time.time() + self.desync_halt_s
        logger.warning("risk.desync_halt", halt_s=self.desync_halt_s)

    def halt(self) -> None:
        self._halted = True
        logger.warning("risk.halted")

    def unhalt(self) -> None:
        self._halted = False
        logger.info("risk.unhalted")

    def reset_daily(self) -> None:
        self._daily_loss_usd = 0.0
        self._consecutive_losses = 0
        logger.info("risk.daily_reset")

    def is_halted(self) -> bool:
        return self._halted

    def _reject(self, intent: SizedIntent, reason: RiskRejectReason) -> SizedIntent:
        intent.risk_approved = False
        intent.reject_reason = reason.value
        logger.info("risk.rejected", reason=reason.value)
        return intent
