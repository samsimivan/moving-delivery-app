"""Dynamic profit protection with stepped stop management."""

from __future__ import annotations

from typing import Optional

import structlog

from src.execution.position_manager import PositionData
from src.models.enums import ExitReason

logger = structlog.get_logger(__name__)


class ProfitProtector:
    """Manages dynamic stops for profitable positions.

    Implements breakeven trigger, two-step profit lock, and spread
    deterioration override for early exit.
    """

    def __init__(self, config) -> None:
        self.breakeven_trigger = config.profit_protection.breakeven_trigger_pct / 100.0
        self.breakeven_offset = config.profit_protection.breakeven_offset_pct / 100.0
        self.lock1_trigger = config.profit_protection.lock_step1_trigger_pct / 100.0
        self.lock1_floor = config.profit_protection.lock_step1_floor_pct / 100.0
        self.lock2_trigger = config.profit_protection.lock_step2_trigger_pct / 100.0
        self.lock2_floor = config.profit_protection.lock_step2_floor_pct / 100.0
        self.spread_exit_threshold = config.profit_protection.spread_exit_threshold_bps

    def compute_dynamic_stop(
        self,
        position: PositionData,
        current_price: float,
        spread_bps: float,
    ) -> tuple[Optional[float], Optional[ExitReason]]:
        """Evaluate if a profit protection stop should trigger.

        Returns (stop_price, exit_reason) if action needed, (None, None) otherwise.
        """
        entry = position.entry_price
        if entry <= 0:
            return None, None

        pnl_pct = (current_price - entry) / entry

        # Only protect profitable trades
        if pnl_pct <= 0:
            return None, None

        # Spread deterioration override — exit now if spread has blown out
        if spread_bps > self.spread_exit_threshold:
            logger.info(
                "profit.spread_exit",
                pnl_pct=round(pnl_pct * 100, 3),
                spread_bps=spread_bps,
            )
            return current_price, ExitReason.SPREAD_DETERIORATION

        # Lock step 2 (highest priority)
        if pnl_pct >= self.lock2_trigger:
            floor_price = entry * (1.0 + self.lock2_floor)
            if current_price <= floor_price:
                logger.info("profit.lock2_triggered", floor=floor_price)
                return floor_price, ExitReason.PROFIT_LOCK
            return None, None

        # Lock step 1
        if pnl_pct >= self.lock1_trigger:
            floor_price = entry * (1.0 + self.lock1_floor)
            if current_price <= floor_price:
                logger.info("profit.lock1_triggered", floor=floor_price)
                return floor_price, ExitReason.PROFIT_LOCK
            return None, None

        # Breakeven
        if pnl_pct >= self.breakeven_trigger:
            floor_price = entry * (1.0 + self.breakeven_offset)
            if current_price <= floor_price:
                logger.info("profit.breakeven_triggered", floor=floor_price)
                return floor_price, ExitReason.BREAKEVEN
            return None, None

        return None, None
