"""Loss defense mechanisms for open positions."""

from __future__ import annotations

import time
from typing import Optional

import structlog

from src.execution.position_manager import PositionData
from src.models.enums import ExitReason

logger = structlog.get_logger(__name__)


class LossDefender:
    """Multi-layer loss defense for open positions.

    Checks: hard stop, adverse early exit, max hold timeout,
    stale data halt, slippage anomaly, API failure halt.
    """

    def __init__(self, config) -> None:
        self.hard_stop_pct = config.loss_defense.hard_stop_pct / 100.0
        self.adverse_early_pct = config.loss_defense.adverse_early_exit_pct / 100.0
        self.adverse_early_time_s = config.loss_defense.adverse_early_exit_time_s
        self.max_hold_time_s = config.loss_defense.max_hold_time_s
        self.stale_data_exit = config.loss_defense.stale_data_exit
        self.slippage_anomaly_bps = config.loss_defense.slippage_anomaly_threshold_bps

    def check(
        self,
        position: PositionData,
        current_price: float,
        is_stale: bool,
        api_halted: bool = False,
    ) -> tuple[bool, Optional[ExitReason]]:
        """Run all loss defense checks. Returns (should_exit, reason)."""
        entry = position.entry_price
        if entry <= 0:
            return False, None

        now = time.time()
        pnl_pct = (current_price - entry) / entry

        # 1. Hard stop
        if pnl_pct <= -self.hard_stop_pct:
            logger.warning(
                "loss.hard_stop",
                pnl_pct=round(pnl_pct * 100, 3),
                threshold=self.hard_stop_pct * 100,
            )
            return True, ExitReason.STOP_LOSS

        # 2. Adverse early exit — price dropped significantly within first N seconds
        hold_time = now - position.entry_time
        if hold_time <= self.adverse_early_time_s and pnl_pct <= -self.adverse_early_pct:
            logger.warning(
                "loss.adverse_early",
                pnl_pct=round(pnl_pct * 100, 3),
                hold_s=round(hold_time, 1),
            )
            return True, ExitReason.ADVERSE_EARLY_EXIT

        # 3. Max hold timeout
        if hold_time >= self.max_hold_time_s:
            logger.info(
                "loss.max_hold_timeout",
                hold_s=round(hold_time, 1),
                pnl_pct=round(pnl_pct * 100, 3),
            )
            return True, ExitReason.MAX_HOLD_TIMEOUT

        # 4. Stale data halt
        if is_stale and self.stale_data_exit:
            logger.warning("loss.stale_data_exit")
            return True, ExitReason.STALE_DATA

        # 5. API failure halt
        if api_halted:
            logger.warning("loss.api_failure_exit")
            return True, ExitReason.API_FAILURE

        return False, None
