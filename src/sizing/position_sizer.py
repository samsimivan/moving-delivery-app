"""Risk-based position sizing with market condition and performance adjustments."""

from __future__ import annotations

import structlog

from src.models.domain import FeatureSnapshot, SizedIntent, TradeIntent

logger = structlog.get_logger(__name__)


class PositionSizer:
    """Computes final trade size using risk-based formula.

    final_size = min(base_size * market_factor * performance_factor, hard_caps)

    Key invariant: performance_factor NEVER exceeds 1.0 — no aggressive
    sizing after wins. Only reduces during adverse conditions.
    """

    def __init__(self, config) -> None:
        self.risk_per_trade_pct = config.sizing.risk_per_trade_pct
        self.max_notional = config.sizing.max_notional_usd
        self.max_btc = config.sizing.max_btc_exposure
        self.max_capital_pct = config.sizing.max_capital_pct
        self.spread_penalty_start = config.sizing.spread_penalty_start_bps
        self.spread_penalty_max = config.sizing.spread_penalty_max_bps
        self.vol_penalty_start = config.sizing.volatility_penalty_start
        self.vol_penalty_max = config.sizing.volatility_penalty_max
        self.loss_streak_decay = config.sizing.loss_streak_decay
        self.max_loss_streak_decay = config.sizing.max_loss_streak_decay
        self.win_streak_cap = config.sizing.win_streak_cap
        self._consecutive_losses = 0
        self._consecutive_wins = 0

    def compute(
        self, intent: TradeIntent, balance_usd: float, features: FeatureSnapshot
    ) -> SizedIntent:
        """Compute final position size from trade intent and current conditions."""
        # 1. Base size from risk
        risk_amount = balance_usd * (self.risk_per_trade_pct / 100.0)
        stop_distance = abs(intent.entry_price - intent.stop_price)
        if stop_distance <= 0:
            return self._reject(intent, "zero_stop_distance")

        base_size = risk_amount / stop_distance

        # 2. Market condition factor
        market_factor = self._market_factor(features)

        # 3. Performance factor (never > 1.0)
        perf_factor = self._performance_factor()

        # 4. Raw adjusted size
        adjusted_size = base_size * market_factor * perf_factor

        # 5. Hard caps
        max_from_notional = self.max_notional / intent.entry_price if intent.entry_price > 0 else 0
        max_from_btc = self.max_btc
        max_from_capital = (
            (balance_usd * self.max_capital_pct / 100.0) / intent.entry_price
            if intent.entry_price > 0
            else 0
        )
        max_from_balance = balance_usd / intent.entry_price if intent.entry_price > 0 else 0

        caps = {
            "notional": max_from_notional,
            "btc": max_from_btc,
            "capital": max_from_capital,
            "balance": max_from_balance,
        }
        min_cap_name = min(caps, key=caps.get)
        min_cap_val = caps[min_cap_name]

        final_size = min(adjusted_size, min_cap_val)
        final_size = max(0.0, final_size)

        cap_applied = "none" if final_size == adjusted_size else min_cap_name

        logger.info(
            "sizing.computed",
            base_size=round(base_size, 8),
            market_factor=round(market_factor, 4),
            perf_factor=round(perf_factor, 4),
            final_size=round(final_size, 8),
            cap=cap_applied,
        )

        return SizedIntent(
            trade_intent=intent,
            final_size_base=round(final_size, 8),
            final_size_quote=round(final_size * intent.entry_price, 2),
            sizing_factors={
                "base_size": round(base_size, 8),
                "market_factor": round(market_factor, 4),
                "performance_factor": round(perf_factor, 4),
                "adjusted_size": round(adjusted_size, 8),
                "cap_applied": cap_applied,
                "consecutive_losses": self._consecutive_losses,
            },
            risk_approved=False,
            reject_reason=None,
        )

    def _market_factor(self, features: FeatureSnapshot) -> float:
        """Reduce size when spread widens or volatility increases."""
        # Spread penalty
        spread_factor = 1.0
        if features.spread_bps > self.spread_penalty_start:
            spread_range = self.spread_penalty_max - self.spread_penalty_start
            if spread_range > 0:
                ratio = (features.spread_bps - self.spread_penalty_start) / spread_range
                spread_factor = max(0.3, 1.0 - ratio * 0.7)

        # Volatility penalty
        vol_factor = 1.0
        if features.volatility > self.vol_penalty_start:
            vol_range = self.vol_penalty_max - self.vol_penalty_start
            if vol_range > 0:
                ratio = (features.volatility - self.vol_penalty_start) / vol_range
                vol_factor = max(0.3, 1.0 - ratio * 0.7)

        return min(spread_factor, vol_factor)

    def _performance_factor(self) -> float:
        """Decay factor based on loss streak. Never exceeds 1.0."""
        if self._consecutive_losses == 0:
            return min(1.0, self.win_streak_cap)
        decay = self.loss_streak_decay ** self._consecutive_losses
        return max(self.max_loss_streak_decay, decay)

    def record_outcome(self, is_win: bool) -> None:
        """Record trade outcome for performance factor calculation."""
        if is_win:
            self._consecutive_losses = 0
            self._consecutive_wins += 1
        else:
            self._consecutive_wins = 0
            self._consecutive_losses += 1
        logger.info(
            "sizing.outcome",
            is_win=is_win,
            consecutive_losses=self._consecutive_losses,
            perf_factor=round(self._performance_factor(), 4),
        )

    def _reject(self, intent: TradeIntent, reason: str) -> SizedIntent:
        logger.warning("sizing.rejected", reason=reason)
        return SizedIntent(
            trade_intent=intent,
            final_size_base=0.0,
            final_size_quote=0.0,
            sizing_factors={},
            risk_approved=False,
            reject_reason=reason,
        )
