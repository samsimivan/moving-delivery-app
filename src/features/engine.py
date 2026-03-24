"""Feature computation engine for scalping signals."""

from __future__ import annotations

import math
import time
from collections import deque

import structlog

from src.market_data.trade_buffer import TradeBuffer
from src.models.domain import FeatureSnapshot, MarketSnapshot

logger = structlog.get_logger(__name__)


class FeatureEngine:
    """Computes real-time features from market data and trade flow."""

    def __init__(self, config) -> None:
        self.momentum_window = config.features.momentum_window_s
        self.imbalance_window = config.features.imbalance_window_s
        self.volatility_window = config.features.volatility_window_s
        self.burst_window = config.features.burst_window_s
        self.burst_threshold = config.features.burst_threshold
        self._price_history: deque[tuple[float, float]] = deque(maxlen=2000)

    def update(self, snapshot: MarketSnapshot, trade_buffer: TradeBuffer) -> FeatureSnapshot:
        """Compute all features from current market state."""
        now = time.time()
        mid = snapshot.mid_price

        if mid > 0:
            self._price_history.append((now, mid))

        return FeatureSnapshot(
            spread_bps=snapshot.spread_bps,
            momentum=self._compute_momentum(),
            imbalance=self._compute_imbalance(trade_buffer),
            volatility=self._compute_volatility(),
            micro_impulse=self._compute_micro_impulse(trade_buffer),
            timestamp=now,
        )

    def _compute_momentum(self) -> float:
        """Price change over momentum window: (current - past) / past."""
        if len(self._price_history) < 2:
            return 0.0

        now = time.time()
        cutoff = now - self.momentum_window
        current_price = self._price_history[-1][1]

        # Find the oldest price within the window
        past_price = current_price
        for ts, price in self._price_history:
            if ts >= cutoff:
                past_price = price
                break

        if past_price == 0.0:
            return 0.0
        return (current_price - past_price) / past_price

    def _compute_imbalance(self, trade_buffer: TradeBuffer) -> float:
        """Buy volume ratio: buy_vol / (buy_vol + sell_vol) in window.
        Returns 0.5 (neutral) if no trades."""
        buy_vol, sell_vol = trade_buffer.get_buy_sell_volumes(self.imbalance_window)
        total = buy_vol + sell_vol
        if total == 0:
            return 0.5
        return buy_vol / total

    def _compute_volatility(self) -> float:
        """Standard deviation of log returns over the volatility window."""
        if len(self._price_history) < 3:
            return 0.0

        now = time.time()
        cutoff = now - self.volatility_window

        prices = [p for ts, p in self._price_history if ts >= cutoff and p > 0]
        if len(prices) < 3:
            return 0.0

        returns = []
        for i in range(1, len(prices)):
            if prices[i - 1] > 0:
                returns.append(math.log(prices[i] / prices[i - 1]))

        if len(returns) < 2:
            return 0.0

        mean = sum(returns) / len(returns)
        variance = sum((r - mean) ** 2 for r in returns) / (len(returns) - 1)
        return math.sqrt(variance)

    def _compute_micro_impulse(self, trade_buffer: TradeBuffer) -> float:
        """Volume burst detector: recent volume vs average, normalized.
        Returns ratio of burst-window volume to expected volume.
        0.0 = no unusual activity, >1.0 = significant burst."""
        burst_vol = trade_buffer.get_total_volume(self.burst_window)
        avg_vol = trade_buffer.get_total_volume(self.volatility_window)

        avg_window_ratio = self.burst_window / self.volatility_window
        expected_vol = avg_vol * avg_window_ratio

        if expected_vol <= 0:
            return 0.0

        ratio = burst_vol / expected_vol
        # Normalize: 0 when at expected level, 1.0 when at burst_threshold * expected
        normalized = max(0.0, (ratio - 1.0) / (self.burst_threshold - 1.0))
        return min(1.0, normalized)
