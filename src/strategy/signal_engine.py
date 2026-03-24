"""Signal engine for long-only scalping strategy."""

import time

import structlog

from src.models.domain import FeatureSnapshot, MarketSnapshot, Signal
from src.models.enums import SignalType

logger = structlog.get_logger(__name__)


class SignalEngine:
    """Simple long-only scalping signal generator.

    Generates LONG_ENTRY when all conditions met:
    - spread < threshold
    - momentum > threshold (positive)
    - imbalance > threshold (buy-heavy)
    - data not stale
    - confidence = weighted combination of feature strengths
    """

    def __init__(self, config) -> None:
        self.spread_threshold = config.strategy.spread_threshold_bps
        self.momentum_threshold = config.strategy.momentum_threshold
        self.imbalance_threshold = config.strategy.imbalance_threshold
        self.confidence_threshold = config.strategy.confidence_threshold
        self._last_signal_time: float = 0.0
        self._min_signal_hold_ms: float = config.strategy.min_signal_hold_ms

    def evaluate(self, features: FeatureSnapshot, market: MarketSnapshot) -> Signal:
        """Evaluate features and market snapshot to produce a signal."""

        # Check stale data
        if market.is_stale:
            logger.debug("signal_skip", reason="stale_data")
            return Signal(
                signal_type=SignalType.NO_SIGNAL,
                confidence=0.0,
                features=features,
                timestamp=time.time(),
                reason="stale_data",
            )

        # Check spread
        if features.spread_bps > self.spread_threshold:
            logger.debug(
                "signal_skip",
                reason="spread_too_wide",
                spread_bps=features.spread_bps,
                threshold=self.spread_threshold,
            )
            return Signal(
                signal_type=SignalType.NO_SIGNAL,
                confidence=0.0,
                features=features,
                timestamp=time.time(),
                reason="spread_too_wide",
            )

        # Check momentum
        if features.momentum < self.momentum_threshold:
            logger.debug(
                "signal_skip",
                reason="momentum_insufficient",
                momentum=features.momentum,
                threshold=self.momentum_threshold,
            )
            return Signal(
                signal_type=SignalType.NO_SIGNAL,
                confidence=0.0,
                features=features,
                timestamp=time.time(),
                reason="momentum_insufficient",
            )

        # Check imbalance
        if features.imbalance < self.imbalance_threshold:
            logger.debug(
                "signal_skip",
                reason="imbalance_insufficient",
                imbalance=features.imbalance,
                threshold=self.imbalance_threshold,
            )
            return Signal(
                signal_type=SignalType.NO_SIGNAL,
                confidence=0.0,
                features=features,
                timestamp=time.time(),
                reason="imbalance_insufficient",
            )

        # Min hold between signals
        now = time.time()
        if (now - self._last_signal_time) * 1000 < self._min_signal_hold_ms:
            logger.debug("signal_skip", reason="signal_cooldown")
            return Signal(
                signal_type=SignalType.NO_SIGNAL,
                confidence=0.0,
                features=features,
                timestamp=now,
                reason="signal_cooldown",
            )

        # Compute confidence
        confidence = self._compute_confidence(features)
        if confidence < self.confidence_threshold:
            logger.debug(
                "signal_skip",
                reason="low_confidence",
                confidence=confidence,
                threshold=self.confidence_threshold,
            )
            return Signal(
                signal_type=SignalType.NO_SIGNAL,
                confidence=confidence,
                features=features,
                timestamp=now,
                reason="low_confidence",
            )

        self._last_signal_time = now
        logger.info(
            "signal_generated",
            signal_type=SignalType.LONG_ENTRY.value,
            confidence=confidence,
            spread_bps=features.spread_bps,
            momentum=features.momentum,
            imbalance=features.imbalance,
        )
        return Signal(
            signal_type=SignalType.LONG_ENTRY,
            confidence=confidence,
            features=features,
            timestamp=now,
            reason="all_conditions_met",
        )

    def _compute_confidence(self, features: FeatureSnapshot) -> float:
        """Weighted score: spread quality (30%), momentum strength (30%),
        imbalance (25%), impulse (15%)."""
        spread_score = max(0.0, 1.0 - features.spread_bps / self.spread_threshold)
        momentum_score = min(1.0, features.momentum / (self.momentum_threshold * 3))
        imbalance_score = min(1.0, (features.imbalance - 0.5) / 0.3)
        impulse_score = min(1.0, max(0.0, features.micro_impulse))

        confidence = (
            0.30 * spread_score
            + 0.30 * momentum_score
            + 0.25 * imbalance_score
            + 0.15 * impulse_score
        )
        return round(max(0.0, min(1.0, confidence)), 4)
