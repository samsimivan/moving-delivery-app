"""Offline session analyzer that recommends safe parameter adjustments.

Workflow:
1. Label trades (good/bad/neutral)
2. Analyze by conditions (spread range, volatility range, time of day)
3. Generate bounded parameter change candidates
4. Return recommendations (NOT auto-applied)
"""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from src.storage.database import Database


@dataclass(frozen=True, slots=True)
class CoachRecommendation:
    """A single parameter adjustment recommendation."""

    parameter: str
    current_value: float
    recommended_value: float
    confidence: float
    reasoning: str


class CoachAnalyzer:
    """Offline session analyzer that recommends safe parameter adjustments.

    Workflow:
    1. Label trades (good/bad/neutral)
    2. Analyze by conditions (spread range, volatility range, time of day)
    3. Generate bounded parameter change candidates
    4. Return recommendations (NOT auto-applied)
    """

    TUNABLE_PARAMS: Dict[str, Tuple[float, float]] = {
        "spread_threshold_bps": (1.0, 10.0),
        "max_hold_time_s": (30, 300),
        "cooldown_after_exit_s": (2, 60),
        "hard_stop_pct": (0.1, 1.0),
        "lock_step1_trigger_pct": (0.1, 0.5),
        "confidence_threshold": (0.3, 0.8),
    }

    # PnL threshold for neutral classification (within fee noise)
    NEUTRAL_THRESHOLD = 0.01

    def __init__(self, config: Any, db: Database) -> None:
        self.config = config
        self.db = db
        self.max_change_pct: float = config.coach.max_param_change_pct
        self.min_trades: int = config.coach.min_trades_for_analysis

    async def analyze_session(self, session_trades: List[Dict[str, Any]]) -> List[CoachRecommendation]:
        """Analyze a session's trades and return parameter recommendations.

        Args:
            session_trades: List of trade result dicts (joined with position data).

        Returns:
            List of CoachRecommendation objects. Empty if insufficient data.
        """
        if len(session_trades) < self.min_trades:
            return []

        labeled = self._label_trades(session_trades)
        recommendations: List[CoachRecommendation] = []

        # Run each analyzer; collect non-None recommendations
        analyzers = [
            self._analyze_stops,
            self._analyze_hold_times,
            self._analyze_spread_threshold,
            self._analyze_confidence_threshold,
        ]

        for analyzer in analyzers:
            rec = analyzer(labeled)
            if rec is not None:
                recommendations.append(rec)

        return recommendations

    def _label_trades(
        self, trades: List[Dict[str, Any]]
    ) -> Dict[str, List[Dict[str, Any]]]:
        """Label trades as good, bad, or neutral based on net PnL.

        Returns:
            Dict with keys "good", "bad", "neutral", each mapping to a list of trades.
        """
        good: List[Dict[str, Any]] = []
        bad: List[Dict[str, Any]] = []
        neutral: List[Dict[str, Any]] = []

        for trade in trades:
            net_pnl = trade.get("net_pnl", 0.0)
            if net_pnl > self.NEUTRAL_THRESHOLD:
                good.append(trade)
            elif net_pnl < -self.NEUTRAL_THRESHOLD:
                bad.append(trade)
            else:
                neutral.append(trade)

        return {"good": good, "bad": bad, "neutral": neutral, "all": trades}

    def _analyze_stops(
        self, labeled: Dict[str, List[Dict[str, Any]]]
    ) -> Optional[CoachRecommendation]:
        """Analyze stop distance effectiveness.

        Checks whether the hard stop is being hit frequently and whether
        max adverse excursion data suggests the stop is too tight or too loose.
        """
        bad_trades = labeled["bad"]
        all_trades = labeled["all"]

        if len(bad_trades) < 3:
            return None

        # Gather max adverse excursion for bad trades (how far price went against)
        bad_mae = [
            t["max_adv_excursion"]
            for t in bad_trades
            if t.get("max_adv_excursion") is not None and t["max_adv_excursion"] > 0
        ]
        if not bad_mae:
            return None

        # Gather max favorable excursion for bad trades (how far it went in our favor before reversing)
        bad_mfe = [
            t["max_fav_excursion"]
            for t in bad_trades
            if t.get("max_fav_excursion") is not None
        ]

        # Count stop-loss exits
        stop_exits = sum(
            1 for t in bad_trades if t.get("exit_reason") == "STOP_LOSS"
        )
        stop_ratio = stop_exits / len(bad_trades) if bad_trades else 0.0

        current_stop = self.config.loss_defense.hard_stop_pct
        median_mae = statistics.median(bad_mae)

        # If most bad trades are hitting the stop and MAE clusters near stop level,
        # the stop might be too tight - recommend loosening slightly
        if stop_ratio > 0.6 and median_mae > 0:
            # Suggest stop at the 75th percentile of adverse excursion
            bad_mae_sorted = sorted(bad_mae)
            p75_idx = int(len(bad_mae_sorted) * 0.75)
            suggested_stop = bad_mae_sorted[min(p75_idx, len(bad_mae_sorted) - 1)]

            # If the current stop is below the median MAE, it's being hit too often
            if current_stop < median_mae * 1.1:
                proposed = suggested_stop * 1.1  # small buffer above p75
                clamped = self._clamp_change("hard_stop_pct", current_stop, proposed)

                if abs(clamped - current_stop) > 0.001:
                    confidence = min(0.9, stop_ratio * (len(bad_trades) / len(all_trades)))
                    return CoachRecommendation(
                        parameter="hard_stop_pct",
                        current_value=current_stop,
                        recommended_value=round(clamped, 4),
                        confidence=round(confidence, 3),
                        reasoning=(
                            f"Stop hit on {stop_ratio:.0%} of losing trades. "
                            f"Median MAE={median_mae:.4f}%, P75 MAE={suggested_stop:.4f}%. "
                            f"Widening stop may reduce premature exits."
                        ),
                    )

        # If stops are rarely hit but losses are large, stop might be too loose
        if stop_ratio < 0.2 and len(bad_trades) >= 5:
            avg_bad_pnl = statistics.mean([t["net_pnl"] for t in bad_trades])
            if avg_bad_pnl < -0.1:  # significant average loss
                proposed = current_stop * 0.85  # tighten by 15%
                clamped = self._clamp_change("hard_stop_pct", current_stop, proposed)

                if abs(clamped - current_stop) > 0.001:
                    return CoachRecommendation(
                        parameter="hard_stop_pct",
                        current_value=current_stop,
                        recommended_value=round(clamped, 4),
                        confidence=round(0.5 + (1 - stop_ratio) * 0.3, 3),
                        reasoning=(
                            f"Stop rarely hit ({stop_ratio:.0%}), but avg loss=${avg_bad_pnl:.4f}. "
                            f"Tighter stop may reduce loss magnitude."
                        ),
                    )

        return None

    def _analyze_hold_times(
        self, labeled: Dict[str, List[Dict[str, Any]]]
    ) -> Optional[CoachRecommendation]:
        """Analyze hold time distribution for winning vs losing trades.

        If losing trades tend to be held much longer than winners, recommend
        reducing max hold time. If winners are being cut short by the hold
        time limit, recommend increasing it.
        """
        good_trades = labeled["good"]
        bad_trades = labeled["bad"]
        all_trades = labeled["all"]

        # Compute hold times
        def hold_time(t: Dict[str, Any]) -> Optional[float]:
            entry = t.get("entry_time")
            exit_ = t.get("exit_time")
            if entry is not None and exit_ is not None:
                return exit_ - entry
            return None

        good_holds = [h for t in good_trades if (h := hold_time(t)) is not None]
        bad_holds = [h for t in bad_trades if (h := hold_time(t)) is not None]

        if len(good_holds) < 3 or len(bad_holds) < 3:
            return None

        current_max_hold = self.config.loss_defense.max_hold_time_s
        avg_good_hold = statistics.mean(good_holds)
        avg_bad_hold = statistics.mean(bad_holds)
        median_good_hold = statistics.median(good_holds)

        # Check if timeout exits are common among losers
        timeout_exits = sum(
            1 for t in bad_trades if t.get("exit_reason") == "MAX_HOLD_TIMEOUT"
        )
        timeout_ratio = timeout_exits / len(bad_trades) if bad_trades else 0.0

        # If bad trades hold much longer on average, reduce max hold
        if avg_bad_hold > avg_good_hold * 1.5 and timeout_ratio > 0.3:
            # Set max hold closer to good trade hold time distribution
            good_holds_sorted = sorted(good_holds)
            p90_idx = int(len(good_holds_sorted) * 0.9)
            suggested = good_holds_sorted[min(p90_idx, len(good_holds_sorted) - 1)]

            proposed = max(suggested * 1.2, 30)  # at least 30s, with 20% buffer
            clamped = self._clamp_change("max_hold_time_s", current_max_hold, proposed)

            if abs(clamped - current_max_hold) > 1.0:
                confidence = min(0.85, 0.4 + timeout_ratio * 0.5)
                return CoachRecommendation(
                    parameter="max_hold_time_s",
                    current_value=current_max_hold,
                    recommended_value=round(clamped, 1),
                    confidence=round(confidence, 3),
                    reasoning=(
                        f"Losing trades avg hold={avg_bad_hold:.1f}s vs winners={avg_good_hold:.1f}s. "
                        f"Timeout exits={timeout_ratio:.0%} of losses. "
                        f"Reducing max hold to cut losers earlier."
                    ),
                )

        # If good trades are being cut by timeout, increase max hold
        timeout_good = sum(
            1 for t in good_trades if t.get("exit_reason") == "MAX_HOLD_TIMEOUT"
        )
        if timeout_good > 0 and len(good_trades) > 0:
            good_timeout_ratio = timeout_good / len(good_trades)
            if good_timeout_ratio > 0.15:
                proposed = current_max_hold * 1.2
                clamped = self._clamp_change("max_hold_time_s", current_max_hold, proposed)

                if abs(clamped - current_max_hold) > 1.0:
                    return CoachRecommendation(
                        parameter="max_hold_time_s",
                        current_value=current_max_hold,
                        recommended_value=round(clamped, 1),
                        confidence=round(0.4 + good_timeout_ratio * 0.3, 3),
                        reasoning=(
                            f"{good_timeout_ratio:.0%} of winners exited by timeout. "
                            f"Increasing max hold may capture more profit."
                        ),
                    )

        return None

    def _analyze_spread_threshold(
        self, labeled: Dict[str, List[Dict[str, Any]]]
    ) -> Optional[CoachRecommendation]:
        """Analyze spread at entry for winning vs losing trades.

        If trades entered at higher spreads have worse outcomes,
        recommend tightening the spread threshold.
        """
        good_trades = labeled["good"]
        bad_trades = labeled["bad"]
        all_trades = labeled["all"]

        def get_entry_spread(trade: Dict[str, Any]) -> Optional[float]:
            """Extract spread_bps from the feature context JSON."""
            ctx = trade.get("feature_context_json")
            if ctx is None:
                return None
            try:
                data = json.loads(ctx) if isinstance(ctx, str) else ctx
                return data.get("spread_bps")
            except (json.JSONDecodeError, TypeError, AttributeError):
                return None

        good_spreads = [s for t in good_trades if (s := get_entry_spread(t)) is not None]
        bad_spreads = [s for t in bad_trades if (s := get_entry_spread(t)) is not None]

        if len(good_spreads) < 3 or len(bad_spreads) < 3:
            return None

        avg_good_spread = statistics.mean(good_spreads)
        avg_bad_spread = statistics.mean(bad_spreads)
        current_threshold = self.config.strategy.spread_threshold_bps

        # If losing trades consistently enter at higher spreads
        if avg_bad_spread > avg_good_spread * 1.2:
            # Recommend threshold between average good and bad spreads
            # Weighted toward the good side for safety
            proposed = avg_good_spread + (avg_bad_spread - avg_good_spread) * 0.3
            clamped = self._clamp_change("spread_threshold_bps", current_threshold, proposed)

            if abs(clamped - current_threshold) > 0.1:
                # Confidence based on separation between good and bad spreads
                separation = (avg_bad_spread - avg_good_spread) / avg_good_spread
                confidence = min(0.8, 0.3 + separation * 0.5)

                return CoachRecommendation(
                    parameter="spread_threshold_bps",
                    current_value=current_threshold,
                    recommended_value=round(clamped, 2),
                    confidence=round(confidence, 3),
                    reasoning=(
                        f"Losing trades avg entry spread={avg_bad_spread:.2f}bps vs "
                        f"winners={avg_good_spread:.2f}bps. "
                        f"Tighter spread filter may improve win rate."
                    ),
                )

        # If spreads are similar but threshold is very permissive, no recommendation
        return None

    def _analyze_confidence_threshold(
        self, labeled: Dict[str, List[Dict[str, Any]]]
    ) -> Optional[CoachRecommendation]:
        """Analyze signal confidence at entry for winning vs losing trades.

        If low-confidence entries disproportionately produce losses,
        recommend raising the confidence threshold.
        """
        good_trades = labeled["good"]
        bad_trades = labeled["bad"]
        all_trades = labeled["all"]

        def get_confidence(trade: Dict[str, Any]) -> Optional[float]:
            """Extract confidence from the signal context JSON."""
            ctx = trade.get("signal_context_json")
            if ctx is None:
                return None
            try:
                data = json.loads(ctx) if isinstance(ctx, str) else ctx
                return data.get("confidence")
            except (json.JSONDecodeError, TypeError, AttributeError):
                return None

        good_confs = [c for t in good_trades if (c := get_confidence(t)) is not None]
        bad_confs = [c for t in bad_trades if (c := get_confidence(t)) is not None]

        if len(good_confs) < 3 or len(bad_confs) < 3:
            return None

        avg_good_conf = statistics.mean(good_confs)
        avg_bad_conf = statistics.mean(bad_confs)
        current_threshold = self.config.strategy.confidence_threshold

        # If losing trades had significantly lower average confidence
        if avg_bad_conf < avg_good_conf * 0.85:
            # Place threshold between average bad and good confidence
            proposed = avg_bad_conf + (avg_good_conf - avg_bad_conf) * 0.4
            clamped = self._clamp_change("confidence_threshold", current_threshold, proposed)

            if abs(clamped - current_threshold) > 0.01:
                # Count how many bad trades would be filtered by new threshold
                filtered_count = sum(1 for c in bad_confs if c < clamped)
                filter_pct = filtered_count / len(bad_confs) if bad_confs else 0

                # Also check how many good trades would be filtered (collateral damage)
                good_filtered = sum(1 for c in good_confs if c < clamped)
                good_filter_pct = good_filtered / len(good_confs) if good_confs else 0

                # Only recommend if we filter more bad than good
                if filter_pct > good_filter_pct * 1.5:
                    separation = (avg_good_conf - avg_bad_conf) / avg_good_conf
                    confidence = min(0.8, 0.3 + separation * 0.5 + filter_pct * 0.2)

                    return CoachRecommendation(
                        parameter="confidence_threshold",
                        current_value=current_threshold,
                        recommended_value=round(clamped, 3),
                        confidence=round(confidence, 3),
                        reasoning=(
                            f"Losing trades avg confidence={avg_bad_conf:.3f} vs "
                            f"winners={avg_good_conf:.3f}. "
                            f"Raising threshold would filter {filter_pct:.0%} of losers "
                            f"vs {good_filter_pct:.0%} of winners."
                        ),
                    )

        return None

    def _clamp_change(self, param: str, current: float, proposed: float) -> float:
        """Clamp a proposed parameter change to safe bounds.

        1. Limit the change to max_change_pct of the current value.
        2. Clamp to the parameter's absolute min/max bounds.

        Args:
            param: Parameter name (must be in TUNABLE_PARAMS).
            current: Current parameter value.
            proposed: Proposed new value.

        Returns:
            The clamped value.
        """
        min_val, max_val = self.TUNABLE_PARAMS[param]
        max_delta = current * (self.max_change_pct / 100.0)

        # Clamp change magnitude
        clamped = max(current - max_delta, min(current + max_delta, proposed))

        # Clamp to absolute bounds
        clamped = max(min_val, min(max_val, clamped))

        return clamped
