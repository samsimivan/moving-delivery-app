"""Session analytics reporter for computing trading performance statistics."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from src.storage.database import Database


@dataclass(frozen=True, slots=True)
class SessionStats:
    """Computed statistics for a trading session."""

    total_trades: int = 0
    wins: int = 0
    losses: int = 0
    neutral: int = 0
    win_rate: float = 0.0
    avg_pnl: float = 0.0
    total_pnl: float = 0.0
    total_gross_pnl: float = 0.0
    total_fees: float = 0.0
    max_drawdown: float = 0.0
    avg_hold_time_s: float = 0.0
    profit_factor: float = 0.0
    sharpe_estimate: float = 0.0
    best_trade: float = 0.0
    worst_trade: float = 0.0
    avg_winner: float = 0.0
    avg_loser: float = 0.0
    avg_entry_slippage_bps: float = 0.0
    avg_exit_slippage_bps: float = 0.0
    avg_fill_delay_ms: float = 0.0


class SessionReporter:
    """Computes session statistics from trade results stored in the database.

    Usage:
        reporter = SessionReporter(db)
        stats = await reporter.compute_stats(limit=100)
        text = reporter.format_text(stats)
        data = reporter.format_dict(stats)
    """

    # PnL threshold in USD to classify as neutral (within fee noise)
    NEUTRAL_THRESHOLD = 0.01

    def __init__(self, db: Database) -> None:
        self.db = db

    async def compute_stats(
        self,
        trades: Optional[List[Dict[str, Any]]] = None,
        limit: int = 200,
    ) -> SessionStats:
        """Compute session statistics from trade results.

        Args:
            trades: Pre-fetched trade results (if None, fetched from DB).
            limit: Number of recent trades to fetch if trades is None.

        Returns:
            SessionStats dataclass with all computed metrics.
        """
        if trades is None:
            trades = await self.db.get_recent_trade_results(limit=limit)

        if not trades:
            return SessionStats()

        total = len(trades)
        net_pnls = [t["net_pnl"] for t in trades]
        gross_pnls = [t["gross_pnl"] for t in trades]
        fees_list = [t.get("fees", 0.0) or 0.0 for t in trades]

        # Win/loss/neutral classification
        wins = sum(1 for p in net_pnls if p > self.NEUTRAL_THRESHOLD)
        losses = sum(1 for p in net_pnls if p < -self.NEUTRAL_THRESHOLD)
        neutral = total - wins - losses

        win_rate = (wins / total * 100.0) if total > 0 else 0.0
        avg_pnl = sum(net_pnls) / total if total > 0 else 0.0
        total_pnl = sum(net_pnls)
        total_gross_pnl = sum(gross_pnls)
        total_fees = sum(fees_list)

        # Best / worst individual trades
        best_trade = max(net_pnls) if net_pnls else 0.0
        worst_trade = min(net_pnls) if net_pnls else 0.0

        # Average winner and loser
        winner_pnls = [p for p in net_pnls if p > self.NEUTRAL_THRESHOLD]
        loser_pnls = [p for p in net_pnls if p < -self.NEUTRAL_THRESHOLD]
        avg_winner = sum(winner_pnls) / len(winner_pnls) if winner_pnls else 0.0
        avg_loser = sum(loser_pnls) / len(loser_pnls) if loser_pnls else 0.0

        # Max drawdown (peak-to-trough of cumulative PnL)
        max_drawdown = self._compute_max_drawdown(net_pnls)

        # Average hold time
        hold_times = []
        for t in trades:
            entry_time = t.get("entry_time")
            exit_time = t.get("exit_time")
            if entry_time is not None and exit_time is not None:
                hold_times.append(exit_time - entry_time)
        avg_hold_time_s = sum(hold_times) / len(hold_times) if hold_times else 0.0

        # Profit factor = gross wins / abs(gross losses)
        gross_wins = sum(p for p in net_pnls if p > 0)
        gross_losses = abs(sum(p for p in net_pnls if p < 0))
        profit_factor = (gross_wins / gross_losses) if gross_losses > 0 else float("inf") if gross_wins > 0 else 0.0

        # Sharpe estimate (annualized, assuming ~250 trading days, ~100 trades/day)
        sharpe_estimate = self._compute_sharpe(net_pnls)

        # Slippage and delay averages
        entry_slippages = [
            t["entry_slippage_bps"]
            for t in trades
            if t.get("entry_slippage_bps") is not None
        ]
        exit_slippages = [
            t["exit_slippage_bps"]
            for t in trades
            if t.get("exit_slippage_bps") is not None
        ]
        fill_delays = [
            t["fill_delay_ms"]
            for t in trades
            if t.get("fill_delay_ms") is not None
        ]

        avg_entry_slippage = (
            sum(entry_slippages) / len(entry_slippages) if entry_slippages else 0.0
        )
        avg_exit_slippage = (
            sum(exit_slippages) / len(exit_slippages) if exit_slippages else 0.0
        )
        avg_fill_delay = (
            sum(fill_delays) / len(fill_delays) if fill_delays else 0.0
        )

        return SessionStats(
            total_trades=total,
            wins=wins,
            losses=losses,
            neutral=neutral,
            win_rate=win_rate,
            avg_pnl=avg_pnl,
            total_pnl=total_pnl,
            total_gross_pnl=total_gross_pnl,
            total_fees=total_fees,
            max_drawdown=max_drawdown,
            avg_hold_time_s=avg_hold_time_s,
            profit_factor=profit_factor,
            sharpe_estimate=sharpe_estimate,
            best_trade=best_trade,
            worst_trade=worst_trade,
            avg_winner=avg_winner,
            avg_loser=avg_loser,
            avg_entry_slippage_bps=avg_entry_slippage,
            avg_exit_slippage_bps=avg_exit_slippage,
            avg_fill_delay_ms=avg_fill_delay,
        )

    @staticmethod
    def _compute_max_drawdown(pnls: List[float]) -> float:
        """Compute maximum drawdown from a sequence of per-trade PnLs."""
        if not pnls:
            return 0.0

        cumulative = 0.0
        peak = 0.0
        max_dd = 0.0

        for pnl in pnls:
            cumulative += pnl
            if cumulative > peak:
                peak = cumulative
            dd = peak - cumulative
            if dd > max_dd:
                max_dd = dd

        return max_dd

    @staticmethod
    def _compute_sharpe(pnls: List[float], trades_per_day: float = 100.0) -> float:
        """Estimate annualized Sharpe ratio from per-trade PnLs.

        Uses per-trade mean and std dev, then scales by sqrt(trades_per_day * 250).
        """
        if len(pnls) < 2:
            return 0.0

        mean_pnl = sum(pnls) / len(pnls)
        variance = sum((p - mean_pnl) ** 2 for p in pnls) / (len(pnls) - 1)
        std_pnl = math.sqrt(variance) if variance > 0 else 0.0

        if std_pnl == 0.0:
            return 0.0

        per_trade_sharpe = mean_pnl / std_pnl
        annual_factor = math.sqrt(trades_per_day * 250)
        return per_trade_sharpe * annual_factor

    def format_dict(self, stats: SessionStats) -> Dict[str, Any]:
        """Format session stats as a dictionary suitable for JSON serialization."""
        return {
            "total_trades": stats.total_trades,
            "wins": stats.wins,
            "losses": stats.losses,
            "neutral": stats.neutral,
            "win_rate_pct": round(stats.win_rate, 2),
            "avg_pnl_usd": round(stats.avg_pnl, 6),
            "total_pnl_usd": round(stats.total_pnl, 6),
            "total_gross_pnl_usd": round(stats.total_gross_pnl, 6),
            "total_fees_usd": round(stats.total_fees, 6),
            "max_drawdown_usd": round(stats.max_drawdown, 6),
            "avg_hold_time_s": round(stats.avg_hold_time_s, 2),
            "profit_factor": round(stats.profit_factor, 3) if stats.profit_factor != float("inf") else "inf",
            "sharpe_estimate": round(stats.sharpe_estimate, 3),
            "best_trade_usd": round(stats.best_trade, 6),
            "worst_trade_usd": round(stats.worst_trade, 6),
            "avg_winner_usd": round(stats.avg_winner, 6),
            "avg_loser_usd": round(stats.avg_loser, 6),
            "avg_entry_slippage_bps": round(stats.avg_entry_slippage_bps, 3),
            "avg_exit_slippage_bps": round(stats.avg_exit_slippage_bps, 3),
            "avg_fill_delay_ms": round(stats.avg_fill_delay_ms, 2),
        }

    def format_text(self, stats: SessionStats) -> str:
        """Format session stats as a human-readable text summary."""
        pf_str = f"{stats.profit_factor:.3f}" if stats.profit_factor != float("inf") else "inf"

        lines = [
            "=" * 50,
            "  SESSION PERFORMANCE SUMMARY",
            "=" * 50,
            f"  Total Trades:       {stats.total_trades}",
            f"  Wins / Losses:      {stats.wins}W / {stats.losses}L / {stats.neutral}N",
            f"  Win Rate:           {stats.win_rate:.1f}%",
            "-" * 50,
            f"  Total PnL:          ${stats.total_pnl:+.4f}",
            f"  Gross PnL:          ${stats.total_gross_pnl:+.4f}",
            f"  Total Fees:         ${stats.total_fees:.4f}",
            f"  Avg PnL / Trade:    ${stats.avg_pnl:+.6f}",
            f"  Best Trade:         ${stats.best_trade:+.6f}",
            f"  Worst Trade:        ${stats.worst_trade:+.6f}",
            "-" * 50,
            f"  Avg Winner:         ${stats.avg_winner:+.6f}",
            f"  Avg Loser:          ${stats.avg_loser:+.6f}",
            f"  Profit Factor:      {pf_str}",
            f"  Sharpe (est.):      {stats.sharpe_estimate:.3f}",
            f"  Max Drawdown:       ${stats.max_drawdown:.4f}",
            "-" * 50,
            f"  Avg Hold Time:      {stats.avg_hold_time_s:.1f}s",
            f"  Avg Entry Slip:     {stats.avg_entry_slippage_bps:.2f} bps",
            f"  Avg Exit Slip:      {stats.avg_exit_slippage_bps:.2f} bps",
            f"  Avg Fill Delay:     {stats.avg_fill_delay_ms:.1f} ms",
            "=" * 50,
        ]
        return "\n".join(lines)
