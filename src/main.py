"""Main entry point for the BTC/USDT scalping bot.

Orchestrates all components: market data, features, strategy, sizing,
risk, execution, profit/loss management, storage, and metrics.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import time
from typing import Any

import structlog
from dotenv import load_dotenv

from src.config import config_hash, load_config, _ns_to_dict
from src.execution.binance_client import BinanceRestClient, SymbolFilters
from src.execution.loss_defender import LossDefender
from src.execution.order_manager import OrderManager, OrderStateMachine
from src.execution.position_manager import PositionManager
from src.execution.profit_protector import ProfitProtector
from src.features.engine import FeatureEngine
from src.infra.logging_setup import setup_from_config
from src.infra.metrics import MetricsCollector, MetricsHTTPServer
from src.market_data.collector import MarketDataCollector
from src.models.domain import FeatureSnapshot, MarketSnapshot
from src.models.enums import (
    DeploymentMode,
    ExitReason,
    OrderState,
    PositionState,
    Side,
    SignalType,
)
from src.risk.risk_gate import RiskGate
from src.sizing.position_sizer import PositionSizer
from src.storage.database import Database
from src.strategy.intent_builder import IntentBuilder
from src.strategy.signal_engine import SignalEngine

logger = structlog.get_logger(__name__)


class ScalpingBot:
    """Main bot orchestrator with event-driven architecture."""

    def __init__(self, config_path: str = "config/default.yaml") -> None:
        load_dotenv()
        self.config = load_config(config_path)
        setup_from_config(self.config)

        self.mode = DeploymentMode(self.config.deployment.mode)
        self._running = False
        self._start_time = time.time()

        # Core components
        self.db = Database(self.config.storage.db_path)
        self.metrics = MetricsCollector()
        self.metrics_server = MetricsHTTPServer(
            self.metrics, port=self.config.deployment.metrics_port
        )

        # Market data
        self.collector = MarketDataCollector(self.config)
        self.feature_engine = FeatureEngine(self.config)

        # Strategy
        self.signal_engine = SignalEngine(self.config)
        self.intent_builder = IntentBuilder(self.config)
        self.sizer = PositionSizer(self.config)
        self.risk_gate = RiskGate(self.config)

        # Execution
        api_key = os.environ.get("BINANCE_API_KEY", "")
        api_secret = os.environ.get("BINANCE_API_SECRET", "")
        rest_url = (
            self.config.exchange.testnet_rest_url
            if self.config.exchange.testnet
            else self.config.exchange.prod_rest_url
        )
        self.rest_client = BinanceRestClient(
            api_key, api_secret, rest_url, self.config.exchange.recv_window
        )
        self.order_manager: OrderManager | None = None
        self.position_manager = PositionManager(
            self.config.exchange.symbol, self.config.risk.cooldown_after_exit_s
        )
        self.profit_protector = ProfitProtector(self.config)
        self.loss_defender = LossDefender(self.config)

        # State
        self._last_features: FeatureSnapshot | None = None
        self._last_snapshot: MarketSnapshot | None = None
        self._ws_task: asyncio.Task | None = None

    async def start(self) -> None:
        """Initialize all components and start the main loop."""
        logger.info(
            "bot.starting",
            mode=self.mode.value,
            symbol=self.config.exchange.symbol,
            testnet=self.config.exchange.testnet,
        )

        # Database
        await self.db.init_db()
        cfg_h = config_hash(self.config)
        await self.db.save_config_version(
            cfg_h, json.dumps(_ns_to_dict(self.config)), time.time()
        )

        # REST client and exchange filters
        await self.rest_client.start()
        symbol = self.config.exchange.symbol
        filters = await self.rest_client.get_exchange_info(symbol)
        self.order_manager = OrderManager(self.rest_client, filters)

        # Startup reconciliation
        if self.mode != DeploymentMode.SHADOW:
            open_orders = await self.rest_client.get_open_orders(symbol)
            btc_balance = await self.rest_client.get_balance(self.config.exchange.base_asset)
            await self.position_manager.reconcile_on_startup(open_orders, btc_balance)

        # Metrics HTTP server
        await self.metrics_server.start()

        # Market data WebSocket
        self._ws_task = await self.collector.start()

        self._running = True
        logger.info("bot.started")

        # Main loop
        try:
            await self._main_loop()
        except asyncio.CancelledError:
            logger.info("bot.cancelled")
        finally:
            await self.stop()

    async def stop(self) -> None:
        """Graceful shutdown."""
        logger.info("bot.stopping")
        self._running = False

        await self.collector.stop()
        await self.metrics_server.stop()
        await self.rest_client.close()
        await self.db.close()

        if self._ws_task and not self._ws_task.done():
            self._ws_task.cancel()
            try:
                await self._ws_task
            except asyncio.CancelledError:
                pass

        logger.info("bot.stopped")

    async def _main_loop(self) -> None:
        """Core event loop: tick at ~10Hz for responsive scalping."""
        tick_interval = 0.1  # 100ms
        heartbeat_interval = self.config.storage.heartbeat_interval_s
        last_heartbeat = 0.0

        while self._running:
            try:
                await self._tick()

                # Heartbeat
                now = time.time()
                if now - last_heartbeat >= heartbeat_interval:
                    await self._heartbeat()
                    last_heartbeat = now

            except Exception:
                logger.exception("bot.tick_error")
                self.metrics.increment("errors")

            await asyncio.sleep(tick_interval)

    async def _tick(self) -> None:
        """Single iteration of the main loop."""
        # 1. Get market snapshot
        snapshot = self.collector.snapshot()
        if snapshot is None:
            return

        self._last_snapshot = snapshot
        self.metrics.set_gauge("spread", snapshot.spread_bps)

        # 2. Compute features
        features = self.feature_engine.update(snapshot, self.collector.trade_buffer)
        self._last_features = features

        # 3. Update MFE/MAE for open positions
        if self.position_manager.state == PositionState.OPEN:
            self.position_manager.update_mfe_mae(snapshot.mid_price)
            await self._manage_open_position(snapshot, features)
            return

        # 4. Check cooldown
        if self.position_manager.state == PositionState.COOLDOWN:
            self.position_manager.check_cooldown()
            return

        # 5. Skip if not FLAT or in shadow mode logic
        if not self.position_manager.can_accept_signal():
            return

        # 6. Generate signal
        signal = self.signal_engine.evaluate(features, snapshot)
        if signal.signal_type == SignalType.NO_SIGNAL:
            return

        self.metrics.increment("signals")

        # 7. Build trade intent
        intent = self.intent_builder.build(signal, snapshot)
        if intent is None:
            return

        # 8. Size the trade
        balance = await self._get_balance()
        sized = self.sizer.compute(intent, balance, features)
        if sized.reject_reason:
            return

        # 9. Risk check
        assert self.order_manager is not None
        sized = self.risk_gate.check(
            sized,
            position_state=self.position_manager.state,
            has_active_entry=self.order_manager.has_active_entry(),
            has_active_exit=self.order_manager.has_active_exit(),
            market=snapshot,
            balance_usd=balance,
            symbol_min_notional=self.order_manager._filters.min_notional,
        )
        if not sized.risk_approved:
            await self.db.save_risk_event(
                "REJECTED", sized.reject_reason or "unknown",
                json.dumps(sized.sizing_factors),
            )
            return

        # 10. Execute (or shadow log)
        if self.mode == DeploymentMode.SHADOW:
            logger.info(
                "shadow.would_trade",
                side=intent.side.value,
                size=sized.final_size_base,
                entry=intent.entry_price,
            )
            await self.db.save_trade_intent(
                symbol=intent.symbol, side=intent.side.value,
                entry_price=intent.entry_price, stop_price=intent.stop_price,
                tp_price=intent.take_profit_price, max_hold_s=intent.max_hold_s,
                confidence=signal.confidence, candidate_size=sized.final_size_base,
                reason=signal.reason, slippage_tolerance=intent.slippage_tolerance,
            )
            return

        await self._execute_entry(sized, signal, features)

    async def _execute_entry(self, sized, signal, features) -> None:
        """Place entry order and begin position tracking."""
        assert self.order_manager is not None
        intent = sized.trade_intent

        # Begin position
        order = await self.order_manager.submit_entry(
            symbol=intent.symbol,
            side=intent.side.value,
            quantity=sized.final_size_base,
            price=intent.entry_price,
        )

        signal_ctx = {
            "signal_type": signal.signal_type.value,
            "confidence": signal.confidence,
            "reason": signal.reason,
        }
        feature_ctx = {
            "spread_bps": features.spread_bps,
            "momentum": features.momentum,
            "imbalance": features.imbalance,
            "volatility": features.volatility,
        }

        if order.state == OrderState.REJECTED:
            self.risk_gate.record_api_failure()
            self.metrics.increment("errors")
            return

        self.risk_gate.record_api_success()
        self.position_manager.begin_entry(order, signal_ctx, feature_ctx)
        self.metrics.increment("orders")

        # Wait for fill with timeout
        await self._wait_for_entry_fill(order, intent.symbol)

    async def _wait_for_entry_fill(self, order, symbol: str) -> None:
        """Poll for entry order fill within timeout."""
        assert self.order_manager is not None
        timeout = self.config.execution.entry_timeout_s
        start = time.time()

        while time.time() - start < timeout:
            synced = await self.order_manager.sync_order(order.client_order_id)
            if synced is None:
                break

            if synced.state == OrderState.FILLED:
                self.position_manager.on_entry_fill(synced)
                self.metrics.increment("trades")
                return

            if OrderStateMachine.is_terminal(synced.state):
                self.position_manager.on_entry_failed()
                return

            await asyncio.sleep(0.5)

        # Timeout — cancel entry
        await self.order_manager.cancel_order(order.client_order_id)
        synced = await self.order_manager.sync_order(order.client_order_id)
        if synced and synced.filled_quantity > 0:
            self.position_manager.on_entry_fill(synced)
            self.metrics.increment("trades")
        else:
            self.position_manager.on_entry_failed()

    async def _manage_open_position(self, snapshot: MarketSnapshot, features: FeatureSnapshot) -> None:
        """Check profit protection and loss defense for open positions."""
        position = self.position_manager.position
        if position is None:
            return

        # Loss defense checks
        should_exit, exit_reason = self.loss_defender.check(
            position, snapshot.mid_price, snapshot.is_stale,
            api_halted=self.risk_gate.is_halted(),
        )

        # Profit protection checks (only if loss defender didn't trigger)
        if not should_exit:
            stop_price, profit_reason = self.profit_protector.compute_dynamic_stop(
                position, snapshot.mid_price, snapshot.spread_bps,
            )
            if stop_price is not None and profit_reason is not None:
                should_exit = True
                exit_reason = profit_reason

        if should_exit and exit_reason is not None:
            await self._execute_exit(exit_reason, snapshot.mid_price)

    async def _execute_exit(self, exit_reason: ExitReason, current_price: float) -> None:
        """Place exit order and complete the trade."""
        assert self.order_manager is not None
        position = self.position_manager.position
        if position is None:
            return

        if not self.position_manager.begin_exit():
            return

        is_emergency = exit_reason in (
            ExitReason.STOP_LOSS, ExitReason.STALE_DATA,
            ExitReason.API_FAILURE, ExitReason.SLIPPAGE_ANOMALY,
        )

        order = await self.order_manager.submit_exit(
            symbol=position.symbol,
            side=Side.SELL.value,
            quantity=position.entry_filled,
            price=current_price,
            is_emergency=is_emergency,
        )

        if order.state == OrderState.REJECTED:
            # Emergency market sell as last resort
            if not is_emergency:
                order = await self.order_manager.submit_exit(
                    symbol=position.symbol,
                    side=Side.SELL.value,
                    quantity=position.entry_filled,
                    price=current_price,
                    is_emergency=True,
                )

        self.metrics.increment("orders")

        # Wait for fill
        await self._wait_for_exit_fill(order, exit_reason)

    async def _wait_for_exit_fill(self, order, exit_reason: ExitReason) -> None:
        """Poll for exit fill, with market fallback on timeout."""
        assert self.order_manager is not None
        timeout = self.config.execution.exit_timeout_s
        start = time.time()

        while time.time() - start < timeout:
            synced = await self.order_manager.sync_order(order.client_order_id)
            if synced is None:
                break

            if synced.state == OrderState.FILLED:
                await self._complete_trade(synced, exit_reason)
                return

            if OrderStateMachine.is_terminal(synced.state):
                break

            await asyncio.sleep(0.5)

        # Timeout — try market order
        position = self.position_manager.position
        if position and position.entry_filled > 0:
            await self.order_manager.cancel_order(order.client_order_id)
            market_order = await self.order_manager.submit_exit(
                symbol=position.symbol,
                side=Side.SELL.value,
                quantity=position.entry_filled,
                price=0,
                is_emergency=True,
            )
            # Give market order a moment
            await asyncio.sleep(1.0)
            synced = await self.order_manager.sync_order(market_order.client_order_id)
            if synced and synced.state == OrderState.FILLED:
                await self._complete_trade(synced, exit_reason)
                return

        # If we still can't exit, halt
        self.position_manager.halt()
        self.risk_gate.halt()
        logger.error("bot.exit_failed_halt")

    async def _complete_trade(self, exit_order, exit_reason: ExitReason) -> None:
        """Record trade result and update all trackers."""
        result = self.position_manager.on_exit_fill(exit_order, exit_reason)
        if result is None:
            return

        # Record in sizer and risk gate
        is_win = result.net_pnl > 0
        self.sizer.record_outcome(is_win)
        self.risk_gate.record_trade_result(result.net_pnl)

        # Update metrics
        self.metrics.set_gauge("current_pnl", result.net_pnl)

        # Persist to database
        pos = result.position
        pos_id = await self.db.save_position(
            symbol=pos.symbol,
            side=pos.side,
            state=PositionState.COOLDOWN.value,
            entry_price=pos.entry_price,
            entry_quantity=pos.entry_quantity,
            entry_filled=pos.entry_filled,
            exit_price=pos.exit_price,
            exit_filled=pos.exit_filled,
            max_fav_excursion=pos.max_favorable_excursion,
            max_adv_excursion=pos.max_adverse_excursion,
            entry_time=pos.entry_time,
            exit_time=pos.exit_time,
            exit_reason=exit_reason.value,
            signal_context_json=json.dumps(pos.signal_context),
            feature_context_json=json.dumps(pos.feature_context),
        )
        await self.db.save_trade_result(
            position_id=pos_id,
            gross_pnl=result.gross_pnl,
            net_pnl=result.net_pnl,
            fees=result.fees,
            fill_delay_ms=result.fill_delay_ms,
        )

        logger.info(
            "trade.completed",
            net_pnl=round(result.net_pnl, 4),
            exit_reason=exit_reason.value,
        )

    async def _get_balance(self) -> float:
        """Get quote asset balance. Cache briefly for performance."""
        try:
            balance = await self.rest_client.get_balance(self.config.exchange.quote_asset)
            self.metrics.set_gauge("balance", balance)
            return balance
        except Exception:
            logger.warning("bot.balance_fetch_failed")
            return 0.0

    async def _heartbeat(self) -> None:
        """Periodic health check and status persistence."""
        uptime = time.time() - self._start_time
        await self.db.save_heartbeat(
            position_state=self.position_manager.state.value,
            order_count=self.metrics.get_counter("orders"),
            uptime_s=uptime,
            last_trade_time=self.position_manager.last_trade_time or None,
        )


def main() -> None:
    """Entry point."""
    bot = ScalpingBot()

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    # Graceful shutdown on SIGINT/SIGTERM
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, lambda: asyncio.ensure_future(bot.stop()))

    try:
        loop.run_until_complete(bot.start())
    except KeyboardInterrupt:
        loop.run_until_complete(bot.stop())
    finally:
        loop.close()


if __name__ == "__main__":
    main()
