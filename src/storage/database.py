"""Async SQLite database layer for persisting all trading data."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import aiosqlite


class Database:
    """Async SQLite database for the BTC/USDT scalper.

    Stores market snapshots, features, signals, trade lifecycle data,
    risk events, heartbeats, coach recommendations, and config versions.
    """

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        self._db: Optional[aiosqlite.Connection] = None

    async def _get_db(self) -> aiosqlite.Connection:
        if self._db is None:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
            self._db = await aiosqlite.connect(self.db_path)
            self._db.row_factory = aiosqlite.Row
            await self._db.execute("PRAGMA journal_mode=WAL")
            await self._db.execute("PRAGMA synchronous=NORMAL")
            await self._db.execute("PRAGMA foreign_keys=ON")
        return self._db

    # ------------------------------------------------------------------
    # Schema creation
    # ------------------------------------------------------------------

    async def init_db(self) -> None:
        """Create all tables if they do not exist."""
        db = await self._get_db()

        await db.executescript(
            """
            CREATE TABLE IF NOT EXISTS market_snapshots (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                bid             REAL    NOT NULL,
                ask             REAL    NOT NULL,
                mid             REAL    NOT NULL,
                spread_bps      REAL    NOT NULL,
                last_trade_price REAL,
                last_trade_qty  REAL,
                is_stale        INTEGER NOT NULL DEFAULT 0,
                timestamp       REAL    NOT NULL
            );

            CREATE TABLE IF NOT EXISTS feature_snapshots (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                spread_bps      REAL    NOT NULL,
                momentum        REAL    NOT NULL,
                imbalance       REAL    NOT NULL,
                volatility      REAL    NOT NULL,
                micro_impulse   REAL    NOT NULL,
                timestamp       REAL    NOT NULL
            );

            CREATE TABLE IF NOT EXISTS signals (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                signal_type     TEXT    NOT NULL,
                confidence      REAL    NOT NULL,
                reason          TEXT    NOT NULL DEFAULT '',
                features_json   TEXT    NOT NULL,
                timestamp       REAL    NOT NULL
            );

            CREATE TABLE IF NOT EXISTS trade_intents (
                id                  INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol              TEXT    NOT NULL,
                side                TEXT    NOT NULL,
                entry_price         REAL    NOT NULL,
                stop_price          REAL    NOT NULL,
                tp_price            REAL    NOT NULL,
                max_hold_s          REAL    NOT NULL,
                confidence          REAL    NOT NULL,
                candidate_size      REAL    NOT NULL,
                reason              TEXT    NOT NULL DEFAULT '',
                slippage_tolerance  REAL    NOT NULL,
                created_at          REAL    NOT NULL
            );

            CREATE TABLE IF NOT EXISTS orders (
                id                  INTEGER PRIMARY KEY AUTOINCREMENT,
                client_order_id     TEXT    NOT NULL,
                exchange_order_id   TEXT,
                symbol              TEXT    NOT NULL,
                side                TEXT    NOT NULL,
                order_type          TEXT    NOT NULL,
                price               REAL,
                quantity            REAL    NOT NULL,
                filled_quantity     REAL    NOT NULL DEFAULT 0,
                state               TEXT    NOT NULL,
                reject_reason       TEXT,
                created_at          REAL    NOT NULL,
                updated_at          REAL    NOT NULL
            );

            CREATE TABLE IF NOT EXISTS positions (
                id                  INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol              TEXT    NOT NULL,
                side                TEXT    NOT NULL,
                state               TEXT    NOT NULL,
                entry_order_id      INTEGER,
                exit_order_id       INTEGER,
                entry_price         REAL,
                entry_quantity      REAL,
                entry_filled        REAL    NOT NULL DEFAULT 0,
                exit_price          REAL,
                exit_filled         REAL    NOT NULL DEFAULT 0,
                unrealized_pnl     REAL    NOT NULL DEFAULT 0,
                max_fav_excursion   REAL    NOT NULL DEFAULT 0,
                max_adv_excursion   REAL    NOT NULL DEFAULT 0,
                entry_time          REAL,
                exit_time           REAL,
                exit_reason         TEXT,
                signal_context_json TEXT,
                feature_context_json TEXT
            );

            CREATE TABLE IF NOT EXISTS trade_results (
                id                  INTEGER PRIMARY KEY AUTOINCREMENT,
                position_id         INTEGER NOT NULL,
                gross_pnl           REAL    NOT NULL,
                net_pnl             REAL    NOT NULL,
                fees                REAL    NOT NULL DEFAULT 0,
                fill_delay_ms       REAL,
                entry_slippage_bps  REAL,
                exit_slippage_bps   REAL,
                created_at          REAL    NOT NULL,
                FOREIGN KEY (position_id) REFERENCES positions(id)
            );

            CREATE TABLE IF NOT EXISTS risk_events (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                event_type      TEXT    NOT NULL,
                reason          TEXT    NOT NULL,
                details_json    TEXT,
                timestamp       REAL    NOT NULL
            );

            CREATE TABLE IF NOT EXISTS heartbeats (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                position_state  TEXT    NOT NULL,
                order_count     INTEGER NOT NULL DEFAULT 0,
                uptime_s        REAL    NOT NULL,
                last_trade_time REAL,
                timestamp       REAL    NOT NULL
            );

            CREATE TABLE IF NOT EXISTS coach_recommendations (
                id                  INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id          TEXT    NOT NULL,
                parameter           TEXT    NOT NULL,
                current_value       REAL    NOT NULL,
                recommended_value   REAL    NOT NULL,
                confidence          REAL    NOT NULL,
                reasoning           TEXT    NOT NULL DEFAULT '',
                created_at          REAL    NOT NULL
            );

            CREATE TABLE IF NOT EXISTS config_versions (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                config_hash     TEXT    NOT NULL,
                config_json     TEXT    NOT NULL,
                activated_at    REAL    NOT NULL
            );

            -- Indexes for common queries
            CREATE INDEX IF NOT EXISTS idx_market_snapshots_ts
                ON market_snapshots(timestamp);
            CREATE INDEX IF NOT EXISTS idx_feature_snapshots_ts
                ON feature_snapshots(timestamp);
            CREATE INDEX IF NOT EXISTS idx_signals_ts
                ON signals(timestamp);
            CREATE INDEX IF NOT EXISTS idx_trade_results_created
                ON trade_results(created_at);
            CREATE INDEX IF NOT EXISTS idx_positions_state
                ON positions(state);
            CREATE INDEX IF NOT EXISTS idx_orders_state
                ON orders(state);
            CREATE INDEX IF NOT EXISTS idx_risk_events_ts
                ON risk_events(timestamp);
            CREATE INDEX IF NOT EXISTS idx_heartbeats_ts
                ON heartbeats(timestamp);
            CREATE INDEX IF NOT EXISTS idx_coach_recs_session
                ON coach_recommendations(session_id);
            """
        )
        await db.commit()

    # ------------------------------------------------------------------
    # Save helpers
    # ------------------------------------------------------------------

    async def save_market_snapshot(
        self,
        bid: float,
        ask: float,
        mid: float,
        spread_bps: float,
        last_trade_price: Optional[float] = None,
        last_trade_qty: Optional[float] = None,
        is_stale: bool = False,
        timestamp: Optional[float] = None,
    ) -> int:
        db = await self._get_db()
        ts = timestamp or time.time()
        cursor = await db.execute(
            """INSERT INTO market_snapshots
               (bid, ask, mid, spread_bps, last_trade_price, last_trade_qty, is_stale, timestamp)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (bid, ask, mid, spread_bps, last_trade_price, last_trade_qty, int(is_stale), ts),
        )
        await db.commit()
        return cursor.lastrowid  # type: ignore[return-value]

    async def save_feature_snapshot(
        self,
        spread_bps: float,
        momentum: float,
        imbalance: float,
        volatility: float,
        micro_impulse: float,
        timestamp: Optional[float] = None,
    ) -> int:
        db = await self._get_db()
        ts = timestamp or time.time()
        cursor = await db.execute(
            """INSERT INTO feature_snapshots
               (spread_bps, momentum, imbalance, volatility, micro_impulse, timestamp)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (spread_bps, momentum, imbalance, volatility, micro_impulse, ts),
        )
        await db.commit()
        return cursor.lastrowid  # type: ignore[return-value]

    async def save_signal(
        self,
        signal_type: str,
        confidence: float,
        reason: str,
        features_json: str,
        timestamp: Optional[float] = None,
    ) -> int:
        db = await self._get_db()
        ts = timestamp or time.time()
        cursor = await db.execute(
            """INSERT INTO signals
               (signal_type, confidence, reason, features_json, timestamp)
               VALUES (?, ?, ?, ?, ?)""",
            (signal_type, confidence, reason, features_json, ts),
        )
        await db.commit()
        return cursor.lastrowid  # type: ignore[return-value]

    async def save_trade_intent(
        self,
        symbol: str,
        side: str,
        entry_price: float,
        stop_price: float,
        tp_price: float,
        max_hold_s: float,
        confidence: float,
        candidate_size: float,
        reason: str = "",
        slippage_tolerance: float = 0.0,
        created_at: Optional[float] = None,
    ) -> int:
        db = await self._get_db()
        ts = created_at or time.time()
        cursor = await db.execute(
            """INSERT INTO trade_intents
               (symbol, side, entry_price, stop_price, tp_price, max_hold_s,
                confidence, candidate_size, reason, slippage_tolerance, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                symbol, side, entry_price, stop_price, tp_price,
                max_hold_s, confidence, candidate_size, reason,
                slippage_tolerance, ts,
            ),
        )
        await db.commit()
        return cursor.lastrowid  # type: ignore[return-value]

    async def save_order(
        self,
        client_order_id: str,
        symbol: str,
        side: str,
        order_type: str,
        quantity: float,
        price: Optional[float] = None,
        exchange_order_id: Optional[str] = None,
        filled_quantity: float = 0.0,
        state: str = "CREATED",
        reject_reason: Optional[str] = None,
        created_at: Optional[float] = None,
        updated_at: Optional[float] = None,
    ) -> int:
        db = await self._get_db()
        now = time.time()
        cursor = await db.execute(
            """INSERT INTO orders
               (client_order_id, exchange_order_id, symbol, side, order_type,
                price, quantity, filled_quantity, state, reject_reason,
                created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                client_order_id, exchange_order_id, symbol, side, order_type,
                price, quantity, filled_quantity, state, reject_reason,
                created_at or now, updated_at or now,
            ),
        )
        await db.commit()
        return cursor.lastrowid  # type: ignore[return-value]

    async def save_position(
        self,
        symbol: str,
        side: str,
        state: str,
        entry_order_id: Optional[int] = None,
        exit_order_id: Optional[int] = None,
        entry_price: Optional[float] = None,
        entry_quantity: Optional[float] = None,
        entry_filled: float = 0.0,
        exit_price: Optional[float] = None,
        exit_filled: float = 0.0,
        unrealized_pnl: float = 0.0,
        max_fav_excursion: float = 0.0,
        max_adv_excursion: float = 0.0,
        entry_time: Optional[float] = None,
        exit_time: Optional[float] = None,
        exit_reason: Optional[str] = None,
        signal_context_json: Optional[str] = None,
        feature_context_json: Optional[str] = None,
    ) -> int:
        db = await self._get_db()
        cursor = await db.execute(
            """INSERT INTO positions
               (symbol, side, state, entry_order_id, exit_order_id,
                entry_price, entry_quantity, entry_filled, exit_price, exit_filled,
                unrealized_pnl, max_fav_excursion, max_adv_excursion,
                entry_time, exit_time, exit_reason,
                signal_context_json, feature_context_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                symbol, side, state, entry_order_id, exit_order_id,
                entry_price, entry_quantity, entry_filled, exit_price, exit_filled,
                unrealized_pnl, max_fav_excursion, max_adv_excursion,
                entry_time, exit_time, exit_reason,
                signal_context_json, feature_context_json,
            ),
        )
        await db.commit()
        return cursor.lastrowid  # type: ignore[return-value]

    async def save_trade_result(
        self,
        position_id: int,
        gross_pnl: float,
        net_pnl: float,
        fees: float = 0.0,
        fill_delay_ms: Optional[float] = None,
        entry_slippage_bps: Optional[float] = None,
        exit_slippage_bps: Optional[float] = None,
        created_at: Optional[float] = None,
    ) -> int:
        db = await self._get_db()
        ts = created_at or time.time()
        cursor = await db.execute(
            """INSERT INTO trade_results
               (position_id, gross_pnl, net_pnl, fees,
                fill_delay_ms, entry_slippage_bps, exit_slippage_bps, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                position_id, gross_pnl, net_pnl, fees,
                fill_delay_ms, entry_slippage_bps, exit_slippage_bps, ts,
            ),
        )
        await db.commit()
        return cursor.lastrowid  # type: ignore[return-value]

    async def save_risk_event(
        self,
        event_type: str,
        reason: str,
        details_json: Optional[str] = None,
        timestamp: Optional[float] = None,
    ) -> int:
        db = await self._get_db()
        ts = timestamp or time.time()
        cursor = await db.execute(
            """INSERT INTO risk_events (event_type, reason, details_json, timestamp)
               VALUES (?, ?, ?, ?)""",
            (event_type, reason, details_json, ts),
        )
        await db.commit()
        return cursor.lastrowid  # type: ignore[return-value]

    async def save_heartbeat(
        self,
        position_state: str,
        order_count: int,
        uptime_s: float,
        last_trade_time: Optional[float] = None,
        timestamp: Optional[float] = None,
    ) -> int:
        db = await self._get_db()
        ts = timestamp or time.time()
        cursor = await db.execute(
            """INSERT INTO heartbeats
               (position_state, order_count, uptime_s, last_trade_time, timestamp)
               VALUES (?, ?, ?, ?, ?)""",
            (position_state, order_count, uptime_s, last_trade_time, ts),
        )
        await db.commit()
        return cursor.lastrowid  # type: ignore[return-value]

    async def save_coach_recommendation(
        self,
        session_id: str,
        parameter: str,
        current_value: float,
        recommended_value: float,
        confidence: float,
        reasoning: str = "",
        created_at: Optional[float] = None,
    ) -> int:
        db = await self._get_db()
        ts = created_at or time.time()
        cursor = await db.execute(
            """INSERT INTO coach_recommendations
               (session_id, parameter, current_value, recommended_value,
                confidence, reasoning, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (session_id, parameter, current_value, recommended_value, confidence, reasoning, ts),
        )
        await db.commit()
        return cursor.lastrowid  # type: ignore[return-value]

    async def save_config_version(
        self,
        config_hash: str,
        config_json: str,
        activated_at: Optional[float] = None,
    ) -> int:
        db = await self._get_db()
        ts = activated_at or time.time()
        cursor = await db.execute(
            """INSERT INTO config_versions (config_hash, config_json, activated_at)
               VALUES (?, ?, ?)""",
            (config_hash, config_json, ts),
        )
        await db.commit()
        return cursor.lastrowid  # type: ignore[return-value]

    # ------------------------------------------------------------------
    # Query helpers
    # ------------------------------------------------------------------

    async def get_recent_trade_results(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Return the most recent trade results joined with position data."""
        db = await self._get_db()
        cursor = await db.execute(
            """
            SELECT
                tr.id, tr.position_id, tr.gross_pnl, tr.net_pnl, tr.fees,
                tr.fill_delay_ms, tr.entry_slippage_bps, tr.exit_slippage_bps,
                tr.created_at,
                p.symbol, p.side, p.entry_price, p.exit_price,
                p.entry_filled, p.exit_filled,
                p.entry_time, p.exit_time, p.exit_reason,
                p.max_fav_excursion, p.max_adv_excursion,
                p.signal_context_json, p.feature_context_json
            FROM trade_results tr
            JOIN positions p ON tr.position_id = p.id
            ORDER BY tr.created_at DESC
            LIMIT ?
            """,
            (limit,),
        )
        rows = await cursor.fetchall()
        return [dict(row) for row in rows]

    async def get_daily_pnl(self) -> Dict[str, float]:
        """Return aggregate PnL stats for the current UTC day."""
        db = await self._get_db()
        # Calculate start of current UTC day
        import datetime

        now = datetime.datetime.now(datetime.timezone.utc)
        day_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
        day_start_ts = day_start.timestamp()

        cursor = await db.execute(
            """
            SELECT
                COALESCE(SUM(net_pnl), 0)   AS total_net_pnl,
                COALESCE(SUM(gross_pnl), 0)  AS total_gross_pnl,
                COALESCE(SUM(fees), 0)       AS total_fees,
                COUNT(*)                     AS trade_count,
                COALESCE(SUM(CASE WHEN net_pnl > 0 THEN 1 ELSE 0 END), 0) AS wins,
                COALESCE(SUM(CASE WHEN net_pnl < 0 THEN 1 ELSE 0 END), 0) AS losses
            FROM trade_results
            WHERE created_at >= ?
            """,
            (day_start_ts,),
        )
        row = await cursor.fetchone()
        if row is None:
            return {
                "total_net_pnl": 0.0,
                "total_gross_pnl": 0.0,
                "total_fees": 0.0,
                "trade_count": 0,
                "wins": 0,
                "losses": 0,
                "win_rate": 0.0,
            }
        result = dict(row)
        count = result["trade_count"]
        result["win_rate"] = (result["wins"] / count * 100.0) if count > 0 else 0.0
        return result

    async def get_session_trades(self, session_id: str) -> List[Dict[str, Any]]:
        """Return all trade results associated with a coach session_id.

        Session trades are identified by coach_recommendations that share the
        same session_id. We find the time range and return all trade results
        within that window.
        """
        db = await self._get_db()

        # Get the time bounds of the session from coach_recommendations
        cursor = await db.execute(
            """
            SELECT MIN(created_at) AS session_start, MAX(created_at) AS session_end
            FROM coach_recommendations
            WHERE session_id = ?
            """,
            (session_id,),
        )
        bounds = await cursor.fetchone()
        if bounds is None or bounds["session_start"] is None:
            # Fallback: treat session_id as a timestamp-based key
            # and return all trades (useful for first-time analysis)
            return await self.get_recent_trade_results(limit=500)

        # Fetch trade results that fall within the session window with some margin
        session_start = bounds["session_start"]
        cursor = await db.execute(
            """
            SELECT
                tr.id, tr.position_id, tr.gross_pnl, tr.net_pnl, tr.fees,
                tr.fill_delay_ms, tr.entry_slippage_bps, tr.exit_slippage_bps,
                tr.created_at,
                p.symbol, p.side, p.entry_price, p.exit_price,
                p.entry_filled, p.exit_filled,
                p.entry_time, p.exit_time, p.exit_reason,
                p.max_fav_excursion, p.max_adv_excursion,
                p.signal_context_json, p.feature_context_json
            FROM trade_results tr
            JOIN positions p ON tr.position_id = p.id
            WHERE tr.created_at <= ?
            ORDER BY tr.created_at DESC
            """,
            (session_start,),
        )
        rows = await cursor.fetchall()
        return [dict(row) for row in rows]

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def close(self) -> None:
        """Gracefully close the database connection."""
        if self._db is not None:
            await self._db.close()
            self._db = None
