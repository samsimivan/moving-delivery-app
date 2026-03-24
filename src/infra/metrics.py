"""Simple in-process metrics collector with optional HTTP exposure.

Provides counters and gauges for core trading metrics, accessible
via get_all() or an optional lightweight HTTP endpoint.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from typing import Any, Dict, Optional


class MetricsCollector:
    """Thread-safe metrics collector with counters and gauges.

    Counters: monotonically increasing integers (trades, orders, signals, errors, reconnects).
    Gauges: point-in-time float values (current_pnl, position_size, spread, balance).
    """

    # Default counter names
    DEFAULT_COUNTERS = ("trades", "orders", "signals", "errors", "reconnects")

    # Default gauge names
    DEFAULT_GAUGES = ("current_pnl", "position_size", "spread", "balance")

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: Dict[str, int] = {name: 0 for name in self.DEFAULT_COUNTERS}
        self._gauges: Dict[str, float] = {name: 0.0 for name in self.DEFAULT_GAUGES}
        self._start_time = time.monotonic()

    def increment(self, name: str, amount: int = 1) -> None:
        """Increment a counter by the given amount.

        Args:
            name: Counter name. Created automatically if it doesn't exist.
            amount: Amount to add (default 1).
        """
        with self._lock:
            self._counters[name] = self._counters.get(name, 0) + amount

    def set_gauge(self, name: str, value: float) -> None:
        """Set a gauge to the given value.

        Args:
            name: Gauge name. Created automatically if it doesn't exist.
            value: The value to set.
        """
        with self._lock:
            self._gauges[name] = value

    def get_counter(self, name: str) -> int:
        """Get the current value of a counter."""
        with self._lock:
            return self._counters.get(name, 0)

    def get_gauge(self, name: str) -> float:
        """Get the current value of a gauge."""
        with self._lock:
            return self._gauges.get(name, 0.0)

    def get_all(self) -> Dict[str, Any]:
        """Return a snapshot of all metrics as a dictionary.

        Returns:
            Dict with keys: counters, gauges, uptime_s, collected_at.
        """
        with self._lock:
            return {
                "counters": dict(self._counters),
                "gauges": dict(self._gauges),
                "uptime_s": round(time.monotonic() - self._start_time, 2),
                "collected_at": time.time(),
            }

    def reset_counter(self, name: str) -> None:
        """Reset a counter to zero."""
        with self._lock:
            if name in self._counters:
                self._counters[name] = 0

    def reset_all(self) -> None:
        """Reset all counters to zero and gauges to 0.0."""
        with self._lock:
            for key in self._counters:
                self._counters[key] = 0
            for key in self._gauges:
                self._gauges[key] = 0.0
            self._start_time = time.monotonic()


class MetricsHTTPServer:
    """Lightweight async HTTP server to expose metrics on a given port.

    Serves a single endpoint at /metrics returning JSON.

    Usage:
        server = MetricsHTTPServer(collector, port=8080)
        await server.start()
        ...
        await server.stop()
    """

    def __init__(self, collector: MetricsCollector, port: int = 8080, host: str = "0.0.0.0") -> None:
        self.collector = collector
        self.port = port
        self.host = host
        self._server: Optional[asyncio.AbstractServer] = None

    async def start(self) -> None:
        """Start the metrics HTTP server."""
        self._server = await asyncio.start_server(
            self._handle_connection, self.host, self.port
        )

    async def stop(self) -> None:
        """Stop the metrics HTTP server."""
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    async def _handle_connection(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        """Handle a single HTTP connection."""
        try:
            # Read the request (we only care about GET /metrics)
            request_line = await asyncio.wait_for(reader.readline(), timeout=5.0)
            # Consume remaining headers
            while True:
                line = await asyncio.wait_for(reader.readline(), timeout=5.0)
                if line == b"\r\n" or line == b"\n" or not line:
                    break

            request_str = request_line.decode("utf-8", errors="replace").strip()

            if request_str.startswith("GET /metrics") or request_str.startswith("GET / "):
                body = json.dumps(self.collector.get_all(), indent=2)
                response = (
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: application/json\r\n"
                    f"Content-Length: {len(body)}\r\n"
                    "Connection: close\r\n"
                    "\r\n"
                    f"{body}"
                )
            else:
                body = '{"error": "not found"}'
                response = (
                    "HTTP/1.1 404 Not Found\r\n"
                    "Content-Type: application/json\r\n"
                    f"Content-Length: {len(body)}\r\n"
                    "Connection: close\r\n"
                    "\r\n"
                    f"{body}"
                )

            writer.write(response.encode("utf-8"))
            await writer.drain()
        except (asyncio.TimeoutError, ConnectionResetError, OSError):
            pass
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except (ConnectionResetError, OSError):
                pass
