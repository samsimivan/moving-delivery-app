"""Async REST client for Binance Spot with HMAC signing."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import time
from typing import Any, Optional
from urllib.parse import urlencode

import aiohttp
import structlog

logger = structlog.get_logger(__name__)


class SymbolFilters:
    """Parsed exchange filters for a trading symbol."""

    def __init__(self, info: dict[str, Any]) -> None:
        self.min_qty: float = 0.0
        self.max_qty: float = 0.0
        self.step_size: float = 0.0
        self.min_price: float = 0.0
        self.max_price: float = 0.0
        self.tick_size: float = 0.0
        self.min_notional: float = 0.0
        self.base_precision: int = 8
        self.quote_precision: int = 8
        self._parse(info)

    def _parse(self, info: dict[str, Any]) -> None:
        self.base_precision = info.get("baseAssetPrecision", 8)
        self.quote_precision = info.get("quoteAssetPrecision", 8)
        for f in info.get("filters", []):
            ft = f.get("filterType", "")
            if ft == "LOT_SIZE":
                self.min_qty = float(f["minQty"])
                self.max_qty = float(f["maxQty"])
                self.step_size = float(f["stepSize"])
            elif ft == "PRICE_FILTER":
                self.min_price = float(f["minPrice"])
                self.max_price = float(f["maxPrice"])
                self.tick_size = float(f["tickSize"])
            elif ft in ("MIN_NOTIONAL", "NOTIONAL"):
                self.min_notional = float(f.get("minNotional", 0))

    def round_quantity(self, qty: float) -> float:
        if self.step_size > 0:
            precision = self._decimal_places(self.step_size)
            qty = qty - (qty % self.step_size)
            return round(qty, precision)
        return round(qty, self.base_precision)

    def round_price(self, price: float) -> float:
        if self.tick_size > 0:
            precision = self._decimal_places(self.tick_size)
            price = price - (price % self.tick_size)
            return round(price, precision)
        return round(price, self.quote_precision)

    def validate_order(self, price: float, quantity: float) -> tuple[bool, str]:
        if quantity < self.min_qty:
            return False, f"qty {quantity} < min {self.min_qty}"
        if quantity > self.max_qty:
            return False, f"qty {quantity} > max {self.max_qty}"
        if price * quantity < self.min_notional:
            return False, f"notional {price * quantity:.2f} < min {self.min_notional}"
        if self.tick_size > 0 and price < self.min_price:
            return False, f"price {price} < min {self.min_price}"
        return True, ""

    @staticmethod
    def _decimal_places(value: float) -> int:
        s = f"{value:.12f}".rstrip("0")
        if "." in s:
            return len(s.split(".")[1])
        return 0


class BinanceRestClient:
    """Async REST client for Binance Spot API."""

    def __init__(
        self,
        api_key: str,
        api_secret: str,
        base_url: str,
        recv_window: int = 5000,
    ) -> None:
        self.api_key = api_key
        self.api_secret = api_secret
        self.base_url = base_url.rstrip("/")
        self.recv_window = recv_window
        self._session: Optional[aiohttp.ClientSession] = None
        self._filters: dict[str, SymbolFilters] = {}

    async def start(self) -> None:
        self._session = aiohttp.ClientSession(
            headers={"X-MBX-APIKEY": self.api_key},
            timeout=aiohttp.ClientTimeout(total=10),
        )

    async def close(self) -> None:
        if self._session:
            await self._session.close()
            self._session = None

    def _sign(self, params: dict[str, Any]) -> dict[str, Any]:
        params["timestamp"] = int(time.time() * 1000)
        params["recvWindow"] = self.recv_window
        query = urlencode(params)
        signature = hmac.new(
            self.api_secret.encode(), query.encode(), hashlib.sha256
        ).hexdigest()
        params["signature"] = signature
        return params

    async def _request(
        self,
        method: str,
        path: str,
        params: dict[str, Any] | None = None,
        signed: bool = False,
        max_retries: int = 2,
    ) -> dict[str, Any]:
        if self._session is None:
            raise RuntimeError("Client not started. Call start() first.")

        params = params or {}
        if signed:
            params = self._sign(params)

        url = f"{self.base_url}{path}"

        for attempt in range(max_retries + 1):
            try:
                if method == "GET":
                    resp = await self._session.get(url, params=params)
                elif method == "POST":
                    resp = await self._session.post(url, params=params)
                elif method == "DELETE":
                    resp = await self._session.delete(url, params=params)
                else:
                    raise ValueError(f"Unsupported method: {method}")

                data = await resp.json()

                if resp.status == 200:
                    return data

                # Rate limit
                if resp.status == 429:
                    retry_after = int(resp.headers.get("Retry-After", "5"))
                    logger.warning("binance.rate_limited", retry_after=retry_after)
                    await asyncio.sleep(retry_after)
                    continue

                # Server error — retry
                if resp.status >= 500 and attempt < max_retries:
                    logger.warning(
                        "binance.server_error",
                        status=resp.status,
                        attempt=attempt + 1,
                    )
                    await asyncio.sleep(1.0 * (attempt + 1))
                    continue

                # Client error or exhausted retries
                error_msg = data.get("msg", str(data))
                error_code = data.get("code", resp.status)
                logger.error(
                    "binance.api_error",
                    status=resp.status,
                    code=error_code,
                    msg=error_msg,
                    path=path,
                )
                raise BinanceAPIError(error_code, error_msg)

            except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
                if attempt < max_retries:
                    logger.warning(
                        "binance.network_error",
                        error=str(exc),
                        attempt=attempt + 1,
                    )
                    await asyncio.sleep(1.0 * (attempt + 1))
                    continue
                raise

        raise BinanceAPIError(-1, "Max retries exceeded")

    # ------------------------------------------------------------------
    # Public API methods
    # ------------------------------------------------------------------

    async def get_exchange_info(self, symbol: str) -> SymbolFilters:
        """Fetch and parse exchange filters for a symbol."""
        if symbol in self._filters:
            return self._filters[symbol]

        data = await self._request("GET", "/api/v3/exchangeInfo", {"symbol": symbol})
        symbols = data.get("symbols", [])
        if not symbols:
            raise BinanceAPIError(-1, f"Symbol {symbol} not found")

        filters = SymbolFilters(symbols[0])
        self._filters[symbol] = filters
        logger.info(
            "binance.filters_loaded",
            symbol=symbol,
            min_qty=filters.min_qty,
            step_size=filters.step_size,
            tick_size=filters.tick_size,
            min_notional=filters.min_notional,
        )
        return filters

    async def get_balance(self, asset: str = "USDT") -> float:
        """Get free balance for an asset."""
        data = await self._request("GET", "/api/v3/account", signed=True)
        for bal in data.get("balances", []):
            if bal["asset"] == asset:
                return float(bal["free"])
        return 0.0

    async def place_limit_order(
        self,
        symbol: str,
        side: str,
        quantity: float,
        price: float,
        client_order_id: str | None = None,
    ) -> dict[str, Any]:
        """Place a limit GTC order."""
        params: dict[str, Any] = {
            "symbol": symbol,
            "side": side,
            "type": "LIMIT",
            "timeInForce": "GTC",
            "quantity": str(quantity),
            "price": str(price),
        }
        if client_order_id:
            params["newClientOrderId"] = client_order_id

        result = await self._request("POST", "/api/v3/order", params, signed=True)
        logger.info(
            "binance.order_placed",
            order_id=result.get("orderId"),
            client_id=result.get("clientOrderId"),
            side=side,
            qty=quantity,
            price=price,
        )
        return result

    async def place_market_order(
        self,
        symbol: str,
        side: str,
        quantity: float,
        client_order_id: str | None = None,
    ) -> dict[str, Any]:
        """Place a market order."""
        params: dict[str, Any] = {
            "symbol": symbol,
            "side": side,
            "type": "MARKET",
            "quantity": str(quantity),
        }
        if client_order_id:
            params["newClientOrderId"] = client_order_id

        result = await self._request("POST", "/api/v3/order", params, signed=True)
        logger.info(
            "binance.market_order",
            order_id=result.get("orderId"),
            side=side,
            qty=quantity,
        )
        return result

    async def cancel_order(
        self,
        symbol: str,
        order_id: str | None = None,
        client_order_id: str | None = None,
    ) -> dict[str, Any]:
        """Cancel an open order."""
        params: dict[str, Any] = {"symbol": symbol}
        if order_id:
            params["orderId"] = order_id
        if client_order_id:
            params["origClientOrderId"] = client_order_id

        result = await self._request("DELETE", "/api/v3/order", params, signed=True)
        logger.info(
            "binance.order_canceled",
            order_id=result.get("orderId"),
        )
        return result

    async def get_order_status(
        self,
        symbol: str,
        order_id: str | None = None,
        client_order_id: str | None = None,
    ) -> dict[str, Any]:
        """Query order status."""
        params: dict[str, Any] = {"symbol": symbol}
        if order_id:
            params["orderId"] = order_id
        if client_order_id:
            params["origClientOrderId"] = client_order_id

        return await self._request("GET", "/api/v3/order", params, signed=True)

    async def get_open_orders(self, symbol: str) -> list[dict[str, Any]]:
        """Get all open orders for a symbol."""
        return await self._request(
            "GET", "/api/v3/openOrders", {"symbol": symbol}, signed=True
        )


class BinanceAPIError(Exception):
    """Binance API error with code and message."""

    def __init__(self, code: int, msg: str) -> None:
        self.code = code
        self.msg = msg
        super().__init__(f"Binance API Error [{code}]: {msg}")
