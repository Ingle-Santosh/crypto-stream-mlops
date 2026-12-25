import asyncio
from collections.abc import AsyncIterator
import json
import random

import websockets
from websockets.exceptions import WebSocketException

from common.logging import configure_logging

logger = configure_logging("ingestion.ws_client")


def build_binance_kline_url(
    base_url: str,
    symbols: list[str],
    interval: str = "1m",
) -> str:
    """Build single-stream or combined-stream Binance WebSocket URL."""
    cleaned = [s.strip().lower() for s in symbols if s.strip()]
    if not cleaned:
        raise ValueError("At least one symbol is required")

    if len(cleaned) == 1:
        return f"{base_url.rstrip('/')}/{cleaned[0]}@kline_{interval}"

    stream_root = base_url.rstrip("/")
    if stream_root.endswith("/ws"):
        stream_root = stream_root[: -len("/ws")] + "/stream"
    streams = "/".join(f"{sym}@kline_{interval}" for sym in cleaned)
    return f"{stream_root}?streams={streams}"


class BinanceKlineWSClient:
    """Resilient Binance WebSocket client with exponential backoff and graceful stop."""

    def __init__(
        self,
        url: str,
        initial_backoff: float = 1.0,
        max_backoff: float = 60.0,
        ping_interval: float = 20.0,
        ping_timeout: float = 20.0,
    ):
        self.url = url
        self.initial_backoff = initial_backoff
        self.max_backoff = max_backoff
        self.ping_interval = ping_interval
        self.ping_timeout = ping_timeout
        self._stop_event = asyncio.Event()

    def stop(self) -> None:
        self._stop_event.set()

    async def listen(self) -> AsyncIterator[dict]:
        """Yield parsed JSON messages, reconnecting automatically on transient failures."""
        backoff = self.initial_backoff

        while not self._stop_event.is_set():
            try:
                logger.info("ws_connecting", url=self.url)
                async with websockets.connect(
                    self.url,
                    ping_interval=self.ping_interval,
                    ping_timeout=self.ping_timeout,
                    close_timeout=5.0,
                ) as ws:
                    logger.info("ws_connected", url=self.url)
                    backoff = self.initial_backoff

                    async for raw_message in ws:
                        if self._stop_event.is_set():
                            break
                        payload = json.loads(raw_message)
                        # Unwrap Binance combined-stream envelope {"stream": ..., "data": ...}
                        if "data" in payload and isinstance(payload["data"], dict):
                            yield payload["data"]
                        else:
                            yield payload

                if not self._stop_event.is_set():
                    # A clean close (Binance drops connections every 24h) also needs a backoff
                    raise ConnectionError("server closed the connection")

            except asyncio.CancelledError:
                logger.info("ws_cancelled")
                raise
            except (WebSocketException, OSError, TimeoutError, json.JSONDecodeError) as exc:
                if self._stop_event.is_set():
                    break
                jitter = random.uniform(0.0, backoff * 0.25)
                delay = min(self.max_backoff, backoff) + jitter
                logger.warning(
                    "ws_reconnecting",
                    error=str(exc),
                    error_type=type(exc).__name__,
                    retry_in_seconds=round(delay, 2),
                )
                try:
                    await asyncio.wait_for(self._stop_event.wait(), timeout=delay)
                except TimeoutError:
                    pass
                backoff = min(self.max_backoff, backoff * 2.0)
