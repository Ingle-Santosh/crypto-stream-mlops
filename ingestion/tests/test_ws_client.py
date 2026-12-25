import asyncio
import json

from ingestion.src.client import ws_client
from ingestion.src.client.ws_client import BinanceKlineWSClient


class FakeConnection:
    """Async context manager yielding canned messages, then closing cleanly or raising."""

    def __init__(self, messages, error=None):
        self.messages = messages
        self.error = error

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return False

    async def __aiter__(self):
        for message in self.messages:
            yield json.dumps(message)
        if self.error:
            raise self.error


def test_client_reconnects_after_errors_and_clean_closes(monkeypatch):
    connections = iter(
        [
            FakeConnection([{"n": 1}], error=OSError("reset")),
            FakeConnection([{"stream": "s", "data": {"n": 2}}]),
            FakeConnection([{"n": 3}]),
        ]
    )
    monkeypatch.setattr(ws_client.websockets, "connect", lambda *a, **k: next(connections))

    async def collect():
        client = BinanceKlineWSClient(url="wss://test", initial_backoff=0.01)
        received = []
        async for message in client.listen():
            received.append(message["n"])
            if len(received) == 3:
                client.stop()
        return received

    assert asyncio.run(asyncio.wait_for(collect(), timeout=5)) == [1, 2, 3]
