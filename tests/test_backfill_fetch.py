import pytest

from backfill.src import historical_loader
from backfill.src.historical_loader import BinanceUnavailableError, fetch_klines


class Response:
    def __init__(self, status_code, payload=None, headers=None):
        self.status_code = status_code
        self.headers = headers or {}
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


@pytest.fixture
def sleeps(monkeypatch):
    calls = []
    monkeypatch.setattr(historical_loader.time, "sleep", calls.append)
    return calls


def _serve(monkeypatch, responses):
    queue = iter(responses)
    monkeypatch.setattr(historical_loader.requests, "get", lambda *a, **k: next(queue))


def test_exhausted_rate_limit_raises_instead_of_returning_empty(monkeypatch, sleeps):
    _serve(monkeypatch, [Response(429)] * 3)
    with pytest.raises(BinanceUnavailableError):
        fetch_klines("BTCUSDT", "1m", 0, 1, max_retries=3)


def test_retry_after_header_is_honoured(monkeypatch, sleeps):
    _serve(monkeypatch, [Response(429, headers={"Retry-After": "7"}), Response(200, [[1]])])
    assert fetch_klines("BTCUSDT", "1m", 0, 1) == [[1]]
    assert sleeps == [7.0]


def test_long_ban_fails_fast(monkeypatch, sleeps):
    _serve(monkeypatch, [Response(418, headers={"Retry-After": "3600"})])
    with pytest.raises(BinanceUnavailableError):
        fetch_klines("BTCUSDT", "1m", 0, 1)
    assert sleeps == []
