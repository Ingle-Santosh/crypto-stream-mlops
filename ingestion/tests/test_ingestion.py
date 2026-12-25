import pytest
from pydantic import ValidationError

from ingestion.src.client.ws_client import build_binance_kline_url
from ingestion.src.main import parse_binance_kline_event
from ingestion.src.schemas.market import KlineSchema


def test_kline_schema_valid():
    kline = KlineSchema(
        symbol="btcusdt",
        open_time=1_700_000_000_000,
        close_time=1_700_000_059_999,
        open_price=100.0,
        high_price=105.0,
        low_price=98.0,
        close_price=102.0,
        volume=12.5,
        trade_count=42,
        is_closed=True,
    )
    assert kline.symbol == "BTCUSDT"


def test_kline_schema_rejects_invalid_ohlc():
    with pytest.raises(ValidationError, match="high_price"):
        KlineSchema(
            symbol="BTCUSDT",
            open_time=1_700_000_000_000,
            close_time=1_700_000_059_999,
            open_price=100.0,
            high_price=99.0,  # invalid: below open_price
            low_price=95.0,
            close_price=98.0,
            volume=10.0,
            trade_count=10,
            is_closed=True,
        )

    with pytest.raises(ValidationError, match="low_price"):
        KlineSchema(
            symbol="BTCUSDT",
            open_time=1_700_000_000_000,
            close_time=1_700_000_059_999,
            open_price=100.0,
            high_price=105.0,
            low_price=101.0,  # invalid: above open_price
            close_price=102.0,
            volume=10.0,
            trade_count=10,
            is_closed=True,
        )


def test_kline_schema_rejects_bad_timestamps():
    with pytest.raises(ValidationError, match="close_time"):
        KlineSchema(
            symbol="BTCUSDT",
            open_time=1_700_000_060_000,
            close_time=1_700_000_000_000,
            open_price=100.0,
            high_price=105.0,
            low_price=95.0,
            close_price=102.0,
            volume=10.0,
            trade_count=10,
            is_closed=True,
        )


def test_parse_binance_kline_event_ignores_unclosed():
    raw = {
        "s": "BTCUSDT",
        "k": {
            "t": 1_700_000_000_000,
            "T": 1_700_000_059_999,
            "o": "65000.0",
            "h": "65100.0",
            "l": "64950.0",
            "c": "65050.0",
            "v": "15.2",
            "n": 120,
            "x": False,
        },
    }
    assert parse_binance_kline_event(raw) is None

    raw["k"]["x"] = True
    parsed = parse_binance_kline_event(raw)
    assert parsed is not None
    assert parsed.close_price == 65050.0


def test_build_binance_kline_url_single_and_multi():
    single = build_binance_kline_url("wss://stream.binance.com:9443/ws", ["BTCUSDT"], "1m")
    assert single == "wss://stream.binance.com:9443/ws/btcusdt@kline_1m"

    multi = build_binance_kline_url(
        "wss://stream.binance.com:9443/ws", ["BTCUSDT", "ETHUSDT"], "1m"
    )
    assert (
        multi
        == "wss://stream.binance.com:9443/stream?streams=btcusdt@kline_1m/ethusdt@kline_1m"
    )
