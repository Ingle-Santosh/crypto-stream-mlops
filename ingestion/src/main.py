import asyncio
import signal

from common.config import get_settings
from common.logging import configure_logging
from ingestion.src.client.ws_client import BinanceKlineWSClient, build_binance_kline_url
from ingestion.src.producer.redpanda_producer import RedpandaMarketProducer
from ingestion.src.schemas.market import KlineSchema

logger = configure_logging("ingestion")


def parse_binance_kline_event(raw_data: dict) -> KlineSchema | None:
    """Parse a Binance kline WebSocket event. Returns None for unclosed candles."""
    kline = raw_data["k"]
    if not kline.get("x", False):
        return None

    return KlineSchema(
        symbol=raw_data["s"],
        open_time=int(kline["t"]),
        close_time=int(kline["T"]),
        open_price=float(kline["o"]),
        high_price=float(kline["h"]),
        low_price=float(kline["l"]),
        close_price=float(kline["c"]),
        volume=float(kline["v"]),
        trade_count=int(kline["n"]),
        is_closed=bool(kline["x"]),
    )


async def stream_ingestion_engine() -> None:
    settings = get_settings()
    ws_url = build_binance_kline_url(
        base_url=settings.binance_ws_base_url,
        symbols=settings.symbol_list,
        interval=settings.kline_interval,
    )

    logger.info(
        "ingestion_starting",
        symbols=settings.symbol_list,
        interval=settings.kline_interval,
        topic=settings.kafka_raw_kline_topic,
    )

    producer = RedpandaMarketProducer(bootstrap_servers=settings.kafka_bootstrap_servers)
    client = BinanceKlineWSClient(url=ws_url)

    def _handle_signal(signum, _frame):
        logger.info("shutdown_signal_received", signal=signum)
        client.stop()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _handle_signal)
        except (ValueError, OSError):
            pass

    try:
        async for raw_data in client.listen():
            try:
                validated_kline = parse_binance_kline_event(raw_data)
                if validated_kline is None:
                    continue

                producer.send_kline(settings.kafka_raw_kline_topic, validated_kline)
                logger.info(
                    "kline_published",
                    symbol=validated_kline.symbol,
                    open_time=validated_kline.open_time,
                    close_price=validated_kline.close_price,
                    volume=validated_kline.volume,
                )
            except Exception as validation_error:
                logger.warning("kline_validation_failed", error=str(validation_error))
                producer.send_dlq(
                    dlq_topic=settings.kafka_dlq_topic,
                    raw_payload=raw_data,
                    reason=str(validation_error),
                )
    finally:
        logger.info("flushing_producer_on_shutdown")
        producer.flush()


if __name__ == "__main__":
    asyncio.run(stream_ingestion_engine())
