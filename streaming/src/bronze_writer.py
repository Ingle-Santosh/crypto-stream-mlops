import json
import signal
import time

from confluent_kafka import Consumer, KafkaError

from backfill.src.metadata import MetadataStore
from common.config import get_settings
from common.logging import configure_logging
from ingestion.src.schemas.market import KlineSchema
from streaming.src.parquet_writer import ParquetWriter

logger = configure_logging("streaming.bronze_writer")


class BronzeWriter:
    """Reliable Kafka -> Bronze Parquet writer with manual offset commits and dual flush triggers."""

    def __init__(
        self,
        bootstrap_servers: str | None = None,
        topic_name: str | None = None,
        group_id: str | None = None,
        batch_size: int | None = None,
        flush_interval_seconds: float | None = None,
        writer: ParquetWriter | None = None,
        metadata: MetadataStore | None = None,
    ):
        settings = get_settings()
        self.topic_name = topic_name or settings.kafka_raw_kline_topic
        self.interval = settings.kline_interval
        self.batch_size = batch_size or settings.bronze_batch_size
        self.flush_interval_seconds = (
            flush_interval_seconds or settings.bronze_flush_interval_seconds
        )

        self.consumer = Consumer(
            {
                "bootstrap.servers": bootstrap_servers or settings.kafka_bootstrap_servers,
                "group.id": group_id or settings.bronze_consumer_group,
                "auto.offset.reset": "earliest",
                "enable.auto.commit": False,
            }
        )
        self.consumer.subscribe([self.topic_name])

        self.writer = writer or ParquetWriter()
        self.metadata = metadata or MetadataStore()
        self.buffer: list[dict] = []
        self._last_flush_ts = time.monotonic()
        self._running = True

    def stop(self) -> None:
        self._running = False

    def flush_batch(self, commit_offsets: bool = True) -> list[str]:
        if not self.buffer:
            self._last_flush_ts = time.monotonic()
            return []

        written_files = self.writer.append_batch(self.buffer)

        # Update metadata watermark per symbol and warn if a gap was skipped
        by_symbol: dict[str, list[dict]] = {}
        for row in self.buffer:
            by_symbol.setdefault(row["symbol"], []).append(row)

        for symbol, rows in by_symbol.items():
            min_open = min(r["open_time"] for r in rows)
            max_close = max(r["close_time"] for r in rows)
            prev_ts = self.metadata.get_latest_timestamp(symbol, self.interval)
            if prev_ts is not None and (min_open - prev_ts) > 65_000:
                gap_mins = int((min_open - prev_ts) // 60_000)
                logger.warning(
                    "bronze_gap_detected_on_ingest",
                    symbol=symbol,
                    previous_close_time=prev_ts,
                    incoming_open_time=min_open,
                    estimated_missing_minutes=gap_mins,
                )

            self.metadata.upsert_latest_timestamp(
                symbol=symbol,
                interval=self.interval,
                latest_timestamp=max_close,
            )

        if commit_offsets:
            self.consumer.commit(asynchronous=False)

        flushed_count = len(self.buffer)
        self.buffer.clear()
        self._last_flush_ts = time.monotonic()

        logger.info(
            "bronze_batch_flushed",
            candle_count=flushed_count,
            files=written_files,
        )
        return written_files

    def _should_flush(self) -> bool:
        if not self.buffer:
            return False
        if len(self.buffer) >= self.batch_size:
            return True
        return (time.monotonic() - self._last_flush_ts) >= self.flush_interval_seconds

    def process_raw_payload(self, raw_bytes: bytes) -> bool:
        try:
            payload = json.loads(raw_bytes.decode("utf-8"))
            validated = KlineSchema.model_validate(payload)
            if not validated.is_closed:
                return False
            self.buffer.append(validated.model_dump())
            return True
        except Exception as exc:
            logger.warning("bronze_invalid_message_skipped", error=str(exc))
            return False

    def start(self) -> None:
        logger.info(
            "bronze_writer_started",
            topic=self.topic_name,
            batch_size=self.batch_size,
            flush_interval_seconds=self.flush_interval_seconds,
        )

        def _handle_signal(signum, _frame):
            logger.info("bronze_writer_stopping", signal=signum)
            self.stop()

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, _handle_signal)
            except (ValueError, OSError):
                pass

        try:
            while self._running:
                msg = self.consumer.poll(1.0)

                if msg is None:
                    if self._should_flush():
                        self.flush_batch()
                    continue

                if msg.error():
                    if msg.error().code() == KafkaError._PARTITION_EOF:
                        continue
                    logger.error("kafka_consumer_error", error=str(msg.error()))
                    continue

                self.process_raw_payload(msg.value())

                if self._should_flush():
                    self.flush_batch()
        except KeyboardInterrupt:
            logger.info("bronze_writer_keyboard_interrupt")
        finally:
            self.flush_batch()
            self.consumer.close()
            logger.info("bronze_writer_stopped")


if __name__ == "__main__":
    BronzeWriter().start()
