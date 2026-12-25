import json
from typing import Any

from confluent_kafka import Producer

from common.config import get_settings
from common.logging import configure_logging
from ingestion.src.schemas.market import KlineSchema

logger = configure_logging("ingestion.producer")


class RedpandaMarketProducer:
    """Idempotent Kafka/Redpanda producer with DLQ support."""

    def __init__(
        self,
        bootstrap_servers: str | None = None,
        client_id: str = "crypto-kline-producer",
    ):
        settings = get_settings()
        servers = bootstrap_servers or settings.kafka_bootstrap_servers

        config = {
            "bootstrap.servers": servers,
            "client.id": client_id,
            "acks": "all",
            "enable.idempotence": True,
            "retries": 5,
            "retry.backoff.ms": 200,
            "compression.type": "snappy",
            "linger.ms": 5,
        }

        self.producer = Producer(config)
        self.delivery_errors = 0

    def _delivery_report(self, err, msg) -> None:
        if err is not None:
            self.delivery_errors += 1
            logger.error(
                "kafka_delivery_failed",
                error=str(err),
                topic=msg.topic() if msg else None,
            )

    def send_kline(self, topic: str, kline_data: KlineSchema) -> None:
        payload = kline_data.model_dump_json().encode("utf-8")
        key = kline_data.symbol.encode("utf-8")

        try:
            self.producer.produce(
                topic=topic,
                key=key,
                value=payload,
                callback=self._delivery_report,
            )
        except BufferError:
            logger.warning("kafka_producer_queue_full_flushing")
            self.producer.poll(0.5)
            self.producer.produce(
                topic=topic,
                key=key,
                value=payload,
                callback=self._delivery_report,
            )

        self.producer.poll(0)

    def send_dlq(self, dlq_topic: str, raw_payload: Any, reason: str) -> None:
        envelope = {
            "reason": reason,
            "payload": raw_payload,
        }
        try:
            self.producer.produce(
                topic=dlq_topic,
                value=json.dumps(envelope, default=str).encode("utf-8"),
                callback=self._delivery_report,
            )
            self.producer.poll(0)
        except Exception as exc:
            logger.error("dlq_publish_failed", error=str(exc), reason=reason)

    def flush(self, timeout: float = 10.0) -> int:
        remaining = self.producer.flush(timeout=timeout)
        if remaining > 0:
            logger.warning("kafka_flush_incomplete", remaining_messages=remaining)
        return remaining
