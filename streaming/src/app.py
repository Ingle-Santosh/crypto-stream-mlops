from collections import deque
import json
from pathlib import Path
import signal
from typing import Any

from confluent_kafka import Consumer, KafkaError, Producer
import pandas as pd

from common.config import get_settings
from common.logging import configure_logging
from ingestion.src.schemas.market import KlineSchema
from streaming.src.features.pipeline import (
    FEATURE_COLUMNS,
    MIN_WARMUP_CANDLES,
    compute_kline_features,
)

logger = configure_logging("streaming.feature_app")


class RollingFeatureState:
    """Per-symbol rolling candle window computing streaming features identical to Gold batch."""

    def __init__(self, window_size: int = 180):
        self.window_size = max(window_size, MIN_WARMUP_CANDLES + 30)
        self._buffers: dict[str, deque[dict]] = {}

    def seed_from_dataframe(self, symbol: str, df: pd.DataFrame) -> int:
        if df.empty:
            return 0
        sym = symbol.upper()
        tail = df.sort_values("open_time").tail(self.window_size)
        buf = deque(tail.to_dict(orient="records"), maxlen=self.window_size)
        self._buffers[sym] = buf
        return len(buf)

    def update(self, kline: dict) -> dict[str, Any] | None:
        """Append a validated closed candle and return the latest feature dict (or None during warm-up)."""
        sym = str(kline["symbol"]).upper()
        buf = self._buffers.setdefault(sym, deque(maxlen=self.window_size))

        # Deduplicate / overwrite if same open_time arrives again
        if buf and buf[-1]["open_time"] == kline["open_time"]:
            buf[-1] = kline
        elif buf and kline["open_time"] < buf[-1]["open_time"]:
            # Ignore stale out-of-order candle
            return None
        else:
            buf.append(kline)

        if len(buf) < MIN_WARMUP_CANDLES:
            return None

        feat_df = compute_kline_features(pd.DataFrame(list(buf)))
        latest = feat_df.iloc[-1]
        if latest[FEATURE_COLUMNS].isna().any():
            return None

        record: dict[str, Any] = {
            "symbol": sym,
            "open_time": int(latest["open_time"]),
            "close_time": int(latest["close_time"]),
            "close_price": float(latest["close_price"]),
        }
        for col in FEATURE_COLUMNS:
            record[col] = float(latest[col])
        return record


class StreamingFeatureApp:
    """Consumes raw 1m klines from Redpanda, computes online features, publishes to Kafka & Redis."""

    def __init__(
        self,
        bootstrap_servers: str | None = None,
        input_topic: str | None = None,
        output_topic: str | None = None,
        group_id: str | None = None,
        online_store: Any | None = None,
    ):
        settings = get_settings()
        servers = bootstrap_servers or settings.kafka_bootstrap_servers
        self.input_topic = input_topic or settings.kafka_raw_kline_topic
        self.output_topic = output_topic or settings.kafka_feature_topic
        self.state = RollingFeatureState(window_size=max(180, settings.sequence_length + 90))
        self.online_store = online_store
        self._running = True

        self.consumer = Consumer(
            {
                "bootstrap.servers": servers,
                "group.id": group_id or settings.streaming_consumer_group,
                "auto.offset.reset": "latest",
                "enable.auto.commit": False,
            }
        )
        self.consumer.subscribe([self.input_topic])

        self.producer = Producer(
            {
                "bootstrap.servers": servers,
                "client.id": "crypto-feature-producer",
                "acks": "all",
                "enable.idempotence": True,
            }
        )

        self._seed_from_lake(settings.symbol_list, settings.silver_dir, settings.bronze_dir)

    def _seed_from_lake(
        self,
        symbols: list[str],
        silver_dir: Path,
        bronze_dir: Path,
    ) -> None:
        for sym in symbols:
            for root in (silver_dir, bronze_dir):
                sym_dir = root / sym.lower()
                files = sorted(sym_dir.glob("*.parquet"))
                if files:
                    recent_files = files[-2:]
                    df = pd.concat([pd.read_parquet(f) for f in recent_files], ignore_index=True)
                    seeded = self.state.seed_from_dataframe(sym, df)
                    logger.info("streaming_state_seeded", symbol=sym, source=str(root), candles=seeded)
                    break

    def _get_online_store(self):
        if self.online_store is None:
            from feature_store.src.feature_views import OnlineFeatureStore

            self.online_store = OnlineFeatureStore()
        return self.online_store

    def stop(self) -> None:
        self._running = False

    def handle_kline_message(self, raw_bytes: bytes) -> dict[str, Any] | None:
        payload = json.loads(raw_bytes.decode("utf-8"))
        kline = KlineSchema.model_validate(payload)
        if not kline.is_closed:
            return None

        feature_record = self.state.update(kline.model_dump())
        if feature_record is None:
            return None

        # Publish to downstream feature topic
        self.producer.produce(
            topic=self.output_topic,
            key=feature_record["symbol"].encode("utf-8"),
            value=json.dumps(feature_record).encode("utf-8"),
        )
        self.producer.poll(0)

        # Write to Redis online feature store
        try:
            store = self._get_online_store()
            store.write_online_features(feature_record["symbol"], feature_record)
        except Exception as exc:
            logger.warning("redis_feature_write_failed", error=str(exc))

        return feature_record

    def start(self) -> None:
        logger.info(
            "streaming_feature_app_started",
            input_topic=self.input_topic,
            output_topic=self.output_topic,
        )

        def _handle_signal(signum, _frame):
            logger.info("streaming_feature_app_stopping", signal=signum)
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
                    continue
                if msg.error():
                    if msg.error().code() == KafkaError._PARTITION_EOF:
                        continue
                    logger.error("streaming_consumer_error", error=str(msg.error()))
                    continue

                try:
                    record = self.handle_kline_message(msg.value())
                    self.consumer.commit(message=msg, asynchronous=False)
                    if record is not None:
                        logger.info(
                            "online_feature_computed",
                            symbol=record["symbol"],
                            open_time=record["open_time"],
                            rsi_14=round(record["rsi_14"], 4),
                            vwap_dist_15=round(record["vwap_dist_15"], 6),
                        )
                except Exception as exc:
                    logger.warning("streaming_message_processing_failed", error=str(exc))
        except KeyboardInterrupt:
            logger.info("streaming_feature_app_interrupted")
        finally:
            self.producer.flush(timeout=10.0)
            self.consumer.close()
            logger.info("streaming_feature_app_stopped")


if __name__ == "__main__":
    StreamingFeatureApp().start()
