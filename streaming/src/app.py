from collections import deque
import json
from pathlib import Path
import signal
from typing import Any

from confluent_kafka import Consumer, KafkaError, Producer
import pandas as pd

from common.config import get_settings
from common.intervals import interval_to_ms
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

    def __init__(self, window_size: int = 180, interval: str = "1m"):
        self.step_ms = interval_to_ms(interval)
        self.window_size = max(window_size, MIN_WARMUP_CANDLES + 30)
        self._buffers: dict[str, deque[dict]] = {}

    def seed_from_dataframe(self, symbol: str, df: pd.DataFrame) -> int:
        if df.empty:
            return 0
        sym = symbol.upper()
        self._buffers.pop(sym, None)
        for row in df.sort_values("open_time").tail(self.window_size).to_dict(orient="records"):
            self._append(sym, row)
        return len(self._buffers[sym])

    def _append(self, sym: str, kline: dict) -> bool:
        """Add a candle, filling short gaps with flat candles exactly as the Silver layer does."""
        buf = self._buffers.setdefault(sym, deque(maxlen=self.window_size))
        if not buf:
            buf.append(kline)
            return True

        last = buf[-1]
        if kline["open_time"] < last["open_time"]:
            return False
        if kline["open_time"] == last["open_time"]:
            buf[-1] = kline
            return True

        missing = (kline["open_time"] - last["open_time"]) // self.step_ms - 1
        if missing >= MIN_WARMUP_CANDLES:
            logger.warning("streaming_state_reset_after_gap", symbol=sym, missing_candles=missing)
            buf.clear()
        elif missing > 0:
            logger.warning("streaming_gap_filled", symbol=sym, missing_candles=missing)
            price = last["close_price"]
            for i in range(1, missing + 1):
                open_time = last["open_time"] + i * self.step_ms
                buf.append(
                    {
                        "symbol": sym,
                        "open_time": open_time,
                        "close_time": open_time + self.step_ms - 1,
                        "open_price": price,
                        "high_price": price,
                        "low_price": price,
                        "close_price": price,
                        "volume": 0.0,
                        "trade_count": 0,
                        "is_closed": True,
                    }
                )
        buf.append(kline)
        return True

    def update(self, kline: dict) -> dict[str, Any] | None:
        """Append a validated closed candle and return the latest feature dict (or None during warm-up)."""
        sym = str(kline["symbol"]).upper()
        if not self._append(sym, kline):
            return None  # stale out-of-order candle
        buf = self._buffers[sym]

        if len(buf) < MIN_WARMUP_CANDLES:
            return None

        feat_df = compute_kline_features(pd.DataFrame(list(buf)))
        latest = feat_df.iloc[-1]
        if latest[FEATURE_COLUMNS].isna().any():
            return None

        return self._to_record(sym, latest)

    @staticmethod
    def _to_record(sym: str, latest: pd.Series) -> dict[str, Any]:
        record: dict[str, Any] = {
            "symbol": sym,
            "open_time": int(latest["open_time"]),
            "close_time": int(latest["close_time"]),
            "close_price": float(latest["close_price"]),
        }
        for col in FEATURE_COLUMNS:
            record[col] = float(latest[col])
        return record

    def recent_records(self, symbol: str, count: int) -> list[dict[str, Any]]:
        """Features for the newest buffered candles, for publishing after a restart."""
        sym = symbol.upper()
        buf = self._buffers.get(sym)
        if not buf:
            return []
        features = compute_kline_features(pd.DataFrame(list(buf))).dropna(subset=FEATURE_COLUMNS)
        return [self._to_record(sym, row) for _, row in features.tail(count).iterrows()]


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
        self.state = RollingFeatureState(
            window_size=max(180, settings.sequence_length + 90),
            interval=settings.kline_interval,
        )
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
            # Bronze is written live, so it is always at least as recent as Silver
            for root in (bronze_dir, silver_dir):
                sym_dir = root / sym.lower()
                files = sorted(sym_dir.glob("*.parquet"))
                if files:
                    recent_files = files[-2:]
                    df = pd.concat([pd.read_parquet(f) for f in recent_files], ignore_index=True)
                    seeded = self.state.seed_from_dataframe(sym, df)
                    logger.info(
                        "streaming_state_seeded", symbol=sym, source=str(root), candles=seeded
                    )
                    self._publish_seeded_sequence(sym)
                    break

    def _publish_seeded_sequence(self, symbol: str) -> None:
        """Give sequence models their history now instead of after sequence_length candles."""
        try:
            store = self._get_online_store()
            records = self.state.recent_records(symbol, store.sequence_length)
            store.write_sequence_snapshot(symbol, records)
        except Exception as exc:
            logger.warning("online_sequence_seed_failed", symbol=symbol, error=str(exc))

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
