from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import pandas as pd
import redis
import yaml

from common.config import get_settings
from common.logging import configure_logging
from feature_store.src.entities import SYMBOL_ENTITY, Entity
from feature_store.src.sources import ParquetFeatureSource, get_gold_kline_source
from streaming.src.features.pipeline import FEATURE_COLUMNS

logger = configure_logging("feature_store")

MAX_SEQUENCE_GAP_MS = 60 * 60_000


@dataclass(frozen=True)
class FeatureView:
    """Declarative feature view binding an Entity, offline Parquet source, and feature schema."""

    name: str
    entity: Entity
    source: ParquetFeatureSource
    features: tuple[str, ...]
    ttl_seconds: int = 3600
    description: str = ""


def get_kline_feature_view(gold_dir: Path | None = None) -> FeatureView:
    settings = get_settings()
    return FeatureView(
        name="kline_1m_features",
        entity=SYMBOL_ENTITY,
        source=get_gold_kline_source(gold_dir=gold_dir),
        features=tuple(FEATURE_COLUMNS),
        ttl_seconds=settings.feature_ttl_seconds,
        description="Canonical 1-minute OHLCV features shared between training and online serving",
    )


def load_feature_store_config(config_path: Path | None = None) -> dict[str, Any]:
    path = config_path or Path("feature_store/feature_store.yaml")
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


class OnlineFeatureStore:
    """Low-latency Redis online store serving both latest feature vectors and PyTorch sequences."""

    def __init__(
        self,
        redis_client: Any | None = None,
        key_prefix: str = "csm:features",
        ttl_seconds: int | None = None,
        sequence_length: int | None = None,
    ):
        settings = get_settings()
        self.key_prefix = key_prefix
        self.ttl_seconds = ttl_seconds or settings.feature_ttl_seconds
        self.sequence_length = sequence_length or settings.sequence_length

        if redis_client is not None:
            self.client = redis_client
        else:
            self.client = redis.Redis(
                host=settings.redis_host,
                port=settings.redis_port,
                db=settings.redis_db,
                password=(
                    settings.redis_password.get_secret_value() if settings.redis_password else None
                ),
                decode_responses=True,
                socket_connect_timeout=2.0,
                socket_timeout=2.0,
            )

    def _latest_key(self, symbol: str) -> str:
        return f"{self.key_prefix}:latest:{symbol.upper()}"

    def _sequence_key(self, symbol: str) -> str:
        return f"{self.key_prefix}:seq:{symbol.upper()}"

    def ping(self) -> bool:
        try:
            return bool(self.client.ping())
        except Exception:
            return False

    def _latest_open_time(self, symbol: str) -> int | None:
        latest = self.get_online_features(symbol)
        return int(latest["open_time"]) if latest and "open_time" in latest else None

    def write_online_features(self, symbol: str, record: dict[str, Any]) -> bool:
        """Write latest vector and append to the sequence. Older records are ignored."""
        sym = symbol.upper()
        current = self._latest_open_time(sym)
        if current is not None and record["open_time"] < current:
            return False
        payload = json.dumps(record)

        latest_key = self._latest_key(sym)
        seq_key = self._sequence_key(sym)

        pipe = self.client.pipeline()
        pipe.set(latest_key, payload, ex=self.ttl_seconds)
        if current is not None and record["open_time"] - current > MAX_SEQUENCE_GAP_MS:
            pipe.delete(seq_key)  # history from before a long outage is not a usable sequence
        elif record["open_time"] == current:
            pipe.rpop(seq_key)  # redelivered candle replaces its previous version
        pipe.rpush(seq_key, payload)
        pipe.ltrim(seq_key, -self.sequence_length, -1)
        pipe.expire(seq_key, self.ttl_seconds)
        pipe.execute()
        return True

    def write_sequence_snapshot(self, symbol: str, records: list[dict[str, Any]]) -> int:
        """Replace the online window from a historical tail unless Redis already holds newer data."""
        if not records:
            return 0
        sym = symbol.upper()
        current = self._latest_open_time(sym)
        if current is not None and records[-1]["open_time"] < current:
            logger.info("online_snapshot_skipped_older_than_redis", symbol=sym)
            return 0
        trimmed = records[-self.sequence_length :]
        serialized = [json.dumps(r) for r in trimmed]

        latest_key = self._latest_key(sym)
        seq_key = self._sequence_key(sym)

        pipe = self.client.pipeline()
        pipe.set(latest_key, serialized[-1], ex=self.ttl_seconds)
        pipe.delete(seq_key)
        pipe.rpush(seq_key, *serialized)
        pipe.expire(seq_key, self.ttl_seconds)
        pipe.execute()
        return len(serialized)

    def get_online_features(self, symbol: str) -> dict[str, Any] | None:
        raw = self.client.get(self._latest_key(symbol))
        if not raw:
            return None
        return json.loads(raw)

    def get_online_sequence(
        self,
        symbol: str,
        length: int | None = None,
    ) -> list[dict[str, Any]]:
        n = length or self.sequence_length
        items = self.client.lrange(self._sequence_key(symbol), -n, -1)
        return [json.loads(item) for item in items]

    def get_offline_dataframe(self, symbol: str, gold_dir: Path | None = None) -> pd.DataFrame:
        view = get_kline_feature_view(gold_dir=gold_dir)
        return view.source.load_historical_features(symbol)
