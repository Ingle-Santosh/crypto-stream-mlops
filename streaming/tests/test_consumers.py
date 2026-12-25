import json

import fakeredis
import pytest

from backfill.src.metadata import MetadataStore
from feature_store.src.feature_views import OnlineFeatureStore
from streaming.src import app as app_module
from streaming.src import bronze_writer as bronze_module
from streaming.src.app import StreamingFeatureApp
from streaming.src.bronze_writer import BronzeWriter
from streaming.src.parquet_writer import ParquetWriter


class FakeConsumer:
    def __init__(self, _config):
        self.commits = 0

    def subscribe(self, _topics):
        pass

    def commit(self, **_kwargs):
        self.commits += 1


class FakeProducer:
    def __init__(self, _config):
        self.messages = []

    def produce(self, **message):
        self.messages.append(message)

    def poll(self, _timeout):
        pass


@pytest.fixture
def bronze(monkeypatch, tmp_data_lake):
    monkeypatch.setattr(bronze_module, "Consumer", FakeConsumer)
    return BronzeWriter(
        batch_size=5,
        writer=ParquetWriter(base_path=tmp_data_lake / "bronze"),
        metadata=MetadataStore(db_path=tmp_data_lake / "metadata.duckdb"),
    )


def test_bronze_commits_offsets_only_after_a_durable_write(bronze, sample_klines_factory):
    rows = sample_klines_factory(n=5)
    for row in rows:
        assert bronze.process_raw_payload(json.dumps(row).encode())
    assert bronze._should_flush()

    write = bronze.writer.append_batch
    bronze.writer.append_batch = lambda _rows: (_ for _ in ()).throw(OSError("disk full"))
    with pytest.raises(OSError):
        bronze.flush_batch()
    assert bronze.consumer.commits == 0
    assert len(bronze.buffer) == 5

    bronze.writer.append_batch = write
    assert len(bronze.flush_batch()) == 1
    assert bronze.consumer.commits == 1
    assert bronze.buffer == []
    assert bronze.metadata.get_latest_timestamp("BTCUSDT", "1m") == rows[-1]["close_time"]


def test_bronze_skips_malformed_messages(bronze):
    assert bronze.process_raw_payload(b"not json") is False
    assert bronze.buffer == []


def test_feature_app_publishes_to_kafka_and_redis(monkeypatch, sample_klines_factory):
    monkeypatch.setattr(app_module, "Consumer", FakeConsumer)
    monkeypatch.setattr(app_module, "Producer", FakeProducer)
    monkeypatch.setattr(StreamingFeatureApp, "_seed_from_lake", lambda *_: None)
    store = OnlineFeatureStore(redis_client=fakeredis.FakeRedis(decode_responses=True))
    app = StreamingFeatureApp(online_store=store)

    rows = sample_klines_factory(n=70)
    results = [app.handle_kline_message(json.dumps(row).encode()) for row in rows]

    produced = [r for r in results if r is not None]
    assert results[0] is None and results[-1] is not None
    assert len(app.producer.messages) == len(produced)
    assert store.get_online_features("BTCUSDT")["open_time"] == rows[-1]["open_time"]


def test_feature_app_publishes_sequence_history_on_start(
    monkeypatch, tmp_data_lake, sample_klines_factory
):
    monkeypatch.setattr(app_module, "Consumer", FakeConsumer)
    monkeypatch.setattr(app_module, "Producer", FakeProducer)
    settings = app_module.get_settings().model_copy(update={"data_lake_root": tmp_data_lake})
    monkeypatch.setattr(app_module, "get_settings", lambda: settings)
    rows = sample_klines_factory(n=150)
    ParquetWriter(base_path=tmp_data_lake / "bronze").append_batch(rows)

    store = OnlineFeatureStore(redis_client=fakeredis.FakeRedis(decode_responses=True))
    StreamingFeatureApp(online_store=store)
    sequence = store.get_online_sequence("BTCUSDT")
    assert len(sequence) == store.sequence_length
    assert sequence[-1]["open_time"] == rows[-1]["open_time"]
