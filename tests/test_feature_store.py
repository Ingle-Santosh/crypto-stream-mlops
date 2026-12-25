import fakeredis

from data_lake.src.gold_features import run_gold_features
from data_lake.src.silver_transform import run_silver_transform
from feature_store.src.feature_views import OnlineFeatureStore, load_feature_store_config
from feature_store.src.materialize import materialize_symbol_features
from streaming.src.features.pipeline import FEATURE_COLUMNS
from streaming.src.parquet_writer import ParquetWriter


def test_feature_store_yaml_loads():
    cfg = load_feature_store_config()
    assert cfg["project"] == "crypto_stream_mlops"
    assert cfg["online_store"]["type"] == "redis"


def test_materialize_and_online_lookup_with_fakeredis(tmp_data_lake, sample_klines_factory):
    rows = sample_klines_factory(n=180)
    ParquetWriter(base_path=tmp_data_lake / "bronze").append_batch(rows)
    run_silver_transform(
        symbol="BTCUSDT",
        bronze_dir=tmp_data_lake / "bronze",
        silver_dir=tmp_data_lake / "silver",
    )
    run_gold_features(
        symbol="BTCUSDT",
        silver_dir=tmp_data_lake / "silver",
        gold_dir=tmp_data_lake / "gold",
    )

    fake_redis = fakeredis.FakeRedis(decode_responses=True)
    store = OnlineFeatureStore(redis_client=fake_redis, sequence_length=30)
    assert store.ping() is True

    written = materialize_symbol_features(
        symbol="BTCUSDT",
        gold_dir=tmp_data_lake / "gold",
        online_store=store,
        sequence_length=30,
    )
    assert written == 30

    latest = store.get_online_features("BTCUSDT")
    assert latest is not None
    assert latest["symbol"] == "BTCUSDT"
    for col in FEATURE_COLUMNS:
        assert col in latest

    seq = store.get_online_sequence("BTCUSDT", length=30)
    assert len(seq) == 30
    assert seq[-1]["open_time"] == latest["open_time"]


def _record(minute: int, value: float = 0.0) -> dict:
    return {"symbol": "BTCUSDT", "open_time": minute * 60_000, "ret_1m": value}


def test_online_store_never_moves_backwards():
    store = OnlineFeatureStore(redis_client=fakeredis.FakeRedis(decode_responses=True))
    assert store.write_online_features("BTCUSDT", _record(10)) is True
    assert store.write_online_features("BTCUSDT", _record(9)) is False
    assert store.write_sequence_snapshot("BTCUSDT", [_record(7), _record(8)]) == 0
    assert store.get_online_features("BTCUSDT")["open_time"] == 10 * 60_000


def test_redelivered_candle_is_not_duplicated_in_sequence():
    store = OnlineFeatureStore(redis_client=fakeredis.FakeRedis(decode_responses=True))
    for record in (_record(1), _record(2), _record(2, value=0.5)):
        store.write_online_features("BTCUSDT", record)
    sequence = store.get_online_sequence("BTCUSDT")
    assert [r["open_time"] for r in sequence] == [60_000, 120_000]
    assert sequence[-1]["ret_1m"] == 0.5


def test_sequence_restarts_after_a_long_outage():
    store = OnlineFeatureStore(redis_client=fakeredis.FakeRedis(decode_responses=True))
    for minute in (1, 2, 500):
        store.write_online_features("BTCUSDT", _record(minute))
    assert [r["open_time"] for r in store.get_online_sequence("BTCUSDT")] == [500 * 60_000]
