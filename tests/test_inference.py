from datetime import datetime, timedelta, timezone

import fakeredis
from fastapi.testclient import TestClient

from data_lake.src.gold_features import run_gold_features
from data_lake.src.silver_transform import run_silver_transform
from feature_store.src.feature_views import OnlineFeatureStore
from feature_store.src.materialize import materialize_symbol_features
from inference.src.main import create_app
from inference.src.models.pytorch_model import PyTorchSequencePredictor
from inference.src.models.router import ModelRouter
from inference.src.models.xgboost_model import XGBoostPredictor
from streaming.src.parquet_writer import ParquetWriter
from training.pipelines.train_pytorch import train_pytorch_pipeline
from training.pipelines.train_xgboost import train_xgboost_pipeline


def test_inference_api_shadow_ab_and_redis_lookup(tmp_path, tmp_data_lake, sample_klines_factory):
    now = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    rows = sample_klines_factory(n=550, start_dt=now - timedelta(minutes=550))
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

    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    models_dir = tmp_path / "models"

    train_xgboost_pipeline(
        symbol="BTCUSDT",
        gold_dir=tmp_data_lake / "gold",
        models_dir=models_dir,
        tracking_uri=tracking_uri,
        n_estimators=15,
        max_depth=3,
        register_model=False,
        enforce_gate=False,
    )
    train_pytorch_pipeline(
        symbol="BTCUSDT",
        gold_dir=tmp_data_lake / "gold",
        models_dir=models_dir,
        tracking_uri=tracking_uri,
        sequence_length=15,
        epochs=2,
        batch_size=32,
        hidden_dim=16,
        register_model=False,
    )

    fake_redis = fakeredis.FakeRedis(decode_responses=True)
    store = OnlineFeatureStore(redis_client=fake_redis, sequence_length=15)
    materialize_symbol_features(
        symbol="BTCUSDT",
        gold_dir=tmp_data_lake / "gold",
        online_store=store,
        sequence_length=15,
    )

    router = ModelRouter(
        champion=XGBoostPredictor(model_dir=models_dir / "xgboost"),
        challenger=PyTorchSequencePredictor(model_dir=models_dir / "pytorch"),
        mode="shadow",
    )
    app = create_app(router=router, online_store=store, max_feature_age_seconds=900)
    client = TestClient(app)

    # Health & ready
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["ready"] is True
    assert health.json()["redis_connected"] is True

    # Predict via Redis lookup in shadow mode
    pred = client.post("/predict", json={"symbol": "BTCUSDT"})
    assert pred.status_code == 200
    body = pred.json()
    assert body["feature_source"] == "redis"
    assert body["model_type"] == "xgboost"
    assert body["shadow"] is not None
    assert body["shadow"]["model_type"] == "pytorch_gru"
    assert 0.0 <= body["probability_up"] <= 1.0

    # Explicit challenger route override
    chal = client.post("/predict", json={"symbol": "BTCUSDT", "route_override": "challenger"})
    assert chal.status_code == 200
    assert chal.json()["model_type"] == "pytorch_gru"

    # Prometheus metrics endpoint
    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    assert "csm_inference_requests_total" in metrics_resp.text
