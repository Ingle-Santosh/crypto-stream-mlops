import time

import fakeredis
from fastapi.testclient import TestClient
import numpy as np
import pytest

from feature_store.src.feature_views import OnlineFeatureStore
from feature_store.src.prediction_log import PredictionLog
from inference.src.main import create_app
from inference.src.models.pytorch_model import PyTorchSequencePredictor
from inference.src.models.router import ModelRouter
from inference.src.models.xgboost_model import XGBoostPredictor
from streaming.src.features.pipeline import FEATURE_COLUMNS


class FixedProbabilityModel:
    def predict_proba(self, _vec):
        return np.array([[0.4, 0.6]])


@pytest.fixture
def store():
    return OnlineFeatureStore(redis_client=fakeredis.FakeRedis(decode_responses=True))


@pytest.fixture
def client(tmp_path, store):
    champion = XGBoostPredictor(model_dir=tmp_path)
    champion.model = FixedProbabilityModel()
    champion.metadata = {"symbol": "BTCUSDT"}
    router = ModelRouter(
        champion=champion,
        challenger=PyTorchSequencePredictor(model_dir=tmp_path),
        mode="shadow",
    )
    return TestClient(create_app(router=router, online_store=store, max_feature_age_seconds=180))


def _record(age_seconds: float) -> dict:
    close_time = int((time.time() - age_seconds) * 1000)
    return {
        "symbol": "BTCUSDT",
        "open_time": close_time - 59_999,
        "close_time": close_time,
        **{col: 0.1 for col in FEATURE_COLUMNS},
    }


def test_fresh_features_are_served_with_their_timestamp(client, store):
    record = _record(age_seconds=30)
    store.write_online_features("BTCUSDT", record)
    response = client.post("/predict", json={"symbol": "BTCUSDT"})
    assert response.status_code == 200
    assert response.json()["feature_close_time"] == record["close_time"]

    [(_, logged)] = PredictionLog(store.client).read()
    assert logged["feature_close_time"] == record["close_time"]
    assert logged["signal"] == "LONG"


def test_stale_features_are_rejected(client, store):
    store.write_online_features("BTCUSDT", _record(age_seconds=600))
    response = client.post("/predict", json={"symbol": "BTCUSDT"})
    assert response.status_code == 503
    assert "stale" in response.json()["detail"]


def test_incomplete_request_features_are_rejected(client):
    response = client.post("/predict", json={"features": {"bogus": 1.0}})
    assert response.status_code == 422
    assert "ret_1m" in response.json()["detail"]


def test_complete_request_features_are_accepted(client):
    features = {col: 0.1 for col in FEATURE_COLUMNS}
    assert client.post("/predict", json={"features": features}).status_code == 200


def test_symbol_without_a_model_is_rejected(client):
    features = {col: 0.1 for col in FEATURE_COLUMNS}
    response = client.post("/predict", json={"symbol": "ETHUSDT", "features": features})
    assert response.status_code == 404


def test_api_key_is_required_when_configured(client, store):
    app = create_app(router=client.app.state.router, online_store=store, api_key="s3cret")
    secured = TestClient(app)
    body = {"features": {col: 0.1 for col in FEATURE_COLUMNS}}
    assert secured.post("/predict", json=body).status_code == 401
    assert secured.post("/predict", json=body, headers={"X-API-Key": "nope"}).status_code == 401
    assert secured.post("/predict", json=body, headers={"X-API-Key": "s3cret"}).status_code == 200
    assert secured.get("/health").status_code == 200
