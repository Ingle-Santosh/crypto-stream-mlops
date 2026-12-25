import json

import numpy as np
from xgboost import XGBClassifier

from inference.src.models.pytorch_model import PyTorchSequencePredictor
from inference.src.models.router import ModelRouter
from inference.src.models.xgboost_model import XGBoostPredictor
from streaming.src.features.pipeline import FEATURE_COLUMNS


def _install(model_dir, run_id):
    model_dir.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    model = XGBClassifier(n_estimators=1)
    model.fit(rng.normal(size=(20, len(FEATURE_COLUMNS))), np.arange(20) % 2)
    model.save_model(str(model_dir / "model.json"))
    (model_dir / "metadata.json").write_text(json.dumps({"run_id": run_id}))


def test_router_picks_up_new_bundle_and_survives_a_broken_one(tmp_path):
    router = ModelRouter(
        champion=XGBoostPredictor(model_dir=tmp_path / "xgboost"),
        challenger=PyTorchSequencePredictor(model_dir=tmp_path / "pytorch"),
    )
    assert router.is_ready is False

    _install(tmp_path / "xgboost", "first")
    router.reload_if_changed()
    assert router.champion.model_version == "first"

    (tmp_path / "xgboost" / "model.json").write_text("not a model")
    (tmp_path / "xgboost" / "metadata.json").write_text(json.dumps({"run_id": "broken"}))
    router.reload_if_changed()
    assert router.champion.model_version == "first"

    _install(tmp_path / "xgboost", "second")
    router.reload_if_changed()
    assert router.champion.model_version == "second"
