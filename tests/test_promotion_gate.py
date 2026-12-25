import numpy as np
import pytest

from training.evaluation.gate import base_rate_log_loss, evaluate_gate
from training.pipelines import train_xgboost
from training.pipelines.train_xgboost import train_xgboost_pipeline
from training.registry.serving_bundle import install_bundle

GOOD = {"roc_auc": 0.55, "log_loss": 0.68}
LOSING = {"bt_total_return": -0.4}


def test_constant_prediction_does_not_pass():
    y = np.array([0, 1] * 50)
    baseline = base_rate_log_loss(y, y)
    assert baseline == pytest.approx(np.log(2))
    result = evaluate_gate({"roc_auc": 0.5, "log_loss": baseline}, LOSING, baseline)
    assert result.passed is False
    assert len(result.reasons) == 2


def test_candidate_must_not_be_worse_than_incumbent():
    assert evaluate_gate(GOOD, LOSING, 0.693, incumbent_log_loss=0.69).passed is True
    assert evaluate_gate(GOOD, LOSING, 0.693, incumbent_log_loss=0.67).passed is False


def test_backtest_return_blocks_only_when_configured():
    assert evaluate_gate(GOOD, LOSING, 0.693).passed is True
    assert evaluate_gate(GOOD, LOSING, 0.693, min_backtest_return=0.0).passed is False


def test_install_bundle_replaces_serving_files(tmp_path):
    candidate, serving = tmp_path / "candidate", tmp_path / "serving"
    candidate.mkdir()
    for name in ("model.json", "metadata.json"):
        (candidate / name).write_text("new")
    install_bundle(candidate, serving)
    assert sorted(p.name for p in serving.iterdir()) == ["metadata.json", "model.json"]


def test_rejected_candidate_leaves_serving_model_untouched(
    tmp_path, tmp_data_lake, sample_klines_factory, monkeypatch
):
    import pandas as pd

    from data_lake.src.gold_features import build_gold_dataset
    from data_lake.src.silver_transform import clean_bronze_to_silver

    silver = clean_bronze_to_silver(pd.DataFrame(sample_klines_factory(n=450)), "BTCUSDT")
    gold_dir = tmp_data_lake / "gold" / "btcusdt"
    gold_dir.mkdir()
    build_gold_dataset(silver).to_parquet(gold_dir / "features.parquet")

    # Incumbent that no candidate can beat
    monkeypatch.setattr(train_xgboost, "_incumbent_log_loss", lambda *_: 0.0)
    serving = tmp_path / "models" / "xgboost"
    serving.mkdir(parents=True)
    (serving / "model.json").write_text("incumbent")

    result = train_xgboost_pipeline(
        gold_dir=tmp_data_lake / "gold",
        models_dir=tmp_path / "models",
        tracking_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
        n_estimators=5,
        register_model=False,
    )
    assert result["promoted"] is False
    assert (serving / "model.json").read_text() == "incumbent"
    assert (tmp_path / "models" / "candidates" / "xgboost" / "model.json").exists()
