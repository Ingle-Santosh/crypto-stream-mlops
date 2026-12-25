import mlflow
import numpy as np

from data_lake.src.gold_features import run_gold_features
from data_lake.src.silver_transform import run_silver_transform
from streaming.src.parquet_writer import ParquetWriter
from training.evaluation.backtest import run_backtest
from training.evaluation.evaluate import compute_classification_metrics, purged_time_split
from training.pipelines.train_pytorch import train_pytorch_pipeline
from training.pipelines.train_xgboost import train_xgboost_pipeline


def test_purged_time_split_enforces_embargo(sample_klines_df):
    split = purged_time_split(sample_klines_df, train_ratio=0.6, val_ratio=0.2, embargo_rows=10)
    assert split.train["open_time"].max() < split.val["open_time"].min()
    assert split.val["open_time"].max() < split.test["open_time"].min()
    # Gap between train max and val min must be at least 11 minutes (10 embargo rows + 1 step)
    assert (split.val["open_time"].min() - split.train["open_time"].max()) >= 11 * 60_000


def test_classification_metrics_and_backtest():
    y_true = np.array([1, 0, 1, 1, 0, 0, 1, 0, 1, 0])
    y_prob = np.array([0.8, 0.2, 0.7, 0.65, 0.3, 0.4, 0.9, 0.1, 0.6, 0.35])
    fwd_ret = np.array([0.01, -0.01, 0.008, 0.005, -0.007, -0.002, 0.012, -0.01, 0.004, -0.005])

    metrics = compute_classification_metrics(y_true, y_prob)
    assert metrics["roc_auc"] == 1.0
    assert metrics["accuracy"] == 1.0

    bt = run_backtest(y_prob, fwd_ret, horizon_minutes=1, fee_bps=1.0, slippage_bps=0.5)
    assert bt["bt_total_return"] > 0.0
    assert bt["bt_win_rate"] == 1.0


def test_xgboost_and_pytorch_training_end_to_end(tmp_path, tmp_data_lake, sample_klines_factory):
    rows = sample_klines_factory(n=450)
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

    xgb_res = train_xgboost_pipeline(
        symbol="BTCUSDT",
        gold_dir=tmp_data_lake / "gold",
        models_dir=models_dir,
        tracking_uri=tracking_uri,
        n_estimators=20,
        max_depth=3,
        register_model=True,
        enforce_gate=False,
    )
    assert xgb_res["registry"]["gate_passed"] == xgb_res["gate_passed"]
    assert (models_dir / "xgboost" / "model.json").exists()
    assert (models_dir / "xgboost" / "reference_stats.json").exists()
    assert 0.0 <= xgb_res["test_metrics"]["roc_auc"] <= 1.0
    artifact_uri = mlflow.get_run(xgb_res["run_id"]).info.artifact_uri
    assert tmp_path.resolve().as_uri() in artifact_uri

    torch_res = train_pytorch_pipeline(
        symbol="BTCUSDT",
        gold_dir=tmp_data_lake / "gold",
        models_dir=models_dir,
        tracking_uri=tracking_uri,
        sequence_length=15,
        epochs=2,
        batch_size=32,
        hidden_dim=16,
        register_model=True,
    )
    assert (models_dir / "pytorch" / "model.pt").exists()
    assert (models_dir / "pytorch" / "scaler.json").exists()
    assert 0.0 <= torch_res["test_metrics"]["roc_auc"] <= 1.0
