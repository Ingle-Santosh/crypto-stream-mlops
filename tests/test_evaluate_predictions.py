import fakeredis

from feature_store.src.prediction_log import PredictionLog
from orchestration.jobs.evaluate_predictions import run_prediction_evaluation
from streaming.src.parquet_writer import ParquetWriter


def test_predictions_are_drained_and_scored_once_per_candle(
    tmp_path, tmp_data_lake, sample_klines_factory
):
    rows = sample_klines_factory(n=60)
    ParquetWriter(base_path=tmp_data_lake / "bronze").append_batch(rows)
    log = PredictionLog(fakeredis.FakeRedis(decode_responses=True))

    def record(i, up):
        return {
            "symbol": "BTCUSDT",
            "feature_close_time": rows[i]["close_time"],
            "served_at_ms": rows[i]["close_time"] + 500,
            "role": "primary",
            "model_type": "xgboost",
            "model_version": "v1",
            "horizon_minutes": 5,
            "probability_up": 0.9 if up else 0.1,
            "signal": "LONG" if up else "SHORT",
        }

    # A perfect forecaster; the last five candles have no outcome yet
    perfect = [
        record(i, i + 5 < 60 and rows[i + 5]["close_price"] > rows[i]["close_price"])
        for i in range(60)
    ]
    log.append(perfect + perfect[:10])

    kwargs = dict(
        log=log,
        bronze_dir=tmp_data_lake / "bronze",
        predictions_dir=tmp_path / "predictions",
        reports_dir=tmp_path / "reports",
    )
    result = run_prediction_evaluation(**kwargs)["models"]["xgboost:v1"]
    assert result["evaluated_predictions"] == 55
    assert result["roc_auc"] == 1.0
    assert result["signal_hit_rate"] == 1.0
    assert log.read() == []

    # History persists after the buffer is drained
    again = run_prediction_evaluation(**kwargs)["models"]["xgboost:v1"]
    assert again["evaluated_predictions"] == 55
