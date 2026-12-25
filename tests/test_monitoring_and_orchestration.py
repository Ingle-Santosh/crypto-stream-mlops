import json
from pathlib import Path

import fakeredis
import numpy as np
import pandas as pd
import yaml

from feature_store.src.feature_views import OnlineFeatureStore
from monitoring.src.drift_reporter import evaluate_feature_drift
from orchestration.jobs.materialize_features import run_materialization
from streaming.src.parquet_writer import ParquetWriter
from training.evaluation.evaluate import compute_reference_distribution


def test_drift_detection_unshifted_vs_shifted():
    rng = np.random.default_rng(7)
    ref_df = pd.DataFrame(
        {
            "f1": rng.normal(0.0, 1.0, 1000),
            "f2": rng.normal(5.0, 2.0, 1000),
        }
    )
    ref_stats = compute_reference_distribution(ref_df, ["f1", "f2"])

    # Unshifted current window
    cur_ok = pd.DataFrame(
        {
            "f1": rng.normal(0.0, 1.0, 500),
            "f2": rng.normal(5.0, 2.0, 500),
        }
    )
    report_ok = evaluate_feature_drift(ref_stats, cur_ok, psi_threshold=0.25)
    assert report_ok["overall_drift_detected"] is False
    assert report_ok["max_psi"] < 0.25

    # Heavily shifted current window
    cur_bad = pd.DataFrame(
        {
            "f1": rng.normal(3.0, 1.5, 500),
            "f2": rng.normal(12.0, 3.0, 500),
        }
    )
    report_bad = evaluate_feature_drift(ref_stats, cur_bad, psi_threshold=0.25)
    assert report_bad["overall_drift_detected"] is True
    assert report_bad["drifted_feature_count"] == 2
    assert report_bad["max_psi"] > 0.25


def test_dashboards_and_alert_rules_valid():
    for dash in (
        Path("monitoring/dashboards/system_health.json"),
        Path("monitoring/dashboards/market_intelligence.json"),
    ):
        parsed = json.loads(dash.read_text(encoding="utf-8"))
        assert "panels" in parsed and len(parsed["panels"]) >= 4

    rules = yaml.safe_load(Path("infra/monitoring/alert-rules.yaml").read_text(encoding="utf-8"))
    assert "groups" in rules
    assert len(rules["groups"][0]["rules"]) >= 4


def test_orchestration_materialize_job(tmp_data_lake, sample_klines_factory):
    rows = sample_klines_factory(n=180)
    ParquetWriter(base_path=tmp_data_lake / "bronze").append_batch(rows)
    store = OnlineFeatureStore(
        redis_client=fakeredis.FakeRedis(decode_responses=True), sequence_length=20
    )

    res = run_materialization(
        symbol="BTCUSDT",
        bronze_dir=tmp_data_lake / "bronze",
        silver_dir=tmp_data_lake / "silver",
        gold_dir=tmp_data_lake / "gold",
        online_store=store,
        push_to_redis=True,
    )
    assert res["silver_rows"] == 180
    assert res["materialized_steps"] == 20


def test_ordinary_regime_changes_in_training_period_are_not_drift():
    rng = np.random.default_rng(3)
    # Each "day" has its own volatility level, as crypto returns do
    levels = np.tile([0.5, 1.0, 2.0], 10)
    ref_df = pd.DataFrame({"vol": np.concatenate([rng.normal(v, 0.1, 200) for v in levels])})
    ref_df["dow_sin"] = np.repeat(np.sin(np.arange(30) % 7), 200)
    stats = compute_reference_distribution(ref_df, ["vol", "dow_sin"], window_rows=200)

    ordinary = evaluate_feature_drift(stats, ref_df.tail(200))
    assert ordinary["overall_drift_detected"] is False
    assert "dow_sin" not in ordinary["features"]

    unusual = pd.DataFrame({"vol": rng.normal(9.0, 0.1, 200), "dow_sin": 0.0})
    assert evaluate_feature_drift(stats, unusual)["overall_drift_detected"] is True


def test_values_far_beyond_the_top_bin_are_drift():
    rng = np.random.default_rng(5)
    # The most volatile training days already fill only the top bins, saturating PSI
    levels = np.tile([1.0, 2.0, 10.0], 10)
    ref_df = pd.DataFrame({"vol": np.concatenate([rng.normal(v, 0.1, 200) for v in levels])})
    stats = compute_reference_distribution(ref_df, ["vol"], window_rows=200)

    extreme = pd.DataFrame({"vol": rng.normal(60.0, 0.1, 200)})
    assert evaluate_feature_drift(stats, extreme)["overall_drift_detected"] is True


def test_exporter_publishes_newest_model_version(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from monitoring.src import exporter

    def model(version, last, auc):
        return {
            "model_type": "xgboost",
            "model_version": version,
            "last_feature_close_time": last,
            "roc_auc": auc,
            "log_loss": 0.69,
            "signal_hit_rate": None,
            "evaluated_predictions": 10,
        }

    report = {"models": {"new": model("new", 2, 0.6), "old": model("old", 1, 0.4)}}
    (tmp_path / "live_performance_btcusdt.json").write_text(json.dumps(report))
    monkeypatch.setattr(exporter, "get_settings", lambda: SimpleNamespace(reports_dir=tmp_path))

    exporter.collect_live_performance("BTCUSDT")
    gauge = exporter.LIVE_METRICS["roc_auc"].labels(symbol="BTCUSDT", model_type="xgboost")
    assert gauge._value.get() == 0.6
