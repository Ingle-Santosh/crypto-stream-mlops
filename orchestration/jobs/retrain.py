from pathlib import Path
from typing import Any

from common.config import get_settings
from common.logging import configure_logging
from orchestration.jobs.drift_monitor import run_drift_monitor
from orchestration.jobs.materialize_features import run_materialization
from training.pipelines.train_pytorch import train_pytorch_pipeline
from training.pipelines.train_xgboost import train_xgboost_pipeline

logger = configure_logging("orchestration.retrain")


def run_retraining_pipeline(
    symbol: str | None = None,
    force: bool = True,
    recover_gaps: bool = False,
    bronze_dir: Path | None = None,
    silver_dir: Path | None = None,
    gold_dir: Path | None = None,
    models_dir: Path | None = None,
    reports_dir: Path | None = None,
    tracking_uri: str | None = None,
    push_to_redis: bool = True,
    xgb_estimators: int = 300,
    pytorch_epochs: int = 6,
) -> dict[str, Any]:
    """Automated retraining workflow: optional gap recovery -> Silver/Gold -> drift gate -> train & promote."""
    settings = get_settings()
    sym = (symbol or settings.primary_symbol).upper()

    if recover_gaps:
        from backfill.src.recover_missing_candles import recover_missing_candles

        recover_missing_candles(symbol=sym, bronze_dir=bronze_dir)

    mat_result = run_materialization(
        symbol=sym,
        bronze_dir=bronze_dir,
        silver_dir=silver_dir,
        gold_dir=gold_dir,
        push_to_redis=push_to_redis,
    )

    if not force:
        try:
            drift = run_drift_monitor(
                symbol=sym,
                gold_dir=gold_dir,
                models_dir=models_dir,
                reports_dir=reports_dir,
            )
            if not drift["overall_drift_detected"]:
                logger.info("retrain_skipped_no_drift", symbol=sym, max_psi=drift["max_psi"])
                return {"status": "skipped_no_drift", "drift": drift, "materialization": mat_result}
        except FileNotFoundError:
            logger.info("retrain_initial_bootstrap_no_reference_stats", symbol=sym)

    xgb_result = train_xgboost_pipeline(
        symbol=sym,
        gold_dir=gold_dir,
        models_dir=models_dir,
        tracking_uri=tracking_uri,
        n_estimators=xgb_estimators,
    )
    torch_result = train_pytorch_pipeline(
        symbol=sym,
        gold_dir=gold_dir,
        models_dir=models_dir,
        tracking_uri=tracking_uri,
        epochs=pytorch_epochs,
    )

    summary = {
        "status": "retrained",
        "symbol": sym,
        "materialization": mat_result,
        "xgboost": xgb_result,
        "pytorch": torch_result,
    }
    logger.info(
        "retraining_pipeline_complete",
        symbol=sym,
        xgb_auc=xgb_result["test_metrics"]["roc_auc"],
        pytorch_auc=torch_result["test_metrics"]["roc_auc"],
    )
    return summary


if __name__ == "__main__":
    run_retraining_pipeline(force=True)
