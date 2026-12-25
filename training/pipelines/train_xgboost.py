from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import mlflow
import mlflow.xgboost
from xgboost import XGBClassifier

from common.config import get_settings
from common.logging import configure_logging
from feature_store.src.sources import get_gold_kline_source
from streaming.src.features.pipeline import FEATURE_COLUMNS
from training.evaluation.backtest import run_backtest
from training.evaluation.evaluate import (
    compute_classification_metrics,
    compute_reference_distribution,
    purged_time_split,
)
from training.evaluation.gate import base_rate_log_loss, evaluate_gate
from training.registry.register_model import configure_mlflow, register_candidate
from training.registry.serving_bundle import install_bundle

logger = configure_logging("training.xgboost")


def _incumbent_log_loss(serving_dir: Path, x_test, y_test) -> float | None:
    """Score the currently served model on the candidate's test fold."""
    model_path = serving_dir / "model.json"
    if not model_path.exists():
        return None
    incumbent = XGBClassifier()
    incumbent.load_model(str(model_path))
    if incumbent.get_booster().feature_names != list(x_test.columns):
        return None
    probs = incumbent.predict_proba(x_test)[:, 1]
    return compute_classification_metrics(y_test, probs)["log_loss"]


def train_xgboost_pipeline(
    symbol: str | None = None,
    gold_dir: Path | None = None,
    models_dir: Path | None = None,
    tracking_uri: str | None = None,
    n_estimators: int = 300,
    max_depth: int = 5,
    learning_rate: float = 0.03,
    register_model: bool = True,
    enforce_gate: bool = True,
) -> dict[str, Any]:
    """Train an XGBoost directional classifier with purged walk-forward split and MLflow logging."""
    settings = get_settings()
    sym = (symbol or settings.primary_symbol).upper()
    models_root = models_dir or settings.models_dir
    serving_dir = models_root / "xgboost"
    out_dir = models_root / "candidates" / "xgboost"
    out_dir.mkdir(parents=True, exist_ok=True)

    source = get_gold_kline_source(gold_dir=gold_dir)
    df = source.load_training_features(sym)

    horizon = settings.prediction_horizon_minutes
    split = purged_time_split(df, train_ratio=0.70, val_ratio=0.15, embargo_rows=horizon + 5)

    x_train, y_train = split.train[FEATURE_COLUMNS], split.train["target_up"].to_numpy(dtype=int)
    x_val, y_val = split.val[FEATURE_COLUMNS], split.val["target_up"].to_numpy(dtype=int)
    x_test, y_test = split.test[FEATURE_COLUMNS], split.test["target_up"].to_numpy(dtype=int)

    params = {
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "learning_rate": learning_rate,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 10,
        "reg_alpha": 0.5,
        "reg_lambda": 2.0,
        "eval_metric": "logloss",
        "early_stopping_rounds": 30,
        "tree_method": "hist",
        "random_state": 42,
        "n_jobs": -1,
    }

    configure_mlflow(tracking_uri=tracking_uri)

    with mlflow.start_run(run_name=f"xgboost-{sym.lower()}") as run:
        model = XGBClassifier(**params)
        model.fit(
            x_train,
            y_train,
            eval_set=[(x_val, y_val)],
            verbose=False,
        )

        val_probs = model.predict_proba(x_val)[:, 1]
        test_probs = model.predict_proba(x_test)[:, 1]

        val_metrics = compute_classification_metrics(y_val, val_probs)
        test_metrics = compute_classification_metrics(y_test, test_probs)
        bt_metrics = run_backtest(
            y_prob=test_probs,
            forward_returns=split.test["target_return"].to_numpy(dtype=float),
            horizon_minutes=horizon,
        )

        gate = evaluate_gate(
            test_metrics,
            bt_metrics,
            baseline_log_loss=base_rate_log_loss(y_train, y_test),
            incumbent_log_loss=_incumbent_log_loss(serving_dir, x_test, y_test),
            min_backtest_return=settings.promotion_min_backtest_return,
        )

        mlflow.log_params(
            {
                "model_type": "xgboost",
                "symbol": sym,
                "horizon_minutes": horizon,
                "train_rows": len(split.train),
                "val_rows": len(split.val),
                "test_rows": len(split.test),
                "gate_passed": gate.passed,
                "num_features": len(FEATURE_COLUMNS),
                **params,
            }
        )
        mlflow.log_metrics(
            {
                **{f"val_{k}": v for k, v in val_metrics.items()},
                **{f"test_{k}": v for k, v in test_metrics.items()},
                **bt_metrics,
            }
        )

        # Save local serving bundle + feature reference stats for drift monitoring
        model_path = out_dir / "model.json"
        model.save_model(str(model_path))

        importances = dict(
            sorted(
                zip(FEATURE_COLUMNS, [round(float(v), 6) for v in model.feature_importances_]),
                key=lambda kv: kv[1],
                reverse=True,
            )
        )
        ref_stats = compute_reference_distribution(split.train, FEATURE_COLUMNS)

        metadata = {
            "model_name": settings.champion_model_name,
            "model_type": "xgboost",
            "symbol": sym,
            "run_id": run.info.run_id,
            "artifact_path": "model",
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
            "horizon_minutes": horizon,
            "feature_columns": FEATURE_COLUMNS,
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
            "backtest_metrics": bt_metrics,
            "feature_importances": importances,
            "gate": {"passed": gate.passed, "reasons": gate.reasons},
        }
        (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        (out_dir / "reference_stats.json").write_text(
            json.dumps(ref_stats), encoding="utf-8"
        )

        mlflow.xgboost.log_model(
            model,
            name="model",
            input_example=x_test.iloc[:2],
            pip_requirements=["xgboost", "pandas", "numpy"],
        )
        mlflow.log_artifact(str(out_dir / "metadata.json"))

        run_id = run.info.run_id

    promoted = gate.passed or not enforce_gate
    if promoted:
        install_bundle(out_dir, serving_dir)
        model_path = serving_dir / "model.json"
    else:
        logger.warning("champion_candidate_rejected", symbol=sym, reasons=gate.reasons)

    registry_result = None
    if register_model:
        try:
            registry_result = register_candidate(
                model_name=settings.champion_model_name,
                run_id=run_id,
                gate=gate,
                tracking_uri=tracking_uri,
                alias="champion" if gate.passed else None,
            )
        except Exception as exc:
            logger.warning("xgboost_registry_step_skipped", error=str(exc))

    logger.info(
        "xgboost_training_complete",
        symbol=sym,
        run_id=run_id,
        test_roc_auc=test_metrics["roc_auc"],
        test_f1=test_metrics["f1"],
        bt_sharpe=bt_metrics["bt_sharpe"],
    )
    return {
        "run_id": run_id,
        "model_path": str(model_path),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "backtest_metrics": bt_metrics,
        "registry": registry_result,
        "gate_passed": gate.passed,
        "promoted": promoted,
    }


if __name__ == "__main__":
    train_xgboost_pipeline()
