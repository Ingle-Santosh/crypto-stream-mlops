import json
from pathlib import Path
from typing import Any

import mlflow
from mlflow.tracking import MlflowClient

from common.config import get_settings
from common.logging import configure_logging

logger = configure_logging("training.registry")


def configure_mlflow(tracking_uri: str | None = None, experiment_name: str | None = None) -> str:
    settings = get_settings()
    uri = tracking_uri or settings.mlflow_tracking_uri
    name = experiment_name or settings.mlflow_experiment_name
    mlflow.set_tracking_uri(uri)
    if uri.startswith("sqlite:///"):
        db_file = Path(uri.replace("sqlite:///", ""))
        db_file.parent.mkdir(parents=True, exist_ok=True)
        # MLflow otherwise defaults to ./mlruns, regardless of where the database lives
        if mlflow.get_experiment_by_name(name) is None:
            artifact_dir = db_file.parent.resolve() / "artifacts" / name
            mlflow.create_experiment(name, artifact_location=artifact_dir.as_uri())
    mlflow.set_experiment(name)
    return uri


def register_and_evaluate_promotion(
    model_name: str,
    run_id: str,
    artifact_path: str,
    metrics: dict[str, float],
    tracking_uri: str | None = None,
    min_roc_auc: float = 0.50,
    max_brier_score: float = 0.26,
    alias_on_pass: str = "champion",
) -> dict[str, Any]:
    """Register an MLflow run model and promote its alias if quality gates pass."""
    uri = configure_mlflow(tracking_uri=tracking_uri)
    client = MlflowClient(tracking_uri=uri)

    model_uri = f"runs:/{run_id}/{artifact_path}"
    result = mlflow.register_model(model_uri=model_uri, name=model_name)
    version = str(result.version)

    roc_auc = float(metrics.get("roc_auc", 0.0))
    brier = float(metrics.get("brier_score", 1.0))

    # Compare with existing champion if present
    current_champion_auc: float | None = None
    try:
        champ_mv = client.get_model_version_by_alias(model_name, "champion")
        champ_run = client.get_run(champ_mv.run_id)
        current_champion_auc = float(champ_run.data.metrics.get("test_roc_auc", 0.0))
    except Exception:
        current_champion_auc = None

    passed_gate = (roc_auc >= min_roc_auc) and (brier <= max_brier_score)
    beats_champion = current_champion_auc is None or roc_auc >= current_champion_auc

    assigned_alias = alias_on_pass if (passed_gate and beats_champion) else "challenger"
    client.set_registered_model_alias(model_name, assigned_alias, version)

    summary = {
        "model_name": model_name,
        "version": version,
        "run_id": run_id,
        "assigned_alias": assigned_alias,
        "passed_gate": passed_gate,
        "beats_champion": beats_champion,
        "roc_auc": roc_auc,
        "previous_champion_auc": current_champion_auc,
    }
    logger.info("model_registered", **summary)
    return summary


if __name__ == "__main__":
    settings = get_settings()
    for kind, name in (
        ("xgboost", settings.champion_model_name),
        ("pytorch", settings.challenger_model_name),
    ):
        meta_file = settings.models_dir / kind / "metadata.json"
        if meta_file.exists():
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            if meta.get("run_id"):
                register_and_evaluate_promotion(
                    model_name=name,
                    run_id=meta["run_id"],
                    artifact_path=meta.get("artifact_path", "model"),
                    metrics=meta.get("test_metrics", {}),
                    alias_on_pass="champion" if kind == "xgboost" else "challenger",
                )
