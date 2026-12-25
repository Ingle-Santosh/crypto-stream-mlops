from pathlib import Path
from typing import Any

import mlflow
from mlflow.tracking import MlflowClient

from common.config import get_settings
from common.logging import configure_logging
from training.evaluation.gate import GateResult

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


def register_candidate(
    model_name: str,
    run_id: str,
    gate: GateResult,
    alias: str | None,
    artifact_path: str = "model",
    tracking_uri: str | None = None,
) -> dict[str, Any]:
    """Register a run's model with its gate outcome, moving `alias` to it when given."""
    uri = configure_mlflow(tracking_uri=tracking_uri)
    client = MlflowClient(tracking_uri=uri)

    result = mlflow.register_model(model_uri=f"runs:/{run_id}/{artifact_path}", name=model_name)
    version = str(result.version)
    client.set_model_version_tag(model_name, version, "gate_passed", str(gate.passed).lower())
    if gate.reasons:
        client.set_model_version_tag(
            model_name, version, "gate_reasons", "; ".join(gate.reasons)
        )
    if alias is not None:
        client.set_registered_model_alias(model_name, alias, version)

    summary = {
        "model_name": model_name,
        "version": version,
        "run_id": run_id,
        "assigned_alias": alias,
        "gate_passed": gate.passed,
    }
    logger.info("model_registered", **summary)
    return summary
