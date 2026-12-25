from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from common.config import get_settings
from common.intervals import interval_to_ms
from common.logging import configure_logging
from feature_store.src.feature_views import OnlineFeatureStore
from feature_store.src.prediction_log import PredictionLog
from training.evaluation.evaluate import compute_classification_metrics

logger = configure_logging("orchestration.evaluate_predictions")

# One prediction per candle and model counts, however often clients asked for it
DEDUP_KEYS = ["symbol", "model_type", "model_version", "feature_close_time"]


def drain_predictions(log: PredictionLog, predictions_dir: Path) -> int:
    """Move buffered predictions to Parquet, deleting them from Redis only once written."""
    entries = log.read()
    if not entries:
        return 0
    ids = [entry_id for entry_id, _ in entries]
    predictions_dir.mkdir(parents=True, exist_ok=True)
    # Named after the first entry, so a retry after a failed delete overwrites the same file
    path = predictions_dir / f"{ids[0]}.parquet"
    tmp = path.with_suffix(".tmp")
    pd.DataFrame([record for _, record in entries]).to_parquet(tmp, index=False)
    tmp.replace(path)
    log.delete(ids)
    return len(entries)


def score_predictions(
    predictions: pd.DataFrame, candles: pd.DataFrame, step_ms: int
) -> dict[str, dict[str, Any]]:
    """Compare predictions with realised returns. Predictions without an outcome yet are skipped."""
    df = predictions.drop_duplicates(subset=DEDUP_KEYS, keep="first").copy()
    closes = candles.drop_duplicates("close_time").set_index("close_time")["close_price"]
    entry = df["feature_close_time"].map(closes)
    exit_ = (df["feature_close_time"] + df["horizon_minutes"] * step_ms).map(closes)
    df["realised_return"] = np.log(exit_ / entry)
    df = df.dropna(subset=["realised_return"])

    results: dict[str, dict[str, Any]] = {}
    for (model_type, version), group in df.groupby(["model_type", "model_version"]):
        actual_up = (group["realised_return"] > 0).astype(int).to_numpy()
        direction = group["signal"].map({"LONG": 1, "SHORT": -1, "HOLD": 0})
        traded = group[direction != 0]
        gross = (traded["realised_return"] * direction[direction != 0]).to_numpy()
        results[f"{model_type}:{version}"] = {
            "model_type": model_type,
            "model_version": version,
            "evaluated_predictions": len(group),
            "signals": len(traded),
            "signal_hit_rate": round(float(np.mean(gross > 0)), 6) if len(gross) else None,
            "mean_gross_signal_return": round(float(np.mean(gross)), 8) if len(gross) else None,
            "last_feature_close_time": int(group["feature_close_time"].max()),
            **compute_classification_metrics(actual_up, group["probability_up"].to_numpy()),
        }
    return results


def run_prediction_evaluation(
    symbol: str | None = None,
    log: PredictionLog | None = None,
    bronze_dir: Path | None = None,
    predictions_dir: Path | None = None,
    reports_dir: Path | None = None,
) -> dict[str, Any]:
    """Drain logged predictions and report how each model version performs live."""
    settings = get_settings()
    sym = (symbol or settings.primary_symbol).upper()
    pred_dir = predictions_dir or settings.data_lake_root / "predictions"
    drained = drain_predictions(log or PredictionLog(OnlineFeatureStore().client), pred_dir)

    models: dict[str, Any] = {}
    prediction_files = sorted(pred_dir.glob("*.parquet"))
    candle_files = sorted(((bronze_dir or settings.bronze_dir) / sym.lower()).glob("*.parquet"))
    if prediction_files and candle_files:
        predictions = pd.concat([pd.read_parquet(p) for p in prediction_files], ignore_index=True)
        predictions = predictions[predictions["symbol"] == sym]
        candles = pd.concat(
            [pd.read_parquet(p, columns=["close_time", "close_price"]) for p in candle_files],
            ignore_index=True,
        )
        models = score_predictions(predictions, candles, interval_to_ms(settings.kline_interval))

    report = {
        "symbol": sym,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "models": models,
    }
    out_dir = reports_dir or settings.reports_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"live_performance_{sym.lower()}.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    logger.info("prediction_evaluation_complete", symbol=sym, drained=drained, models=len(models))
    return report


if __name__ == "__main__":
    run_prediction_evaluation()
