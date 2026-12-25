from datetime import datetime, timezone
import json
import signal
import time

from prometheus_client import Gauge, start_http_server

from backfill.src.gap_detector import detect_all_gaps
from backfill.src.metadata import MetadataStore
from common.config import get_settings
from common.logging import configure_logging
from feature_store.src.feature_views import OnlineFeatureStore
from monitoring.src.drift_reporter import generate_drift_report

logger = configure_logging("monitoring.exporter")

BRONZE_INTERNAL_GAPS = Gauge(
    "csm_bronze_internal_gaps",
    "Number of internal missing candle gaps in Bronze partitions",
    ["symbol"],
)
BRONZE_MISSING_CANDLES = Gauge(
    "csm_bronze_missing_candles_total",
    "Total missing candles (internal + tail) detected in Bronze layer",
    ["symbol"],
)
BRONZE_TAIL_LAG_SECONDS = Gauge(
    "csm_bronze_tail_lag_seconds",
    "Seconds elapsed since the latest ingested candle watermark",
    ["symbol"],
)
ONLINE_FEATURE_AGE_SECONDS = Gauge(
    "csm_online_feature_age_seconds",
    "Age in seconds of the latest online feature in Redis",
    ["symbol"],
)
FEATURE_DRIFT_PSI = Gauge(
    "csm_feature_drift_psi",
    "Population Stability Index (PSI) per monitored feature",
    ["symbol", "feature"],
)
FEATURE_DRIFT_MAX_PSI = Gauge(
    "csm_feature_drift_max_psi",
    "Maximum feature PSI observed across monitored features",
    ["symbol"],
)
FEATURE_DRIFT_DETECTED = Gauge(
    "csm_feature_drift_detected",
    "1 if overall feature drift threshold breached, else 0",
    ["symbol"],
)

LIVE_METRICS = {
    metric: Gauge(f"csm_live_{metric}", description, ["symbol", "model_type"])
    for metric, description in {
        "roc_auc": "ROC AUC of served predictions against realised moves",
        "log_loss": "Log loss of served predictions against realised moves",
        "signal_hit_rate": "Share of LONG/SHORT signals that moved the predicted way",
        "evaluated_predictions": "Served predictions whose outcome is known",
    }.items()
}


def collect_live_performance(symbol: str) -> None:
    """Export the newest version of each model from the latest evaluation report."""
    path = get_settings().reports_dir / f"live_performance_{symbol.lower()}.json"
    if not path.exists():
        return
    models = json.loads(path.read_text(encoding="utf-8"))["models"].values()
    for model in sorted(models, key=lambda m: m["last_feature_close_time"]):
        for metric, gauge in LIVE_METRICS.items():
            if model[metric] is not None:
                gauge.labels(symbol=symbol, model_type=model["model_type"]).set(model[metric])


def collect_metrics_once(symbol: str | None = None) -> dict[str, float]:
    """Collect data-lake, Redis freshness, and feature drift metrics once."""
    settings = get_settings()
    sym = (symbol or settings.primary_symbol).upper()
    now_s = datetime.now(timezone.utc).timestamp()
    snapshot: dict[str, float] = {}

    # 1. Bronze lag & gap metrics
    try:
        metadata = MetadataStore(read_only=True)
        latest_ts = metadata.get_latest_timestamp(sym, settings.kline_interval)
        if latest_ts is not None:
            lag_s = max(0.0, now_s - (latest_ts / 1000.0))
            BRONZE_TAIL_LAG_SECONDS.labels(symbol=sym).set(lag_s)
            snapshot["bronze_tail_lag_seconds"] = lag_s

        gaps = detect_all_gaps(symbol=sym, metadata=metadata)
        internal_count = sum(1 for g in gaps if g.kind == "internal")
        total_missing = sum(g.missing_candles for g in gaps)
        BRONZE_INTERNAL_GAPS.labels(symbol=sym).set(internal_count)
        BRONZE_MISSING_CANDLES.labels(symbol=sym).set(total_missing)
        snapshot["internal_gaps"] = float(internal_count)
        snapshot["total_missing_candles"] = float(total_missing)
    except Exception as exc:
        logger.warning("exporter_bronze_check_failed", error=str(exc))

    # 2. Redis online feature freshness
    try:
        store = OnlineFeatureStore()
        latest_feat = store.get_online_features(sym)
        if latest_feat and "close_time" in latest_feat:
            age_s = max(0.0, now_s - (float(latest_feat["close_time"]) / 1000.0))
            ONLINE_FEATURE_AGE_SECONDS.labels(symbol=sym).set(age_s)
            snapshot["online_feature_age_seconds"] = age_s
    except Exception as exc:
        logger.warning("exporter_redis_check_failed", error=str(exc))

    # 3. Feature drift PSI metrics
    try:
        report = generate_drift_report(symbol=sym)
        FEATURE_DRIFT_MAX_PSI.labels(symbol=sym).set(report["max_psi"])
        FEATURE_DRIFT_DETECTED.labels(symbol=sym).set(
            1.0 if report["overall_drift_detected"] else 0.0
        )
        for feat_name, feat_info in report["features"].items():
            FEATURE_DRIFT_PSI.labels(symbol=sym, feature=feat_name).set(feat_info["psi"])
        snapshot["max_psi"] = float(report["max_psi"])
    except FileNotFoundError:
        logger.debug("exporter_drift_skipped_no_reference_stats")
    except Exception as exc:
        logger.warning("exporter_drift_check_failed", error=str(exc))

    # 4. Realised performance of served predictions
    try:
        collect_live_performance(sym)
    except Exception as exc:
        logger.warning("exporter_live_performance_failed", error=str(exc))

    return snapshot


def run_exporter(poll_interval_seconds: int = 60) -> None:
    settings = get_settings()
    running = True

    def _stop(signum, _frame):
        nonlocal running
        logger.info("exporter_stopping", signal=signum)
        running = False

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _stop)
        except (ValueError, OSError):
            pass

    start_http_server(settings.exporter_port)
    logger.info("prometheus_exporter_started", port=settings.exporter_port)

    while running:
        for sym in settings.symbol_list:
            collect_metrics_once(sym)
        for _ in range(poll_interval_seconds):
            if not running:
                break
            time.sleep(1)


if __name__ == "__main__":
    run_exporter()
