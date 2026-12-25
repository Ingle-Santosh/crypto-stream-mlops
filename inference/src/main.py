import math
import secrets
import time

from fastapi import Depends, FastAPI, Header, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, generate_latest

from common.config import get_settings
from common.logging import configure_logging
from feature_store.src.feature_views import OnlineFeatureStore
from feature_store.src.prediction_log import PredictionLog
from inference.src.models.pytorch_model import SequenceTooShortError
from inference.src.models.router import ModelRouter
from inference.src.schemas.prediction import (
    HealthResponse,
    ModelStatus,
    PredictRequest,
    PredictResponse,
)

logger = configure_logging("inference.api")


PREDICTION_LOG_FAILURES = Counter(
    "csm_prediction_log_failures_total", "Predictions served but not recorded for evaluation"
)


def loggable_predictions(response: PredictResponse) -> list[dict]:
    """Flatten the primary and shadow predictions into one record each."""
    records = []
    for role, prediction in (("primary", response), ("shadow", response.shadow)):
        if prediction is None:
            continue
        records.append(
            {
                "symbol": response.symbol,
                "feature_close_time": response.feature_close_time,
                "served_at_ms": int(time.time() * 1000),
                "role": role,
                "model_type": prediction.model_type,
                "model_version": prediction.model_version,
                "horizon_minutes": prediction.horizon_minutes,
                "probability_up": prediction.probability_up,
                "signal": prediction.signal,
            }
        )
    return records


def invalid_features(row: dict, required: list[str]) -> list[str]:
    """Return required feature names that are absent or not finite numbers."""
    bad = []
    for name in required:
        value = row.get(name)
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            bad.append(name)
    return bad


def create_app(
    router: ModelRouter | None = None,
    online_store: OnlineFeatureStore | None = None,
    max_feature_age_seconds: float | None = None,
    api_key: str | None = None,
) -> FastAPI:
    settings = get_settings()
    expected_key = api_key or (settings.api_key.get_secret_value() if settings.api_key else None)

    def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
        if expected_key and not secrets.compare_digest(
            (x_api_key or "").encode(), expected_key.encode()
        ):
            raise HTTPException(status_code=401, detail="Missing or invalid X-API-Key")

    max_age_s = max_feature_age_seconds or settings.max_feature_age_seconds
    app = FastAPI(
        title="Crypto Stream MLOps Inference API",
        version="0.1.0",
        description="Low-latency Champion/Challenger/Shadow crypto direction inference service",
    )

    model_router = router or ModelRouter()
    feature_store = online_store or OnlineFeatureStore()

    prediction_log = PredictionLog(feature_store.client)

    app.state.router = model_router
    app.state.feature_store = feature_store

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        model_router.reload_if_changed()
        return HealthResponse(
            status="ok",
            ready=model_router.is_ready,
            redis_connected=feature_store.ping(),
            router_mode=model_router.mode,
            models=model_router.statuses(),
        )

    @app.get("/ready")
    def ready() -> dict[str, bool]:
        model_router.reload_if_changed()
        if not model_router.is_ready:
            raise HTTPException(status_code=503, detail="No models loaded")
        return {"ready": True}

    @app.get("/models", response_model=list[ModelStatus])
    def list_models() -> list[ModelStatus]:
        model_router.reload_if_changed()
        return model_router.statuses()

    @app.post("/predict", response_model=PredictResponse, dependencies=[Depends(require_api_key)])
    def predict(request: PredictRequest) -> PredictResponse:
        model_router.reload_if_changed()
        if not model_router.is_ready:
            raise HTTPException(status_code=503, detail="No models loaded for inference")

        sym = request.symbol.upper()
        if model_router.symbols and sym not in model_router.symbols:
            raise HTTPException(
                status_code=404,
                detail=f"No model for {sym}. Available: {', '.join(sorted(model_router.symbols))}",
            )
        features = request.features
        sequence = request.sequence
        source: str = "request"

        if features is None:
            source = "redis"
            try:
                features = feature_store.get_online_features(sym)
                if sequence is None:
                    sequence = feature_store.get_online_sequence(sym)
            except Exception as exc:
                logger.error("online_feature_fetch_failed", symbol=sym, error=str(exc))
                raise HTTPException(
                    status_code=503,
                    detail="Unable to fetch online features from Redis",
                ) from exc

            if features is None:
                raise HTTPException(
                    status_code=404,
                    detail=f"No online features materialized in Redis for symbol {sym}",
                )

            age_s = time.time() - float(features.get("close_time", 0)) / 1000.0
            if age_s > max_age_s:
                logger.warning("online_features_stale", symbol=sym, age_seconds=round(age_s, 1))
                raise HTTPException(
                    status_code=503,
                    detail=f"Online features for {sym} are stale ({age_s:.0f}s > {max_age_s:.0f}s)",
                )

        for row in [features, *(sequence or [])]:
            bad = invalid_features(row, model_router.required_features)
            if bad:
                raise HTTPException(
                    status_code=422 if source == "request" else 503,
                    detail=f"Missing or non-finite features: {', '.join(bad)}",
                )

        try:
            response = model_router.predict(
                symbol=sym,
                features=features,
                sequence=sequence,
                feature_source=source,  # type: ignore[arg-type]
                route_override=request.route_override,
            )
        except SequenceTooShortError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            logger.error("prediction_failed", symbol=sym, error=str(exc))
            raise HTTPException(status_code=500, detail="Prediction failed") from exc

        # Only live features can later be matched with what the market did
        if source == "redis":
            try:
                prediction_log.append(loggable_predictions(response))
            except Exception as exc:
                PREDICTION_LOG_FAILURES.inc()
                logger.warning("prediction_log_failed", symbol=sym, error=str(exc))
        return response

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    logger.info(
        "inference_api_initialized",
        environment=settings.environment,
        router_mode=model_router.mode,
        ready=model_router.is_ready,
    )
    return app


app = create_app()
