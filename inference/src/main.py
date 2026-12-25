from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from common.config import get_settings
from common.logging import configure_logging
from feature_store.src.feature_views import OnlineFeatureStore
from inference.src.models.router import ModelRouter
from inference.src.schemas.prediction import (
    HealthResponse,
    ModelStatus,
    PredictRequest,
    PredictResponse,
)

logger = configure_logging("inference.api")


def create_app(
    router: ModelRouter | None = None,
    online_store: OnlineFeatureStore | None = None,
) -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="Crypto Stream MLOps Inference API",
        version="0.1.0",
        description="Low-latency Champion/Challenger/Shadow crypto direction inference service",
    )

    model_router = router or ModelRouter()
    feature_store = online_store or OnlineFeatureStore()

    app.state.router = model_router
    app.state.feature_store = feature_store

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            ready=model_router.is_ready,
            redis_connected=feature_store.ping(),
            router_mode=model_router.mode,
            models=model_router.statuses(),
        )

    @app.get("/ready")
    def ready() -> dict[str, bool]:
        if not model_router.is_ready:
            raise HTTPException(status_code=503, detail="No models loaded")
        return {"ready": True}

    @app.get("/models", response_model=list[ModelStatus])
    def list_models() -> list[ModelStatus]:
        return model_router.statuses()

    @app.post("/predict", response_model=PredictResponse)
    def predict(request: PredictRequest) -> PredictResponse:
        if not model_router.is_ready:
            raise HTTPException(status_code=503, detail="No models loaded for inference")

        sym = request.symbol.upper()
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
                    detail=f"Unable to fetch online features from Redis: {exc}",
                ) from exc

            if features is None:
                raise HTTPException(
                    status_code=404,
                    detail=f"No online features materialized in Redis for symbol {sym}",
                )

        try:
            return model_router.predict(
                symbol=sym,
                features=features,
                sequence=sequence,
                feature_source=source,  # type: ignore[arg-type]
                route_override=request.route_override,
            )
        except Exception as exc:
            logger.error("prediction_failed", symbol=sym, error=str(exc))
            raise HTTPException(status_code=500, detail=str(exc)) from exc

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
