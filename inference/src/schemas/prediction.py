from typing import Literal

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    symbol: str = Field(default="BTCUSDT", min_length=2, max_length=20)
    features: dict[str, float] | None = Field(
        default=None,
        description="Optional explicit feature dict; if omitted, fetched from Redis online store.",
    )
    sequence: list[dict[str, float]] | None = Field(
        default=None,
        description="Optional rolling feature sequence for PyTorch GRU model.",
    )
    route_override: Literal["champion", "challenger", "ab_split", "shadow"] | None = None


class ShadowPrediction(BaseModel):
    model_name: str
    model_type: str
    model_version: str
    probability_up: float
    signal: Literal["LONG", "SHORT", "HOLD"]
    latency_ms: float
    horizon_minutes: int
    agrees_with_primary: bool


class PredictResponse(BaseModel):
    symbol: str
    model_name: str
    model_type: str
    model_version: str
    route_mode: str
    probability_up: float = Field(..., ge=0.0, le=1.0)
    signal: Literal["LONG", "SHORT", "HOLD"]
    confidence: float = Field(..., ge=0.0, le=1.0)
    latency_ms: float = Field(..., ge=0.0)
    feature_source: Literal["request", "redis"]
    horizon_minutes: int
    feature_close_time: int | None = Field(
        default=None, description="Close time (UTC ms) of the candle the features describe."
    )
    shadow: ShadowPrediction | None = None


class ModelStatus(BaseModel):
    role: str
    model_name: str
    model_type: str
    model_version: str
    loaded: bool
    artifact_path: str | None = None


class HealthResponse(BaseModel):
    status: str
    ready: bool
    redis_connected: bool
    router_mode: str
    models: list[ModelStatus]
