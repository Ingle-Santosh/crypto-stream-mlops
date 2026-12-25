import random
import threading
import time
from typing import Literal

from prometheus_client import Counter, Gauge, Histogram

from common.config import get_settings
from common.logging import configure_logging
from inference.src.models.bundle import bundle_version
from inference.src.models.pytorch_model import PyTorchSequencePredictor
from inference.src.models.xgboost_model import XGBoostPredictor
from inference.src.schemas.prediction import ModelStatus, PredictResponse, ShadowPrediction

logger = configure_logging("inference.router")

INFERENCE_REQUESTS = Counter(
    "csm_inference_requests_total",
    "Total prediction requests served",
    ["symbol", "model_type", "signal", "route_mode"],
)
INFERENCE_LATENCY = Histogram(
    "csm_inference_latency_seconds",
    "Prediction latency in seconds",
    ["model_type"],
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
)
SHADOW_DISAGREEMENTS = Counter(
    "csm_shadow_signal_disagreements_total",
    "Count of shadow predictions whose signal disagreed with champion",
    ["symbol"],
)
SHADOW_FAILURES = Counter(
    "csm_shadow_failures_total",
    "Shadow predictions that could not be computed",
    ["symbol"],
)
LAST_PREDICTION_PROB = Gauge(
    "csm_last_prediction_probability_up",
    "Most recent predicted probability of upward price move",
    ["symbol", "model_type"],
)


def prob_to_signal(
    prob: float,
    long_threshold: float = 0.52,
    short_threshold: float = 0.48,
) -> Literal["LONG", "SHORT", "HOLD"]:
    if prob >= long_threshold:
        return "LONG"
    if prob <= short_threshold:
        return "SHORT"
    return "HOLD"


class ModelRouter:
    """Routes prediction traffic between Champion (XGBoost) and Challenger (PyTorch GRU)."""

    def __init__(
        self,
        champion: XGBoostPredictor | None = None,
        challenger: PyTorchSequencePredictor | None = None,
        mode: str | None = None,
        ab_challenger_weight: float | None = None,
    ):
        settings = get_settings()
        self.champion = champion or XGBoostPredictor()
        self.challenger = challenger or PyTorchSequencePredictor()
        self.mode = mode or settings.router_mode
        self.ab_challenger_weight = (
            ab_challenger_weight
            if ab_challenger_weight is not None
            else settings.ab_challenger_weight
        )
        self._reload_lock = threading.Lock()

    def reload_if_changed(self) -> None:
        """Swap in newly installed bundles. A bundle that fails to load leaves the old one serving."""
        if not self._reload_lock.acquire(blocking=False):
            return  # another request is already reloading
        try:
            for role in ("champion", "challenger"):
                current = getattr(self, role)
                on_disk = bundle_version(current.model_dir)
                if on_disk is None or on_disk == current.bundle_version:
                    continue
                try:
                    replacement = type(current)(model_dir=current.model_dir)
                except Exception as exc:
                    current.bundle_version = on_disk  # do not retry the same broken bundle
                    logger.error("model_reload_failed", role=role, error=str(exc))
                    continue
                if replacement.is_loaded:
                    setattr(self, role, replacement)
                    logger.info("model_reloaded", role=role, version=replacement.model_version)
        finally:
            self._reload_lock.release()

    @property
    def is_ready(self) -> bool:
        return self.champion.is_loaded or self.challenger.is_loaded

    @property
    def symbols(self) -> set[str]:
        """Symbols the loaded models were trained on."""
        loaded = [m for m in (self.champion, self.challenger) if m.is_loaded]
        return {m.metadata["symbol"].upper() for m in loaded if m.metadata.get("symbol")}

    @property
    def required_features(self) -> list[str]:
        loaded = [m for m in (self.champion, self.challenger) if m.is_loaded]
        return list(dict.fromkeys(col for m in loaded for col in m.feature_columns))

    def statuses(self) -> list[ModelStatus]:
        return [
            ModelStatus(
                role="champion",
                model_name=self.champion.model_name,
                model_type=self.champion.model_type,
                model_version=self.champion.model_version,
                loaded=self.champion.is_loaded,
                artifact_path=str(self.champion.model_dir / "model.json"),
            ),
            ModelStatus(
                role="challenger",
                model_name=self.challenger.model_name,
                model_type=self.challenger.model_type,
                model_version=self.challenger.model_version,
                loaded=self.challenger.is_loaded,
                artifact_path=str(self.challenger.model_dir / "model.pt"),
            ),
        ]

    def _horizon(self, role: str) -> int:
        metadata = getattr(self, role).metadata
        return int(metadata.get("horizon_minutes", get_settings().prediction_horizon_minutes))

    def _run_model(
        self,
        role: Literal["champion", "challenger"],
        features: dict[str, float],
        sequence: list[dict[str, float]] | None,
    ) -> tuple[str, str, str, float, float]:
        t0 = time.perf_counter()
        if role == "champion":
            prob = self.champion.predict_proba(features)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            INFERENCE_LATENCY.labels(model_type=self.champion.model_type).observe(
                elapsed_ms / 1000.0
            )
            return (
                self.champion.model_name,
                self.champion.model_type,
                self.champion.model_version,
                prob,
                elapsed_ms,
            )

        prob = self.challenger.predict_proba(features, sequence=sequence)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        INFERENCE_LATENCY.labels(model_type=self.challenger.model_type).observe(elapsed_ms / 1000.0)
        return (
            self.challenger.model_name,
            self.challenger.model_type,
            self.challenger.model_version,
            prob,
            elapsed_ms,
        )

    def predict(
        self,
        symbol: str,
        features: dict[str, float],
        sequence: list[dict[str, float]] | None = None,
        feature_source: Literal["request", "redis"] = "request",
        route_override: str | None = None,
    ) -> PredictResponse:
        if not self.is_ready:
            raise RuntimeError("No models are loaded for inference")

        mode = route_override or self.mode
        sym = symbol.upper()

        # Select primary role with graceful fallback if one model isn't loaded
        if mode == "challenger":
            primary_role: Literal["champion", "challenger"] = (
                "challenger" if self.challenger.is_loaded else "champion"
            )
        elif mode == "ab_split":
            choose_challenger = (
                self.challenger.gate_passed
                and self.challenger.can_predict(sequence)
                and random.random() < self.ab_challenger_weight
            )
            primary_role = (
                "challenger"
                if choose_challenger
                else ("champion" if self.champion.is_loaded else "challenger")
            )
        else:
            primary_role = "champion" if self.champion.is_loaded else "challenger"

        m_name, m_type, m_ver, prob, latency_ms = self._run_model(primary_role, features, sequence)
        signal = prob_to_signal(prob)
        confidence = round(abs(prob - 0.5) * 2.0, 6)

        INFERENCE_REQUESTS.labels(
            symbol=sym, model_type=m_type, signal=signal, route_mode=mode
        ).inc()
        LAST_PREDICTION_PROB.labels(symbol=sym, model_type=m_type).set(prob)

        shadow_result: ShadowPrediction | None = None
        if mode == "shadow" and self.champion.is_loaded and self.challenger.is_loaded:
            shadow_role: Literal["champion", "challenger"] = (
                "challenger" if primary_role == "champion" else "champion"
            )
            try:
                s_name, s_type, s_ver, s_prob, s_ms = self._run_model(
                    shadow_role, features, sequence
                )
                s_signal = prob_to_signal(s_prob)
                agrees = s_signal == signal
                if not agrees:
                    SHADOW_DISAGREEMENTS.labels(symbol=sym).inc()
                LAST_PREDICTION_PROB.labels(symbol=sym, model_type=s_type).set(s_prob)
                shadow_result = ShadowPrediction(
                    model_name=s_name,
                    model_type=s_type,
                    model_version=s_ver,
                    probability_up=round(s_prob, 6),
                    signal=s_signal,
                    latency_ms=round(s_ms, 3),
                    horizon_minutes=self._horizon(shadow_role),
                    agrees_with_primary=agrees,
                )
            except Exception as exc:
                SHADOW_FAILURES.labels(symbol=sym).inc()
                logger.warning("shadow_inference_failed", error=str(exc))

        return PredictResponse(
            symbol=sym,
            model_name=m_name,
            model_type=m_type,
            model_version=m_ver,
            route_mode=mode,
            probability_up=round(prob, 6),
            signal=signal,
            confidence=confidence,
            latency_ms=round(latency_ms, 3),
            feature_source=feature_source,
            horizon_minutes=self._horizon(primary_role),
            feature_close_time=features.get("close_time"),
            shadow=shadow_result,
        )
