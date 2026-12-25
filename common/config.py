from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized application settings loaded from environment / .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Project
    project_name: str = "crypto-stream-mlops"
    environment: str = "local"
    log_level: str = "INFO"
    log_json: bool = False

    # Market Data & Redpanda
    symbols: str = "BTCUSDT"
    kline_interval: str = "1m"
    binance_ws_base_url: str = "wss://stream.binance.com:9443/ws"
    binance_rest_kline_url: str = "https://api.binance.com/api/v3/klines"
    kafka_bootstrap_servers: str = "localhost:19092"
    kafka_raw_kline_topic: str = "market.raw.kline.1m"
    kafka_feature_topic: str = "market.features.kline.1m"
    kafka_dlq_topic: str = "market.dlq.kline.1m"
    bronze_consumer_group: str = "bronze-writer-group"
    streaming_consumer_group: str = "streaming-feature-group"
    bronze_batch_size: int = Field(default=50, ge=1)
    bronze_flush_interval_seconds: float = Field(default=60.0, gt=0)

    # Data Lake & Backfill
    data_lake_root: Path = Path("data_lake")
    metadata_db_path: Path = Path("data_lake/metadata.duckdb")
    backfill_lookback_days: int = Field(default=90, ge=1)
    backfill_max_limit: int = Field(default=1000, ge=1, le=1000)

    # Feature Store / Redis
    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_db: int = 0
    redis_password: SecretStr | None = None
    feature_ttl_seconds: int = 3600

    # MLflow & Training
    mlflow_tracking_uri: str = "sqlite:///mlruns/mlflow.db"
    mlflow_experiment_name: str = "crypto-stream-mlops"
    prediction_horizon_minutes: int = Field(default=5, ge=1)
    sequence_length: int = Field(default=30, ge=5)

    # Unset: an unprofitable backtest is reported but does not block promotion
    promotion_min_backtest_return: float | None = None

    # Inference Router
    inference_port: int = 8000
    # When set, /predict requires it in the X-API-Key header
    api_key: SecretStr | None = None
    # A closed 1m candle is up to 60s old when the next one arrives; allow two missed candles
    max_feature_age_seconds: float = Field(default=180.0, gt=0)
    router_mode: Literal["champion", "challenger", "ab_split", "shadow"] = "shadow"
    ab_challenger_weight: float = Field(default=0.1, ge=0.0, le=1.0)
    champion_model_name: str = "crypto-btc-xgboost"
    challenger_model_name: str = "crypto-btc-pytorch"

    # Scheduler
    schedule_refresh_minutes: float = Field(default=60.0, gt=0)
    schedule_evaluate_minutes: float = Field(default=60.0, gt=0)
    schedule_drift_check_hours: float = Field(default=24.0, gt=0)

    # Monitoring & Drift
    exporter_port: int = 9108
    drift_psi_threshold: float = 0.25
    drift_ks_alpha: float = 0.01

    @property
    def symbol_list(self) -> list[str]:
        return [s.strip().upper() for s in self.symbols.split(",") if s.strip()]

    @property
    def primary_symbol(self) -> str:
        return self.symbol_list[0] if self.symbol_list else "BTCUSDT"

    @property
    def bronze_dir(self) -> Path:
        return self.data_lake_root / "bronze"

    @property
    def silver_dir(self) -> Path:
        return self.data_lake_root / "silver"

    @property
    def gold_dir(self) -> Path:
        return self.data_lake_root / "gold"

    @property
    def models_dir(self) -> Path:
        return Path("models")

    @property
    def reports_dir(self) -> Path:
        return Path("reports")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
