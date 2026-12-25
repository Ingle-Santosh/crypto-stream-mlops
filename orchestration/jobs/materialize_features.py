from pathlib import Path
from typing import Any

from common.config import get_settings
from common.logging import configure_logging
from data_lake.src.gold_features import run_gold_features
from data_lake.src.silver_transform import run_silver_transform
from feature_store.src.feature_views import OnlineFeatureStore
from feature_store.src.materialize import materialize_symbol_features

logger = configure_logging("orchestration.materialize")


def run_materialization(
    symbol: str | None = None,
    bronze_dir: Path | None = None,
    silver_dir: Path | None = None,
    gold_dir: Path | None = None,
    online_store: OnlineFeatureStore | None = None,
    push_to_redis: bool = True,
) -> dict[str, Any]:
    """Run Bronze -> Silver -> Gold -> Redis materialization pipeline."""
    settings = get_settings()
    sym = (symbol or settings.primary_symbol).upper()

    logger.info("materialization_job_started", symbol=sym)
    silver_df = run_silver_transform(
        symbol=sym,
        bronze_dir=bronze_dir,
        silver_dir=silver_dir,
    )
    gold_path = run_gold_features(
        symbol=sym,
        silver_dir=silver_dir,
        gold_dir=gold_dir,
    )

    materialized_steps = 0
    if push_to_redis:
        try:
            materialized_steps = materialize_symbol_features(
                symbol=sym,
                gold_dir=gold_dir,
                online_store=online_store,
            )
        except Exception as exc:
            logger.warning("redis_materialization_skipped", symbol=sym, error=str(exc))

    result = {
        "symbol": sym,
        "silver_rows": len(silver_df),
        "gold_path": str(gold_path),
        "materialized_steps": materialized_steps,
    }
    logger.info("materialization_job_complete", **result)
    return result


if __name__ == "__main__":
    run_materialization()
