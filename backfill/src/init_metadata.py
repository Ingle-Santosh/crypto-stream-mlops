from pathlib import Path

import pandas as pd

from backfill.src.metadata import MetadataStore
from common.config import get_settings
from common.logging import configure_logging

logger = configure_logging("backfill.init_metadata")


def initialize_metadata(symbol: str | None = None) -> int | None:
    """Initialize ingestion_state watermark from existing Bronze Parquet partitions."""
    settings = get_settings()
    sym = (symbol or settings.primary_symbol).upper()
    symbol_dir = settings.bronze_dir / sym.lower()

    parquet_files = sorted(symbol_dir.glob("*.parquet"))
    if parquet_files:
        max_close = max(
            int(pd.read_parquet(p, columns=["close_time"])["close_time"].max())
            for p in parquet_files
        )
    else:
        legacy_file = Path(settings.bronze_dir) / f"{sym.lower()}_90_days.parquet"
        if not legacy_file.exists():
            logger.warning("no_bronze_data_found", symbol=sym)
            return None
        df = pd.read_parquet(legacy_file, columns=["close_time"])
        max_close = int(df["close_time"].max())

    metadata = MetadataStore()
    updated = metadata.upsert_latest_timestamp(
        symbol=sym,
        interval=settings.kline_interval,
        latest_timestamp=max_close,
        monotonic=True,
    )
    logger.info("metadata_initialized", symbol=sym, latest_timestamp=updated)
    return updated


if __name__ == "__main__":
    initialize_metadata()
