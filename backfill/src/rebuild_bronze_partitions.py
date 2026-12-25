from pathlib import Path

import pandas as pd

from common.config import get_settings
from common.logging import configure_logging
from streaming.src.parquet_writer import ParquetWriter

logger = configure_logging("backfill.rebuild")


def rebuild(
    source_file: str | Path | None = None, target_dir: str | Path | None = None
) -> list[str]:
    """Normalize a legacy raw Binance Parquet dump into daily Bronze partitions."""
    settings = get_settings()
    src = Path(source_file) if source_file else settings.bronze_dir / "btcusdt_90_days.parquet"
    df = pd.read_parquet(src)

    normalized = pd.DataFrame(
        {
            "symbol": df["symbol"].astype(str).str.upper(),
            "open_time": df["open_time"].astype("int64"),
            "close_time": df["close_time"].astype("int64"),
            "open_price": df["open"].astype("float64"),
            "high_price": df["high"].astype("float64"),
            "low_price": df["low"].astype("float64"),
            "close_price": df["close"].astype("float64"),
            "volume": df["volume"].astype("float64"),
            "trade_count": df["trade_count"].astype("int64"),
            "is_closed": True,
        }
    )

    writer = ParquetWriter(base_path=target_dir) if target_dir else ParquetWriter()
    written = writer.append_batch(normalized.to_dict(orient="records"))
    logger.info("bronze_rebuild_complete", source=str(src), partitions_written=len(written))
    return written


if __name__ == "__main__":
    rebuild()
