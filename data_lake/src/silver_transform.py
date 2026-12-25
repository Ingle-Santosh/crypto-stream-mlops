import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from common.config import get_settings
from common.intervals import interval_to_ms
from common.logging import configure_logging
from streaming.src.parquet_writer import BRONZE_COLUMNS

logger = configure_logging("data_lake.silver")

SILVER_COLUMNS = [*BRONZE_COLUMNS, "is_imputed"]


def _atomic_write_parquet(df: pd.DataFrame, file_path: Path) -> None:
    file_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{file_path.stem}_",
        suffix=".parquet.tmp",
        dir=str(file_path.parent),
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        df.to_parquet(tmp_path, index=False)
        os.replace(tmp_path, file_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def clean_bronze_to_silver(
    df: pd.DataFrame,
    symbol: str,
    interval: str = "1m",
    fill_gaps: bool = True,
) -> pd.DataFrame:
    """Validate OHLCV invariants, deduplicate, sort, and optionally align to a continuous grid."""
    if df.empty:
        return pd.DataFrame(columns=SILVER_COLUMNS)

    work = df.copy()
    work["symbol"] = symbol.upper()
    work["open_time"] = work["open_time"].astype("int64")
    work["close_time"] = work["close_time"].astype("int64")

    for col in ("open_price", "high_price", "low_price", "close_price", "volume"):
        work[col] = pd.to_numeric(work[col], errors="coerce").astype("float64")
    work["trade_count"] = (
        pd.to_numeric(work["trade_count"], errors="coerce").fillna(0).astype("int64")
    )
    work["is_closed"] = work["is_closed"].astype("bool")

    # Enforce strict OHLCV integrity
    valid_mask = (
        work["is_closed"]
        & (work["open_time"] > 0)
        & (work["close_time"] > work["open_time"])
        & (work["open_price"] > 0)
        & (work["high_price"] > 0)
        & (work["low_price"] > 0)
        & (work["close_price"] > 0)
        & (work["volume"] >= 0)
        & (work["high_price"] >= np.maximum(work["open_price"], work["close_price"]))
        & (work["low_price"] <= np.minimum(work["open_price"], work["close_price"]))
        & (work["high_price"] >= work["low_price"])
    )
    dropped = int((~valid_mask).sum())
    if dropped > 0:
        logger.warning("silver_dropped_invalid_rows", symbol=symbol, dropped_rows=dropped)

    work = (
        work.loc[valid_mask, BRONZE_COLUMNS]
        .drop_duplicates(subset=["open_time"], keep="last")
        .sort_values("open_time", ascending=True)
        .reset_index(drop=True)
    )
    if work.empty:
        return pd.DataFrame(columns=SILVER_COLUMNS)

    work["is_imputed"] = False

    if fill_gaps and len(work) >= 2:
        step_ms = interval_to_ms(interval)
        min_ts = int(work["open_time"].iloc[0])
        max_ts = int(work["open_time"].iloc[-1])
        expected_grid = np.arange(min_ts, max_ts + 1, step_ms, dtype="int64")

        if len(expected_grid) != len(work):
            reindexed = work.set_index("open_time").reindex(expected_grid)
            reindexed.index.name = "open_time"
            imputed_mask = reindexed["close_price"].isna()

            reindexed["symbol"] = symbol.upper()
            reindexed["close_price"] = reindexed["close_price"].ffill()
            # Flat carry-forward candle for missing intervals (zero volume, explicitly flagged)
            for col in ("open_price", "high_price", "low_price"):
                reindexed[col] = reindexed[col].fillna(reindexed["close_price"])
            reindexed["volume"] = reindexed["volume"].fillna(0.0)
            reindexed["trade_count"] = reindexed["trade_count"].fillna(0).astype("int64")
            reindexed["is_closed"] = True
            reindexed["close_time"] = (
                reindexed["close_time"]
                .fillna(pd.Series(expected_grid + step_ms - 1, index=expected_grid))
                .astype("int64")
            )
            reindexed["is_imputed"] = imputed_mask.astype("bool")
            work = reindexed.reset_index()[SILVER_COLUMNS]

            logger.info(
                "silver_imputed_missing_candles",
                symbol=symbol,
                imputed_count=int(imputed_mask.sum()),
            )

    return work[SILVER_COLUMNS]


def run_silver_transform(
    symbol: str | None = None,
    bronze_dir: Path | None = None,
    silver_dir: Path | None = None,
    interval: str | None = None,
) -> pd.DataFrame:
    """Transform Bronze daily partitions into validated, continuous Silver partitions."""
    settings = get_settings()
    sym = (symbol or settings.primary_symbol).upper()
    iv = interval or settings.kline_interval

    src_dir = (bronze_dir or settings.bronze_dir) / sym.lower()
    dst_dir = (silver_dir or settings.silver_dir) / sym.lower()
    dst_dir.mkdir(parents=True, exist_ok=True)

    parquet_files = sorted(src_dir.glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No Bronze parquet partitions found in {src_dir}")

    bronze_df = pd.concat([pd.read_parquet(p) for p in parquet_files], ignore_index=True)
    silver_df = clean_bronze_to_silver(bronze_df, symbol=sym, interval=iv, fill_gaps=True)

    silver_df_dates = pd.to_datetime(silver_df["open_time"], unit="ms", utc=True).dt.strftime(
        "%Y-%m-%d"
    )
    partitions_written = 0
    for date_str, group in silver_df.groupby(silver_df_dates, sort=True):
        _atomic_write_parquet(group.reset_index(drop=True), dst_dir / f"{date_str}.parquet")
        partitions_written += 1

    logger.info(
        "silver_transform_complete",
        symbol=sym,
        input_rows=len(bronze_df),
        output_rows=len(silver_df),
        imputed_rows=int(silver_df["is_imputed"].sum()),
        partitions_written=partitions_written,
    )
    return silver_df


if __name__ == "__main__":
    run_silver_transform()
