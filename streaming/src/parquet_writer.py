import os
import tempfile
import time
from pathlib import Path

from filelock import FileLock
import pandas as pd

from common.config import get_settings

BRONZE_COLUMNS = [
    "symbol",
    "open_time",
    "close_time",
    "open_price",
    "high_price",
    "low_price",
    "close_price",
    "volume",
    "trade_count",
    "is_closed",
]


LOCK_TIMEOUT_SECONDS = 60


def _replace_with_retry(src: Path, dst: Path, attempts: int = 10) -> None:
    """os.replace, retried because Windows refuses while a reader has the target open."""
    for attempt in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt + 1 == attempts:
                raise
            time.sleep(0.05 * (attempt + 1))


class ParquetWriter:
    """Atomic, deduplicated, UTC-date-partitioned Parquet writer for Bronze klines."""

    def __init__(self, base_path: str | Path | None = None):
        if base_path is None:
            self.base_path = get_settings().bronze_dir
            self._symbol_in_base = False
        else:
            self.base_path = Path(base_path)
            # Backwards-compatible: if caller explicitly passes a symbol leaf like ".../btcusdt"
            self._symbol_in_base = self.base_path.name.lower() != "bronze"

        self.base_path.mkdir(parents=True, exist_ok=True)

    def _target_dir(self, symbol: str) -> Path:
        target = self.base_path if self._symbol_in_base else self.base_path / symbol.lower()
        target.mkdir(parents=True, exist_ok=True)
        return target

    @staticmethod
    def _normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["symbol"] = out["symbol"].astype(str).str.upper()
        out["open_time"] = out["open_time"].astype("int64")
        out["close_time"] = out["close_time"].astype("int64")
        out["open_price"] = out["open_price"].astype("float64")
        out["high_price"] = out["high_price"].astype("float64")
        out["low_price"] = out["low_price"].astype("float64")
        out["close_price"] = out["close_price"].astype("float64")
        out["volume"] = out["volume"].astype("float64")
        out["trade_count"] = out["trade_count"].astype("int64")
        out["is_closed"] = out["is_closed"].astype("bool")
        return out[BRONZE_COLUMNS]

    @staticmethod
    def _atomic_write_parquet(df: pd.DataFrame, file_path: Path) -> None:
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{file_path.stem}_",
            suffix=".parquet.tmp",
            dir=str(file_path.parent),
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            df.to_parquet(tmp_path, index=False)
            _replace_with_retry(tmp_path, file_path)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

    def append_batch(self, rows: list[dict]) -> list[str]:
        """Partition rows by (symbol, UTC date), deduplicate on open_time, sort, and write atomically."""
        if not rows:
            return []

        df = self._normalize_dataframe(pd.DataFrame(rows))
        df["_partition_date"] = pd.to_datetime(
            df["open_time"], unit="ms", utc=True
        ).dt.strftime("%Y-%m-%d")

        written_files: list[str] = []

        for (symbol, date_partition), group in df.groupby(["symbol", "_partition_date"], sort=True):
            part_df = group.drop(columns=["_partition_date"])
            target_dir = self._target_dir(str(symbol))
            file_path = target_dir / f"{date_partition}.parquet"

            # Live writer and backfill both read-modify-write the same daily partition
            with FileLock(target_dir / ".write.lock", timeout=LOCK_TIMEOUT_SECONDS):
                if file_path.exists():
                    existing = pd.read_parquet(file_path)
                    combined = pd.concat([existing, part_df], ignore_index=True)
                else:
                    combined = part_df

                combined = (
                    self._normalize_dataframe(combined)
                    .drop_duplicates(subset=["symbol", "open_time"], keep="last")
                    .sort_values("open_time", ascending=True)
                    .reset_index(drop=True)
                )

                self._atomic_write_parquet(combined, file_path)
            written_files.append(str(file_path))

        return written_files
