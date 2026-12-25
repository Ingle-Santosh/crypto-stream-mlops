import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from common.config import get_settings
from common.logging import configure_logging
from streaming.src.features.pipeline import FEATURE_COLUMNS, compute_kline_features

logger = configure_logging("data_lake.gold")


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


def build_gold_dataset(
    silver_df: pd.DataFrame,
    horizon_minutes: int = 5,
    drop_imputed_targets: bool = True,
) -> pd.DataFrame:
    """Compute causal Gold feature table + forward-looking labels with zero feature leakage."""
    if silver_df.empty:
        return pd.DataFrame()

    sorted_silver = silver_df.sort_values("open_time", ascending=True).reset_index(drop=True)
    gold = compute_kline_features(sorted_silver)

    if "is_imputed" in sorted_silver.columns:
        gold["is_imputed"] = sorted_silver["is_imputed"].astype("bool")
    else:
        gold["is_imputed"] = False

    # Forward-looking target strictly from t -> t + horizon
    future_close = gold["close_price"].shift(-horizon_minutes)
    gold["target_return"] = np.log(future_close / gold["close_price"])
    if drop_imputed_targets:
        # A label measured against a carried-forward price is not a real outcome
        future_imputed = gold["is_imputed"].shift(-horizon_minutes, fill_value=False)
        gold["target_return"] = gold["target_return"].mask(future_imputed)
    gold["target_up"] = (
        (gold["target_return"] > 0.0).astype("Int8").mask(gold["target_return"].isna())
    )

    # Drop warm-up rows only: the newest rows have no label yet but are needed for serving
    gold = gold.dropna(subset=FEATURE_COLUMNS).reset_index(drop=True)

    if drop_imputed_targets and "is_imputed" in gold.columns:
        # Exclude rows where current candle itself was imputed from training targets
        gold = gold.loc[~gold["is_imputed"]].reset_index(drop=True)

    gold["event_timestamp"] = pd.to_datetime(gold["close_time"], unit="ms", utc=True)
    return gold


def run_gold_features(
    symbol: str | None = None,
    silver_dir: Path | None = None,
    gold_dir: Path | None = None,
    horizon_minutes: int | None = None,
) -> Path:
    """Read Silver partitions, build Gold feature dataset, and write atomically."""
    settings = get_settings()
    sym = (symbol or settings.primary_symbol).upper()
    horizon = horizon_minutes or settings.prediction_horizon_minutes

    src_dir = (silver_dir or settings.silver_dir) / sym.lower()
    dst_file = (gold_dir or settings.gold_dir) / sym.lower() / "features.parquet"

    parquet_files = sorted(src_dir.glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No Silver parquet partitions found in {src_dir}")

    silver_df = pd.concat([pd.read_parquet(p) for p in parquet_files], ignore_index=True)
    gold_df = build_gold_dataset(silver_df, horizon_minutes=horizon)
    _atomic_write_parquet(gold_df, dst_file)

    logger.info(
        "gold_features_complete",
        symbol=sym,
        horizon_minutes=horizon,
        rows=len(gold_df),
        features=len(FEATURE_COLUMNS),
        positive_rate=round(float(gold_df["target_up"].mean()), 4) if len(gold_df) else 0.0,
        output=str(dst_file),
    )
    return dst_file


if __name__ == "__main__":
    run_gold_features()
