from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

from common.config import get_settings


@dataclass(frozen=True)
class ParquetFeatureSource:
    """Offline Parquet source pointing to Gold feature tables."""

    name: str
    root_dir: Path
    timestamp_field: str = "event_timestamp"
    description: str = ""

    def path_for_symbol(self, symbol: str) -> Path:
        return self.root_dir / symbol.lower() / "features.parquet"

    def load_historical_features(
        self,
        symbol: str,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
    ) -> pd.DataFrame:
        path = self.path_for_symbol(symbol)
        if not path.exists():
            raise FileNotFoundError(f"Offline Gold features not found at {path}")

        df = pd.read_parquet(path)
        if self.timestamp_field in df.columns:
            ts = pd.to_datetime(df[self.timestamp_field], utc=True)
            if start_time is not None:
                df = df.loc[ts >= pd.Timestamp(start_time).tz_convert("UTC")]
            if end_time is not None:
                ts_filtered = pd.to_datetime(df[self.timestamp_field], utc=True)
                df = df.loc[ts_filtered <= pd.Timestamp(end_time).tz_convert("UTC")]
        return df.sort_values("open_time", ascending=True).reset_index(drop=True)

    def load_training_features(self, symbol: str) -> pd.DataFrame:
        """Historical features restricted to rows whose forward label is known."""
        df = self.load_historical_features(symbol).dropna(subset=["target_return"])
        return df.astype({"target_up": "int8"}).reset_index(drop=True)


def get_gold_kline_source(gold_dir: Path | None = None) -> ParquetFeatureSource:
    return ParquetFeatureSource(
        name="gold_kline_1m_source",
        root_dir=gold_dir or get_settings().gold_dir,
        timestamp_field="event_timestamp",
        description="Gold 1-minute OHLCV technical & microstructure proxy features",
    )
