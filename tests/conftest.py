from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def sample_klines_factory():
    """Generate deterministic valid synthetic 1-minute kline rows."""

    def _make(
        n: int = 120,
        symbol: str = "BTCUSDT",
        start_dt: datetime | None = None,
        base_price: float = 65000.0,
        skip_indices: set[int] | None = None,
    ) -> list[dict]:
        rng = np.random.default_rng(42)
        start = start_dt or datetime(2026, 5, 1, 0, 0, tzinfo=timezone.utc)
        skip = skip_indices or set()
        rows: list[dict] = []
        price = base_price

        for i in range(n):
            if i in skip:
                continue
            open_dt = start + timedelta(minutes=i)
            open_ms = int(open_dt.timestamp() * 1000)
            close_ms = open_ms + 59_999

            ret = float(rng.normal(0.0, 0.0015))
            open_p = price
            close_p = max(100.0, open_p * (1.0 + ret))
            high_p = max(open_p, close_p) * (1.0 + abs(float(rng.normal(0.0, 0.0007))))
            low_p = min(open_p, close_p) * (1.0 - abs(float(rng.normal(0.0, 0.0007))))
            vol = float(rng.uniform(5.0, 120.0))
            trades = int(rng.integers(50, 1500))
            price = close_p

            rows.append(
                {
                    "symbol": symbol,
                    "open_time": open_ms,
                    "close_time": close_ms,
                    "open_price": round(open_p, 2),
                    "high_price": round(high_p, 2),
                    "low_price": round(low_p, 2),
                    "close_price": round(close_p, 2),
                    "volume": round(vol, 4),
                    "trade_count": trades,
                    "is_closed": True,
                }
            )
        return rows

    return _make


@pytest.fixture
def sample_klines_df(sample_klines_factory) -> pd.DataFrame:
    return pd.DataFrame(sample_klines_factory(n=300))


@pytest.fixture
def tmp_data_lake(tmp_path: Path) -> Path:
    for layer in ("bronze", "silver", "gold"):
        (tmp_path / layer).mkdir(parents=True, exist_ok=True)
    return tmp_path
