from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from backfill.src.metadata import MetadataStore
from common.config import get_settings
from common.logging import configure_logging

logger = configure_logging("backfill.gap_detector")

INTERVAL_MS_MAP = {
    "1m": 60_000,
    "3m": 180_000,
    "5m": 300_000,
    "15m": 900_000,
    "1h": 3_600_000,
}


@dataclass(frozen=True)
class GapRange:
    symbol: str
    start_ms: int
    end_ms: int
    missing_candles: int
    kind: str  # "internal" or "tail"


def interval_to_ms(interval: str) -> int:
    if interval not in INTERVAL_MS_MAP:
        raise ValueError(f"Unsupported interval: {interval}")
    return INTERVAL_MS_MAP[interval]


def find_internal_gaps(
    symbol: str | None = None,
    interval: str | None = None,
    bronze_dir: Path | None = None,
) -> list[GapRange]:
    """Scan all Bronze Parquet partitions for missing internal candle timestamps."""
    settings = get_settings()
    sym = (symbol or settings.primary_symbol).upper()
    iv = interval or settings.kline_interval
    step_ms = interval_to_ms(iv)

    symbol_dir = (bronze_dir or settings.bronze_dir) / sym.lower()
    if not symbol_dir.exists():
        return []

    parquet_files = sorted(symbol_dir.glob("*.parquet"))
    if not parquet_files:
        return []

    open_times: list[int] = []
    for path in parquet_files:
        df = pd.read_parquet(path, columns=["open_time"])
        if not df.empty:
            open_times.extend(df["open_time"].astype("int64").tolist())

    if len(open_times) < 2:
        return []

    ts = sorted(set(open_times))
    gaps: list[GapRange] = []

    for i in range(len(ts) - 1):
        delta = ts[i + 1] - ts[i]
        if delta > step_ms:
            missing = (delta // step_ms) - 1
            if missing > 0:
                gaps.append(
                    GapRange(
                        symbol=sym,
                        start_ms=ts[i] + step_ms,
                        end_ms=ts[i + 1] - 1,
                        missing_candles=int(missing),
                        kind="internal",
                    )
                )

    return gaps


def detect_tail_gap(
    symbol: str | None = None,
    interval: str | None = None,
    metadata: MetadataStore | None = None,
    now_dt: datetime | None = None,
) -> GapRange | None:
    """Detect missing candles between the latest stored watermark and current UTC time."""
    settings = get_settings()
    sym = (symbol or settings.primary_symbol).upper()
    iv = interval or settings.kline_interval
    step_ms = interval_to_ms(iv)

    store = metadata or MetadataStore(read_only=True)
    latest_timestamp = store.get_latest_timestamp(sym, iv)
    if latest_timestamp is None:
        logger.warning("no_metadata_found", symbol=sym, interval=iv)
        return None

    current_dt = now_dt or datetime.now(timezone.utc)
    # Last completed candle close boundary
    completed_boundary_ms = (int(current_dt.timestamp() * 1000) // step_ms) * step_ms - 1
    if completed_boundary_ms <= latest_timestamp:
        return None

    missing = (completed_boundary_ms - latest_timestamp) // step_ms
    if missing < 1:
        return None

    return GapRange(
        symbol=sym,
        start_ms=latest_timestamp + 1,
        end_ms=completed_boundary_ms,
        missing_candles=int(missing),
        kind="tail",
    )


def detect_all_gaps(
    symbol: str | None = None,
    interval: str | None = None,
    bronze_dir: Path | None = None,
    metadata: MetadataStore | None = None,
) -> list[GapRange]:
    """Return both internal partition gaps and tail lag gaps."""
    internal_gaps = find_internal_gaps(symbol=symbol, interval=interval, bronze_dir=bronze_dir)
    tail_gap = detect_tail_gap(symbol=symbol, interval=interval, metadata=metadata)
    all_gaps = list(internal_gaps)
    if tail_gap is not None:
        all_gaps.append(tail_gap)

    total_missing = sum(g.missing_candles for g in all_gaps)
    logger.info(
        "gap_scan_complete",
        symbol=(symbol or get_settings().primary_symbol).upper(),
        internal_gap_count=len(internal_gaps),
        has_tail_gap=tail_gap is not None,
        total_missing_candles=total_missing,
    )
    return all_gaps


def detect_gap() -> int:
    """Backwards-compatible helper returning total missing candle count."""
    gaps = detect_all_gaps()
    return sum(g.missing_candles for g in gaps)


if __name__ == "__main__":
    gaps = detect_all_gaps()
    for g in gaps:
        start_iso = datetime.fromtimestamp(g.start_ms / 1000, tz=timezone.utc).isoformat()
        end_iso = datetime.fromtimestamp(g.end_ms / 1000, tz=timezone.utc).isoformat()
        logger.info(
            "detected_gap",
            kind=g.kind,
            symbol=g.symbol,
            start_utc=start_iso,
            end_utc=end_iso,
            missing_candles=g.missing_candles,
        )
