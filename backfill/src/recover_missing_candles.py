from datetime import datetime, timezone
from pathlib import Path
import time

from backfill.src.gap_detector import GapRange, detect_all_gaps
from backfill.src.historical_loader import fetch_klines, raw_klines_to_bronze_rows
from backfill.src.init_metadata import initialize_metadata
from backfill.src.metadata import MetadataStore
from common.config import get_settings
from common.logging import configure_logging
from streaming.src.parquet_writer import ParquetWriter

logger = configure_logging("backfill.recovery")


def recover_gap_range(
    gap: GapRange,
    writer: ParquetWriter,
    metadata: MetadataStore,
    interval: str,
    max_limit: int = 1000,
    rate_limit_sleep: float = 0.15,
) -> int:
    """Recover a specific [start_ms, end_ms] range of closed candles."""
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    effective_end_ms = min(gap.end_ms, now_ms - 1)
    cursor = gap.start_ms
    recovered = 0

    while cursor <= effective_end_ms:
        klines = fetch_klines(
            symbol=gap.symbol,
            interval=interval,
            start_time_ms=cursor,
            end_time_ms=effective_end_ms,
            limit=max_limit,
        )
        if not klines:
            break

        rows = raw_klines_to_bronze_rows(klines, symbol=gap.symbol, now_ms=now_ms)
        if not rows:
            break

        writer.append_batch(rows)
        latest_close_time = max(r["close_time"] for r in rows)
        metadata.upsert_latest_timestamp(
            symbol=gap.symbol,
            interval=interval,
            latest_timestamp=latest_close_time,
            monotonic=True,
        )

        recovered += len(rows)
        cursor = latest_close_time + 1

        logger.info(
            "recovery_batch_written",
            kind=gap.kind,
            symbol=gap.symbol,
            batch_rows=len(rows),
            total_recovered=recovered,
        )

        if cursor <= effective_end_ms:
            time.sleep(rate_limit_sleep)

    return recovered


def recover_missing_candles(
    symbol: str | None = None,
    interval: str | None = None,
    bronze_dir: Path | None = None,
    include_tail: bool = True,
    metadata: MetadataStore | None = None,
) -> int:
    """Detect and recover both internal Bronze partition gaps and tail lag."""
    settings = get_settings()
    sym = (symbol or settings.primary_symbol).upper()
    iv = interval or settings.kline_interval

    metadata = metadata or MetadataStore()
    writer = ParquetWriter(base_path=bronze_dir) if bronze_dir else ParquetWriter()

    if metadata.get_latest_timestamp(sym, iv) is None:
        # Watermark lost but Bronze intact: rebuild it. No Bronze at all: nothing to recover from.
        if initialize_metadata(symbol=sym, bronze_dir=bronze_dir, metadata=metadata) is None:
            raise RuntimeError(
                f"No Bronze data for {sym}. Run `python main.py bootstrap` to load history first."
            )

    gaps = detect_all_gaps(
        symbol=sym,
        interval=iv,
        bronze_dir=bronze_dir,
        metadata=metadata,
    )
    if not include_tail:
        gaps = [g for g in gaps if g.kind == "internal"]

    if not gaps:
        logger.info("no_gaps_to_recover", symbol=sym, interval=iv)
        return 0

    total_recovered = 0
    for gap in gaps:
        total_recovered += recover_gap_range(
            gap=gap,
            writer=writer,
            metadata=metadata,
            interval=iv,
            max_limit=settings.backfill_max_limit,
        )

    logger.info("recovery_complete", symbol=sym, total_recovered=total_recovered)
    return total_recovered


if __name__ == "__main__":
    recover_missing_candles()
