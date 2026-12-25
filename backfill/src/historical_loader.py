from datetime import datetime, timedelta, timezone
import time

import requests

from backfill.src.metadata import MetadataStore
from common.config import get_settings
from common.logging import configure_logging
from streaming.src.parquet_writer import ParquetWriter

logger = configure_logging("backfill.historical_loader")


MAX_RETRY_WAIT_SECONDS = 120.0


class BinanceUnavailableError(RuntimeError):
    """Raised when candles could not be fetched, as opposed to there being none."""


def fetch_klines(
    symbol: str,
    interval: str,
    start_time_ms: int,
    end_time_ms: int,
    limit: int = 1000,
    max_retries: int = 5,
    base_url: str | None = None,
) -> list:
    """Fetch candles from Binance REST API with exponential backoff on transient errors."""
    url = base_url or get_settings().binance_rest_kline_url
    params = {
        "symbol": symbol.upper(),
        "interval": interval,
        "startTime": start_time_ms,
        "endTime": end_time_ms,
        "limit": limit,
    }

    for attempt in range(max_retries):
        try:
            response = requests.get(url, params=params, timeout=30)
            if response.status_code in (429, 418) or response.status_code >= 500:
                retry_after = response.headers.get("Retry-After", "")
                delay = float(retry_after) if retry_after.isdigit() else min(30.0, 2.0**attempt)
                if attempt + 1 >= max_retries or delay > MAX_RETRY_WAIT_SECONDS:
                    raise BinanceUnavailableError(
                        f"Binance returned {response.status_code} after {attempt + 1} attempt(s); "
                        f"retry in {delay:.0f}s"
                    )
                logger.warning(
                    "binance_rest_retry",
                    status_code=response.status_code,
                    attempt=attempt + 1,
                    delay_seconds=delay,
                )
                time.sleep(delay)
                continue
            response.raise_for_status()
            return response.json()
        except requests.RequestException as exc:
            if attempt + 1 >= max_retries:
                raise
            delay = min(30.0, (2**attempt) * 1.0)
            logger.warning(
                "binance_rest_exception_retry",
                error=str(exc),
                attempt=attempt + 1,
                delay_seconds=delay,
            )
            time.sleep(delay)

    raise BinanceUnavailableError("max_retries must be at least 1")


def raw_klines_to_bronze_rows(
    klines: list,
    symbol: str,
    now_ms: int | None = None,
) -> list[dict]:
    """Convert raw Binance REST kline arrays into normalized closed KlineSchema dicts."""
    cutoff = now_ms if now_ms is not None else int(datetime.now(timezone.utc).timestamp() * 1000)
    sym = symbol.upper()
    rows: list[dict] = []

    for candle in klines:
        open_time = int(candle[0])
        close_time = int(candle[6])
        # Exclude currently forming (unclosed) candles
        if close_time >= cutoff:
            continue
        rows.append(
            {
                "symbol": sym,
                "open_time": open_time,
                "close_time": close_time,
                "open_price": float(candle[1]),
                "high_price": float(candle[2]),
                "low_price": float(candle[3]),
                "close_price": float(candle[4]),
                "volume": float(candle[5]),
                "trade_count": int(candle[8]),
                "is_closed": True,
            }
        )
    return rows


def bootstrap_historical_data(
    symbol: str | None = None,
    lookback_days: int | None = None,
) -> int:
    settings = get_settings()
    sym = (symbol or settings.primary_symbol).upper()
    interval = settings.kline_interval
    days = lookback_days or settings.backfill_lookback_days

    end_dt = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    start_dt = end_dt - timedelta(days=days)
    end_ms = int(end_dt.timestamp() * 1000) - 1
    current_start_ms = int(start_dt.timestamp() * 1000)

    writer = ParquetWriter()
    metadata = MetadataStore()

    logger.info(
        "historical_bootstrap_starting",
        symbol=sym,
        interval=interval,
        start_utc=start_dt.isoformat(),
        end_utc=end_dt.isoformat(),
    )

    total_written = 0
    max_close_time: int | None = None

    while current_start_ms <= end_ms:
        klines = fetch_klines(
            symbol=sym,
            interval=interval,
            start_time_ms=current_start_ms,
            end_time_ms=end_ms,
            limit=settings.backfill_max_limit,
        )
        if not klines:
            break

        rows = raw_klines_to_bronze_rows(klines, symbol=sym, now_ms=end_ms + 1)
        if not rows:
            break

        writer.append_batch(rows)
        total_written += len(rows)

        batch_max_close = max(r["close_time"] for r in rows)
        max_close_time = max(max_close_time, batch_max_close) if max_close_time else batch_max_close
        current_start_ms = batch_max_close + 1
        time.sleep(0.15)

    if max_close_time is not None:
        metadata.upsert_latest_timestamp(sym, interval, max_close_time)

    logger.info("historical_bootstrap_complete", symbol=sym, total_candles=total_written)
    return total_written


if __name__ == "__main__":
    bootstrap_historical_data()
