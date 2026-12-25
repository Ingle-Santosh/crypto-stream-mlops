from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import pandas as pd
import pytest

from backfill.src.gap_detector import detect_tail_gap, find_internal_gaps
from backfill.src.historical_loader import raw_klines_to_bronze_rows
from backfill.src.metadata import MetadataStore
from backfill.src.recover_missing_candles import recover_missing_candles
from streaming.src.parquet_writer import ParquetWriter


def test_parquet_writer_splits_across_midnight_and_deduplicates(
    tmp_data_lake, sample_klines_factory
):
    # 10 candles starting at 23:55 UTC -> 5 on May 1, 5 on May 2
    rows = sample_klines_factory(
        n=10,
        start_dt=datetime(2026, 5, 1, 23, 55, tzinfo=timezone.utc),
    )
    writer = ParquetWriter(base_path=tmp_data_lake / "bronze")
    files = writer.append_batch(rows)
    assert len(files) == 2

    day1 = pd.read_parquet(tmp_data_lake / "bronze" / "btcusdt" / "2026-05-01.parquet")
    day2 = pd.read_parquet(tmp_data_lake / "bronze" / "btcusdt" / "2026-05-02.parquet")
    assert len(day1) == 5
    assert len(day2) == 5

    # Append duplicates in reverse order -> should remain deduplicated & sorted
    writer.append_batch(list(reversed(rows)))
    day1_after = pd.read_parquet(tmp_data_lake / "bronze" / "btcusdt" / "2026-05-01.parquet")
    day2_after = pd.read_parquet(tmp_data_lake / "bronze" / "btcusdt" / "2026-05-02.parquet")
    assert len(day1_after) == 5
    assert len(day2_after) == 5
    assert day1_after["open_time"].is_monotonic_increasing
    assert day2_after["open_time"].is_monotonic_increasing


def test_internal_gap_detector_finds_holes(tmp_data_lake, sample_klines_factory):
    # Skip candles 10, 11, 12 (3-minute internal hole)
    rows = sample_klines_factory(n=30, skip_indices={10, 11, 12})
    writer = ParquetWriter(base_path=tmp_data_lake / "bronze")
    writer.append_batch(rows)

    gaps = find_internal_gaps(
        symbol="BTCUSDT",
        interval="1m",
        bronze_dir=tmp_data_lake / "bronze",
    )
    assert len(gaps) == 1
    assert gaps[0].kind == "internal"
    assert gaps[0].missing_candles == 3


def test_metadata_store_monotonic_and_tail_gap(tmp_path):
    store = MetadataStore(db_path=tmp_path / "metadata.duckdb")
    t1 = int(datetime(2026, 5, 1, 12, 0, tzinfo=timezone.utc).timestamp() * 1000) - 1
    t_old = t1 - 600_000

    store.upsert_latest_timestamp("BTCUSDT", "1m", t1)
    assert store.get_latest_timestamp("BTCUSDT", "1m") == t1

    # Older timestamp should not regress watermark
    store.upsert_latest_timestamp("BTCUSDT", "1m", t_old, monotonic=True)
    assert store.get_latest_timestamp("BTCUSDT", "1m") == t1

    # Tail gap 5 minutes later
    now_dt = datetime(2026, 5, 1, 12, 5, 10, tzinfo=timezone.utc)
    tail = detect_tail_gap("BTCUSDT", "1m", metadata=store, now_dt=now_dt)
    assert tail is not None
    assert tail.kind == "tail"
    assert tail.missing_candles == 5


def test_raw_klines_excludes_unclosed_candle():
    now_ms = 1_700_000_120_000
    raw = [
        [
            1_700_000_000_000,
            "100",
            "105",
            "99",
            "102",
            "10.0",
            1_700_000_059_999,
            "0",
            50,
            "0",
            "0",
            "0",
        ],
        [
            1_700_000_060_000,
            "102",
            "106",
            "101",
            "104",
            "8.0",
            1_700_000_119_999,
            "0",
            40,
            "0",
            "0",
            "0",
        ],
        [
            1_700_000_120_000,
            "104",
            "104",
            "104",
            "104",
            "1.0",
            1_700_000_179_999,
            "0",
            5,
            "0",
            "0",
            "0",
        ],
    ]
    rows = raw_klines_to_bronze_rows(raw, symbol="BTCUSDT", now_ms=now_ms)
    assert len(rows) == 2
    assert all(r["close_time"] < now_ms for r in rows)


def test_read_only_metadata_without_database_returns_none(tmp_path):
    store = MetadataStore(db_path=tmp_path / "missing.duckdb", read_only=True)
    assert store.get_latest_timestamp("BTCUSDT", "1m") is None
    assert store.show_all().empty


def test_recover_without_bronze_fails_loudly(tmp_data_lake):
    store = MetadataStore(db_path=tmp_data_lake / "metadata.duckdb")
    with pytest.raises(RuntimeError, match="bootstrap"):
        recover_missing_candles(bronze_dir=tmp_data_lake / "bronze", metadata=store)


def test_concurrent_writers_do_not_lose_candles(tmp_data_lake, sample_klines_factory):
    rows = sample_klines_factory(n=160)
    batches = [rows[i::16] for i in range(16)]

    def write(batch):
        ParquetWriter(base_path=tmp_data_lake / "bronze").append_batch(batch)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(write, batches))

    stored = pd.read_parquet(tmp_data_lake / "bronze" / "btcusdt" / "2026-05-01.parquet")
    assert len(stored) == 160


def test_recovery_fills_internal_gap(tmp_data_lake, sample_klines_factory, monkeypatch):
    rows = sample_klines_factory(n=30)
    bronze = tmp_data_lake / "bronze"
    ParquetWriter(base_path=bronze).append_batch(rows[:10] + rows[15:])

    def fake_fetch(start_time_ms, end_time_ms, **_):
        return [
            [
                r["open_time"],
                r["open_price"],
                r["high_price"],
                r["low_price"],
                r["close_price"],
                r["volume"],
                r["close_time"],
                0,
                r["trade_count"],
            ]
            for r in rows
            if start_time_ms <= r["open_time"] <= end_time_ms
        ]

    monkeypatch.setattr("backfill.src.recover_missing_candles.fetch_klines", fake_fetch)
    store = MetadataStore(db_path=tmp_data_lake / "metadata.duckdb")
    recovered = recover_missing_candles(bronze_dir=bronze, include_tail=False, metadata=store)
    assert recovered == 5
    assert find_internal_gaps("BTCUSDT", "1m", bronze_dir=bronze) == []
