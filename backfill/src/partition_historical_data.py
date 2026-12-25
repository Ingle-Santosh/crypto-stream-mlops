"""Delegates to normalized bronze partition builder (kept for backwards compatibility)."""

from backfill.src.rebuild_bronze_partitions import rebuild


def partition_historical_data() -> list[str]:
    return rebuild()


if __name__ == "__main__":
    partition_historical_data()
