"""Thin re-export of the streaming BronzeWriter & ParquetWriter for data_lake.src consumers."""

from streaming.src.bronze_writer import BronzeWriter
from streaming.src.parquet_writer import BRONZE_COLUMNS, ParquetWriter

__all__ = ["BRONZE_COLUMNS", "BronzeWriter", "ParquetWriter"]

if __name__ == "__main__":
    BronzeWriter().start()
