from contextlib import contextmanager
from pathlib import Path
import time

import duckdb
import pandas as pd

from common.config import get_settings

DB_PATH = str(get_settings().metadata_db_path)


class MetadataStore:
    """Concurrency-safe DuckDB watermark store using short-lived connections."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        read_only: bool = False,
        lock_retries: int = 10,
        retry_delay: float = 0.2,
    ):
        self.db_path = Path(db_path) if db_path is not None else get_settings().metadata_db_path
        self.read_only = read_only
        self.lock_retries = lock_retries
        self.retry_delay = retry_delay

        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        if not self.read_only:
            with self._connect(read_only=False) as conn:
                self._create_table(conn)

    @contextmanager
    def _connect(self, read_only: bool | None = None):
        ro = self.read_only if read_only is None else read_only
        last_err: Exception | None = None
        for attempt in range(self.lock_retries):
            try:
                conn = duckdb.connect(str(self.db_path), read_only=ro)
                try:
                    yield conn
                finally:
                    conn.close()
                return
            except duckdb.IOException as exc:
                last_err = exc
                if attempt + 1 < self.lock_retries:
                    time.sleep(self.retry_delay * (attempt + 1))
        if last_err is not None:
            raise last_err

    @staticmethod
    def _create_table(conn: duckdb.DuckDBPyConnection) -> None:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS ingestion_state (
                symbol VARCHAR NOT NULL,
                interval VARCHAR NOT NULL,
                latest_timestamp BIGINT NOT NULL,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (symbol, interval)
            )
            """
        )

    def get_latest_timestamp(self, symbol: str, interval: str) -> int | None:
        if not self.db_path.exists():
            return None
        with self._connect(read_only=True) as conn:
            result = conn.execute(
                """
                SELECT latest_timestamp
                FROM ingestion_state
                WHERE symbol = ?
                  AND interval = ?
                """,
                [symbol.upper(), interval],
            ).fetchone()
        return int(result[0]) if result else None

    def upsert_latest_timestamp(
        self,
        symbol: str,
        interval: str,
        latest_timestamp: int,
        monotonic: bool = True,
    ) -> int:
        sym = symbol.upper()
        with self._connect(read_only=False) as conn:
            self._create_table(conn)
            existing_row = conn.execute(
                """
                SELECT latest_timestamp
                FROM ingestion_state
                WHERE symbol = ?
                  AND interval = ?
                """,
                [sym, interval],
            ).fetchone()

            if existing_row is None:
                conn.execute(
                    """
                    INSERT INTO ingestion_state (symbol, interval, latest_timestamp)
                    VALUES (?, ?, ?)
                    """,
                    [sym, interval, int(latest_timestamp)],
                )
                return int(latest_timestamp)

            existing_ts = int(existing_row[0])
            new_ts = max(existing_ts, int(latest_timestamp)) if monotonic else int(latest_timestamp)

            conn.execute(
                """
                UPDATE ingestion_state
                SET latest_timestamp = ?,
                    updated_at = CURRENT_TIMESTAMP
                WHERE symbol = ?
                  AND interval = ?
                """,
                [new_ts, sym, interval],
            )
            return new_ts

    def show_all(self) -> pd.DataFrame:
        if not self.db_path.exists():
            return pd.DataFrame(columns=["symbol", "interval", "latest_timestamp", "updated_at"])
        with self._connect(read_only=True) as conn:
            return conn.execute(
                """
                SELECT symbol, interval, latest_timestamp, updated_at
                FROM ingestion_state
                ORDER BY symbol, interval
                """
            ).fetchdf()
