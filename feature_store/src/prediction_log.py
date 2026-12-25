import json
from typing import Any

STREAM_KEY = "csm:predictions"
# About a week of one primary and one shadow prediction per minute
MAX_ENTRIES = 20_000


class PredictionLog:
    """Buffer of served predictions in a Redis stream, drained to Parquet by a scheduled job."""

    def __init__(self, client: Any):
        self.client = client

    def append(self, records: list[dict[str, Any]]) -> None:
        pipe = self.client.pipeline()
        for record in records:
            pipe.xadd(
                STREAM_KEY, {"record": json.dumps(record)}, maxlen=MAX_ENTRIES, approximate=True
            )
        pipe.execute()

    def read(self, count: int = MAX_ENTRIES) -> list[tuple[str, dict[str, Any]]]:
        return [
            (entry_id, json.loads(fields["record"]))
            for entry_id, fields in self.client.xrange(STREAM_KEY, count=count)
        ]

    def delete(self, entry_ids: list[str]) -> None:
        if entry_ids:
            self.client.xdel(STREAM_KEY, *entry_ids)
