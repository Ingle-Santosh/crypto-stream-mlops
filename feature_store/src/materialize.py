from pathlib import Path
from typing import Any

from common.config import get_settings
from common.logging import configure_logging
from feature_store.src.feature_views import OnlineFeatureStore, get_kline_feature_view
from streaming.src.features.pipeline import FEATURE_COLUMNS

logger = configure_logging("feature_store.materialize")


def materialize_symbol_features(
    symbol: str | None = None,
    gold_dir: Path | None = None,
    online_store: OnlineFeatureStore | None = None,
    sequence_length: int | None = None,
) -> int:
    """Materialize the latest Gold feature sequence for a symbol into Redis."""
    settings = get_settings()
    sym = (symbol or settings.primary_symbol).upper()
    seq_len = sequence_length or settings.sequence_length

    view = get_kline_feature_view(gold_dir=gold_dir)
    df = view.source.load_historical_features(sym)
    if df.empty:
        logger.warning("materialize_empty_gold", symbol=sym)
        return 0

    tail = df.tail(seq_len)
    records: list[dict[str, Any]] = []
    for _, row in tail.iterrows():
        rec: dict[str, Any] = {
            "symbol": sym,
            "open_time": int(row["open_time"]),
            "close_time": int(row["close_time"]),
            "close_price": float(row["close_price"]),
        }
        for col in FEATURE_COLUMNS:
            rec[col] = float(row[col])
        records.append(rec)

    store = online_store or OnlineFeatureStore(sequence_length=seq_len)
    written = store.write_sequence_snapshot(sym, records)
    logger.info(
        "feature_materialization_complete",
        symbol=sym,
        materialized_steps=written,
        latest_close_time=records[-1]["close_time"],
    )
    return written


if __name__ == "__main__":
    materialize_symbol_features()
