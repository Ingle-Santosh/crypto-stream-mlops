INTERVAL_MS_MAP = {
    "1m": 60_000,
    "3m": 180_000,
    "5m": 300_000,
    "15m": 900_000,
    "1h": 3_600_000,
}


def interval_to_ms(interval: str) -> int:
    if interval not in INTERVAL_MS_MAP:
        raise ValueError(f"Unsupported interval: {interval}")
    return INTERVAL_MS_MAP[interval]
