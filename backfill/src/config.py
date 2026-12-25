from common.config import get_settings

_settings = get_settings()

SYMBOL = _settings.primary_symbol
INTERVAL = _settings.kline_interval
BINANCE_KLINE_URL = _settings.binance_rest_kline_url
LOOKBACK_DAYS = _settings.backfill_lookback_days
MAX_LIMIT = _settings.backfill_max_limit
