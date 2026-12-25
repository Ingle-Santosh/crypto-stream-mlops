import numpy as np
import pandas as pd

from streaming.src.features.imbalance import compute_candle_imbalance
from streaming.src.features.rsi import compute_rsi
from streaming.src.features.vwap import compute_rolling_vwap, compute_vwap_distance

# Minimum number of consecutive 1m candles required before all rolling features are non-NaN
MIN_WARMUP_CANDLES = 61

FEATURE_COLUMNS: list[str] = [
    "ret_1m",
    "ret_5m",
    "ret_15m",
    "ret_60m",
    "vol_5m",
    "vol_15m",
    "vol_60m",
    "rsi_7",
    "rsi_14",
    "vwap_dist_15",
    "vwap_dist_60",
    "ema_ratio_9_21",
    "ema_ratio_21_60",
    "macd_hist_norm",
    "clv",
    "body_ratio",
    "upper_wick_ratio",
    "lower_wick_ratio",
    "signed_vol_imb_15",
    "volume_zscore_30",
    "trade_count_zscore_30",
    "hl_range_pct",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
]


def _rolling_zscore(series: pd.Series, window: int = 30) -> pd.Series:
    s = series.astype("float64")
    mean = s.rolling(window=window, min_periods=window).mean()
    std = s.rolling(window=window, min_periods=window).std(ddof=0)
    z = (s - mean) / std.replace(0.0, np.nan)
    z = z.fillna(0.0).clip(-10.0, 10.0)
    return z.where(mean.notna(), np.nan)


def compute_kline_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the canonical feature set from sorted OHLCV klines (strictly causal / zero lookahead).

    Used identically by offline Gold batch generation and live streaming feature inference.
    """
    if df.empty:
        return pd.DataFrame(
            columns=["symbol", "open_time", "close_time", "close_price", *FEATURE_COLUMNS]
        )

    work = df.sort_values("open_time", ascending=True).reset_index(drop=True)
    close = work["close_price"].astype("float64")
    high = work["high_price"].astype("float64")
    low = work["low_price"].astype("float64")
    volume = work["volume"].astype("float64")
    trades = work["trade_count"].astype("float64")

    log_close = np.log(close)
    ret_1m = log_close.diff(1)
    ret_5m = log_close.diff(5)
    ret_15m = log_close.diff(15)
    ret_60m = log_close.diff(60)

    vol_5m = ret_1m.rolling(window=5, min_periods=5).std(ddof=0)
    vol_15m = ret_1m.rolling(window=15, min_periods=15).std(ddof=0)
    vol_60m = ret_1m.rolling(window=60, min_periods=60).std(ddof=0)

    rsi_7 = compute_rsi(close, period=7) / 100.0
    rsi_14 = compute_rsi(close, period=14) / 100.0

    vwap_15 = compute_rolling_vwap(high, low, close, volume, window=15)
    vwap_60 = compute_rolling_vwap(high, low, close, volume, window=60)
    vwap_dist_15 = compute_vwap_distance(close, vwap_15)
    vwap_dist_60 = compute_vwap_distance(close, vwap_60)

    ema_9 = close.ewm(span=9, adjust=False, min_periods=9).mean()
    ema_12 = close.ewm(span=12, adjust=False, min_periods=12).mean()
    ema_21 = close.ewm(span=21, adjust=False, min_periods=21).mean()
    ema_26 = close.ewm(span=26, adjust=False, min_periods=26).mean()
    ema_60 = close.ewm(span=60, adjust=False, min_periods=60).mean()

    ema_ratio_9_21 = (ema_9 - ema_21) / ema_21.replace(0.0, np.nan)
    ema_ratio_21_60 = (ema_21 - ema_60) / ema_60.replace(0.0, np.nan)

    macd_line = ema_12 - ema_26
    macd_signal = macd_line.ewm(span=9, adjust=False, min_periods=9).mean()
    macd_hist_norm = (macd_line - macd_signal) / close.replace(0.0, np.nan)

    imb = compute_candle_imbalance(work, window=15)

    volume_zscore_30 = _rolling_zscore(np.log1p(volume), window=30)
    trade_count_zscore_30 = _rolling_zscore(np.log1p(trades), window=30)
    hl_range_pct = (high - low) / close.replace(0.0, np.nan)

    dt = pd.to_datetime(work["open_time"], unit="ms", utc=True)
    hour_frac = dt.dt.hour + dt.dt.minute / 60.0
    dow = dt.dt.dayofweek.astype("float64")

    features = pd.DataFrame(
        {
            "symbol": work["symbol"].astype(str).str.upper(),
            "open_time": work["open_time"].astype("int64"),
            "close_time": work["close_time"].astype("int64"),
            "close_price": close,
            "ret_1m": ret_1m,
            "ret_5m": ret_5m,
            "ret_15m": ret_15m,
            "ret_60m": ret_60m,
            "vol_5m": vol_5m,
            "vol_15m": vol_15m,
            "vol_60m": vol_60m,
            "rsi_7": rsi_7,
            "rsi_14": rsi_14,
            "vwap_dist_15": vwap_dist_15,
            "vwap_dist_60": vwap_dist_60,
            "ema_ratio_9_21": ema_ratio_9_21,
            "ema_ratio_21_60": ema_ratio_21_60,
            "macd_hist_norm": macd_hist_norm,
            "clv": imb["clv"],
            "body_ratio": imb["body_ratio"],
            "upper_wick_ratio": imb["upper_wick_ratio"],
            "lower_wick_ratio": imb["lower_wick_ratio"],
            "signed_vol_imb_15": imb["signed_vol_imb_15"],
            "volume_zscore_30": volume_zscore_30,
            "trade_count_zscore_30": trade_count_zscore_30,
            "hl_range_pct": hl_range_pct,
            "hour_sin": np.sin(2.0 * np.pi * hour_frac / 24.0),
            "hour_cos": np.cos(2.0 * np.pi * hour_frac / 24.0),
            "dow_sin": np.sin(2.0 * np.pi * dow / 7.0),
            "dow_cos": np.cos(2.0 * np.pi * dow / 7.0),
        }
    )

    # Keep numeric feature dtypes clean float64
    for col in FEATURE_COLUMNS:
        features[col] = features[col].astype("float64")

    return features
