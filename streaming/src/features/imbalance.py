import numpy as np
import pandas as pd


def compute_orderbook_imbalance(bid_qty: float, ask_qty: float) -> float:
    """L1 order-book volume imbalance in [-1, 1] (extension hook for v2 bookTicker stream)."""
    denom = float(bid_qty) + float(ask_qty)
    if denom <= 0.0:
        return 0.0
    return (float(bid_qty) - float(ask_qty)) / denom


def compute_candle_imbalance(df: pd.DataFrame, window: int = 15) -> pd.DataFrame:
    """Compute OHLCV buying/selling pressure proxies with zero lookahead.

    Returns DataFrame with:
    - clv: Close Location Value in [-1, 1] = ((C - L) - (H - C)) / (H - L)
    - body_ratio: (C - O) / (H - L) in [-1, 1]
    - upper_wick_ratio: (H - max(O, C)) / (H - L) in [0, 1]
    - lower_wick_ratio: (min(O, C) - L) / (H - L) in [0, 1]
    - signed_vol_imb_15: rolling sum(clv * volume) / rolling sum(volume) in [-1, 1]
    """
    high = df["high_price"].astype("float64")
    low = df["low_price"].astype("float64")
    open_p = df["open_price"].astype("float64")
    close = df["close_price"].astype("float64")
    volume = df["volume"].astype("float64")

    hl_range = (high - low).replace(0.0, np.nan)

    clv = (((close - low) - (high - close)) / hl_range).fillna(0.0).clip(-1.0, 1.0)
    body_ratio = ((close - open_p) / hl_range).fillna(0.0).clip(-1.0, 1.0)
    upper_wick = ((high - np.maximum(open_p, close)) / hl_range).fillna(0.0).clip(0.0, 1.0)
    lower_wick = ((np.minimum(open_p, close) - low) / hl_range).fillna(0.0).clip(0.0, 1.0)

    signed_vol = clv * volume
    rolling_signed = signed_vol.rolling(window=window, min_periods=window).sum()
    rolling_total = volume.rolling(window=window, min_periods=window).sum()
    signed_vol_imb = (
        (rolling_signed / rolling_total.replace(0.0, np.nan)).fillna(0.0).clip(-1.0, 1.0)
    )
    # Preserve warm-up NaNs matching window requirement
    signed_vol_imb = signed_vol_imb.where(rolling_signed.notna(), np.nan)

    return pd.DataFrame(
        {
            "clv": clv,
            "body_ratio": body_ratio,
            "upper_wick_ratio": upper_wick,
            "lower_wick_ratio": lower_wick,
            f"signed_vol_imb_{window}": signed_vol_imb,
        },
        index=df.index,
    )
