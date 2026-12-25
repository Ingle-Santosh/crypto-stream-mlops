import numpy as np
import pandas as pd


def compute_rolling_vwap(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
    window: int = 15,
) -> pd.Series:
    """Compute rolling Volume-Weighted Average Price using typical price (H+L+C)/3."""
    typical_price = (
        high.astype("float64") + low.astype("float64") + close.astype("float64")
    ) / 3.0
    vol = volume.astype("float64")
    pv = typical_price * vol

    rolling_pv = pv.rolling(window=window, min_periods=window).sum()
    rolling_vol = vol.rolling(window=window, min_periods=window).sum()

    vwap = rolling_pv / rolling_vol.replace(0.0, np.nan)
    return vwap.fillna(close.astype("float64"))


def compute_vwap_distance(close: pd.Series, vwap: pd.Series) -> pd.Series:
    """Relative distance of close price from rolling VWAP: (close - vwap) / vwap."""
    return (close.astype("float64") - vwap.astype("float64")) / vwap.replace(0.0, np.nan)
