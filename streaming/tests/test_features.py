import numpy as np
import pandas as pd

from data_lake.src.gold_features import run_gold_features
from data_lake.src.silver_transform import clean_bronze_to_silver, run_silver_transform
from streaming.src.app import RollingFeatureState
from streaming.src.features.imbalance import compute_candle_imbalance, compute_orderbook_imbalance
from streaming.src.features.pipeline import FEATURE_COLUMNS, compute_kline_features
from streaming.src.features.rsi import compute_rsi
from streaming.src.features.vwap import compute_rolling_vwap
from streaming.src.parquet_writer import ParquetWriter


def test_rsi_bounds_and_monotonic_trends():
    up = pd.Series(np.linspace(100.0, 200.0, 50))
    down = pd.Series(np.linspace(200.0, 100.0, 50))
    rsi_up = compute_rsi(up, period=14).dropna()
    rsi_down = compute_rsi(down, period=14).dropna()

    assert (rsi_up >= 0.0).all() and (rsi_up <= 100.0).all()
    assert (rsi_down >= 0.0).all() and (rsi_down <= 100.0).all()
    assert rsi_up.iloc[-1] > 95.0
    assert rsi_down.iloc[-1] < 5.0


def test_vwap_and_imbalance_ranges(sample_klines_df):
    vwap = compute_rolling_vwap(
        sample_klines_df["high_price"],
        sample_klines_df["low_price"],
        sample_klines_df["close_price"],
        sample_klines_df["volume"],
        window=15,
    )
    assert vwap.notna().all()

    imb = compute_candle_imbalance(sample_klines_df, window=15)
    assert (imb["clv"].between(-1.0, 1.0)).all()
    assert (imb["body_ratio"].between(-1.0, 1.0)).all()
    assert (imb["signed_vol_imb_15"].dropna().between(-1.0, 1.0)).all()
    assert compute_orderbook_imbalance(75.0, 25.0) == 0.5
    assert compute_orderbook_imbalance(0.0, 0.0) == 0.0


def test_features_have_zero_lookahead_leakage(sample_klines_df):
    base_features = compute_kline_features(sample_klines_df)

    perturbed = sample_klines_df.copy()
    # Dramatically alter the last 5 candles
    perturbed.loc[perturbed.index[-5:], "close_price"] *= 2.5
    perturbed.loc[perturbed.index[-5:], "high_price"] *= 2.5
    perturbed.loc[perturbed.index[-5:], "volume"] *= 10.0

    perturbed_features = compute_kline_features(perturbed)

    # All rows prior to the perturbation MUST remain bit-for-bit identical
    cutoff = len(sample_klines_df) - 5
    np.testing.assert_allclose(
        base_features.iloc[70:cutoff][FEATURE_COLUMNS].to_numpy(),
        perturbed_features.iloc[70:cutoff][FEATURE_COLUMNS].to_numpy(),
        rtol=0.0,
        atol=1e-12,
    )


def test_streaming_batch_feature_parity(sample_klines_df):
    """Verify RollingFeatureState matches full offline batch computation (zero training-serving skew)."""
    batch_features = compute_kline_features(sample_klines_df)

    # Seed state with first 250 candles, then stream the remaining 50 candles one by one
    state = RollingFeatureState(window_size=240)
    state.seed_from_dataframe("BTCUSDT", sample_klines_df.iloc[:250])

    for idx in range(250, len(sample_klines_df)):
        row = sample_klines_df.iloc[idx].to_dict()
        online_feat = state.update(row)
        assert online_feat is not None

        batch_row = batch_features.iloc[idx]
        for col in FEATURE_COLUMNS:
            # EWM over 240 candles vs 300 candles converges well within 1e-4
            assert np.isclose(
                online_feat[col],
                float(batch_row[col]),
                rtol=1e-3,
                atol=1e-4,
            ), f"Parity mismatch on {col} at idx={idx}: {online_feat[col]} vs {batch_row[col]}"


def test_silver_and_gold_pipeline_end_to_end(tmp_data_lake, sample_klines_factory):
    # Include a 2-minute gap to test Silver imputation & Gold target handling
    rows = sample_klines_factory(n=200, skip_indices={50, 51})
    ParquetWriter(base_path=tmp_data_lake / "bronze").append_batch(rows)

    silver_df = run_silver_transform(
        symbol="BTCUSDT",
        bronze_dir=tmp_data_lake / "bronze",
        silver_dir=tmp_data_lake / "silver",
        interval="1m",
    )
    assert len(silver_df) == 200
    assert int(silver_df["is_imputed"].sum()) == 2

    gold_path = run_gold_features(
        symbol="BTCUSDT",
        silver_dir=tmp_data_lake / "silver",
        gold_dir=tmp_data_lake / "gold",
        horizon_minutes=5,
    )
    assert gold_path.exists()
    gold_df = pd.read_parquet(gold_path)
    assert len(gold_df) > 100
    assert not gold_df[FEATURE_COLUMNS].isna().any().any()
    # Newest candle is kept for serving, without a label
    assert gold_df["open_time"].iloc[-1] == rows[-1]["open_time"]
    assert gold_df["target_return"].tail(5).isna().all()
    assert set(gold_df["target_up"].dropna().unique()).issubset({0, 1})


def test_streaming_matches_offline_features_across_a_gap(sample_klines_factory):
    rows = sample_klines_factory(n=240, skip_indices=set(range(200, 220)))
    state = RollingFeatureState(window_size=240)
    online = None
    for row in rows:
        online = state.update(row)

    silver = clean_bronze_to_silver(pd.DataFrame(rows), symbol="BTCUSDT")
    offline = compute_kline_features(silver).iloc[-1]
    for col in FEATURE_COLUMNS:
        assert np.isclose(online[col], float(offline[col]), atol=1e-9), col


def test_streaming_state_rewarms_after_a_long_gap(sample_klines_factory):
    rows = sample_klines_factory(n=300, skip_indices=set(range(100, 200)))
    state = RollingFeatureState()
    results = [state.update(row) for row in rows]
    assert results[99] is not None
    assert results[100] is None
    assert results[-1] is not None
