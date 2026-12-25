from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from common.stats import DRIFT_WINDOW_ROWS, compute_psi


@dataclass(frozen=True)
class TimeSeriesSplit:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def purged_time_split(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    embargo_rows: int = 10,
) -> TimeSeriesSplit:
    """Chronological train/val/test split with embargo gaps to prevent horizon label leakage."""
    ordered = df.sort_values("open_time", ascending=True).reset_index(drop=True)
    n = len(ordered)
    if n < (embargo_rows * 2 + 30):
        raise ValueError(
            f"Dataset too small ({n} rows) for purged split with embargo={embargo_rows}"
        )

    train_end = int(n * train_ratio)
    val_start = train_end + embargo_rows
    val_end = val_start + int(n * val_ratio)
    test_start = val_end + embargo_rows

    if test_start >= n:
        raise ValueError("Invalid split ratios / embargo leaving empty test fold")

    return TimeSeriesSplit(
        train=ordered.iloc[:train_end].reset_index(drop=True),
        val=ordered.iloc[val_start:val_end].reset_index(drop=True),
        test=ordered.iloc[test_start:].reset_index(drop=True),
    )


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute binary directional classification and calibration metrics."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.clip(np.asarray(y_prob, dtype=float), 1e-7, 1.0 - 1e-7)
    y_hat = (y_p >= threshold).astype(int)

    has_both_classes = len(np.unique(y_t)) > 1
    roc_auc = float(roc_auc_score(y_t, y_p)) if has_both_classes else 0.5
    pr_auc = float(average_precision_score(y_t, y_p)) if has_both_classes else float(y_t.mean())

    return {
        "roc_auc": round(roc_auc, 6),
        "pr_auc": round(pr_auc, 6),
        "accuracy": round(float(accuracy_score(y_t, y_hat)), 6),
        "precision": round(float(precision_score(y_t, y_hat, zero_division=0)), 6),
        "recall": round(float(recall_score(y_t, y_hat, zero_division=0)), 6),
        "f1": round(float(f1_score(y_t, y_hat, zero_division=0)), 6),
        "log_loss": round(float(log_loss(y_t, y_p, labels=[0, 1])), 6),
        "brier_score": round(float(brier_score_loss(y_t, y_p)), 6),
        "positive_rate": round(float(y_t.mean()), 6),
        "predicted_positive_rate": round(float(y_hat.mean()), 6),
    }


def compute_reference_distribution(
    df: pd.DataFrame,
    feature_columns: list[str],
    bins: int = 10,
    window_rows: int = DRIFT_WINDOW_ROWS,
) -> dict[str, dict]:
    """Compute training-set reference quantile bin edges & proportions for PSI/KS drift checks."""
    stats: dict[str, dict] = {}
    for col in feature_columns:
        values = df[col].dropna().to_numpy(dtype=float)
        if len(values) == 0:
            continue
        quantiles = np.linspace(0.0, 1.0, bins + 1)
        edges = np.unique(np.quantile(values, quantiles))
        if len(edges) < 3:
            edges = np.linspace(float(values.min()), float(values.max()) + 1e-9, bins + 1)
        counts, _ = np.histogram(values, bins=edges)
        proportions = (counts / max(1, counts.sum())).tolist()
        # Store compact sample (up to 5,000 points) for KS two-sample test
        sample_idx = np.linspace(0, len(values) - 1, min(len(values), 5000), dtype=int)
        # How far ordinary windows of the training period sit from the full reference
        windows = [
            values[start : start + window_rows]
            for start in range(0, len(values) - window_rows + 1, window_rows)
        ]
        window_psis = [compute_psi(edges.tolist(), proportions, w) for w in windows]
        window_magnitudes = [float(np.mean(np.abs(w))) for w in windows]
        stats[col] = {
            "psi_baseline": float(np.quantile(window_psis, 0.99)) if window_psis else 0.0,
            "magnitude_range": (
                [min(window_magnitudes), max(window_magnitudes)] if windows else None
            ),
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "bin_edges": [float(e) for e in edges],
            "bin_proportions": [float(p) for p in proportions],
            "sample": [float(v) for v in values[sample_idx]],
        }
    return stats
