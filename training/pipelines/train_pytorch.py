from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import mlflow
import mlflow.pytorch
import numpy as np
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from common.config import get_settings
from common.logging import configure_logging
from feature_store.src.sources import get_gold_kline_source
from streaming.src.features.pipeline import FEATURE_COLUMNS
from training.evaluation.backtest import run_backtest
from training.evaluation.evaluate import compute_classification_metrics, purged_time_split
from training.registry.register_model import configure_mlflow, register_and_evaluate_promotion

logger = configure_logging("training.pytorch")


class CryptoSequenceNet(nn.Module):
    """2-layer GRU sequence classifier over rolling 1-minute feature windows."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        last_hidden = self.norm(out[:, -1, :])
        return self.head(last_hidden).squeeze(-1)


def build_sequences(
    x_scaled: np.ndarray,
    y: np.ndarray,
    returns: np.ndarray,
    seq_len: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create non-leaking sliding windows of shape (N - seq_len + 1, seq_len, F)."""
    if len(x_scaled) < seq_len:
        raise ValueError(f"Fold length {len(x_scaled)} is shorter than sequence_length={seq_len}")

    # Zero-copy strided window view then contiguous float32 copy
    n_samples = len(x_scaled) - seq_len + 1
    windows = np.lib.stride_tricks.sliding_window_view(
        x_scaled, window_shape=seq_len, axis=0
    )
    # sliding_window_view returns (n_samples, F, seq_len) -> transpose to (n_samples, seq_len, F)
    x_seq = np.ascontiguousarray(np.transpose(windows, (0, 2, 1)), dtype=np.float32)
    y_seq = np.asarray(y[seq_len - 1 :], dtype=np.float32)
    r_seq = np.asarray(returns[seq_len - 1 :], dtype=np.float64)
    assert len(x_seq) == n_samples == len(y_seq) == len(r_seq)
    return x_seq, y_seq, r_seq


def _predict_probs(model: nn.Module, x_seq: np.ndarray, device: torch.device, batch_size: int = 512) -> np.ndarray:
    model.eval()
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(x_seq), batch_size):
            batch = torch.from_numpy(x_seq[start : start + batch_size]).to(device)
            logits = model(batch)
            probs = torch.sigmoid(logits).cpu().numpy()
            preds.append(probs)
    return np.concatenate(preds, axis=0)


def train_pytorch_pipeline(
    symbol: str | None = None,
    gold_dir: Path | None = None,
    models_dir: Path | None = None,
    tracking_uri: str | None = None,
    sequence_length: int | None = None,
    epochs: int = 6,
    batch_size: int = 256,
    hidden_dim: int = 64,
    learning_rate: float = 1e-3,
    max_train_samples: int = 30_000,
    register_model: bool = True,
) -> dict[str, Any]:
    """Train a PyTorch GRU sequence classifier with fold-strict scaling & MLflow logging."""
    torch.manual_seed(42)
    np.random.seed(42)

    settings = get_settings()
    sym = (symbol or settings.primary_symbol).upper()
    seq_len = sequence_length or settings.sequence_length
    horizon = settings.prediction_horizon_minutes
    out_dir = (models_dir or settings.models_dir) / "pytorch"
    out_dir.mkdir(parents=True, exist_ok=True)

    source = get_gold_kline_source(gold_dir=gold_dir)
    df = source.load_historical_features(sym)

    split = purged_time_split(
        df, train_ratio=0.70, val_ratio=0.15, embargo_rows=max(seq_len, horizon) + 5
    )

    # Optionally cap training tail to most recent regime for fast laptop CPU training
    train_df = split.train.tail(max_train_samples).reset_index(drop=True)

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(train_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32))
    x_val_scaled = scaler.transform(split.val[FEATURE_COLUMNS].to_numpy(dtype=np.float32))
    x_test_scaled = scaler.transform(split.test[FEATURE_COLUMNS].to_numpy(dtype=np.float32))

    x_tr_seq, y_tr_seq, _ = build_sequences(
        x_train_scaled,
        train_df["target_up"].to_numpy(dtype=np.float32),
        train_df["target_return"].to_numpy(dtype=np.float64),
        seq_len=seq_len,
    )
    x_va_seq, y_va_seq, _ = build_sequences(
        x_val_scaled,
        split.val["target_up"].to_numpy(dtype=np.float32),
        split.val["target_return"].to_numpy(dtype=np.float64),
        seq_len=seq_len,
    )
    x_te_seq, y_te_seq, r_te_seq = build_sequences(
        x_test_scaled,
        split.test["target_up"].to_numpy(dtype=np.float32),
        split.test["target_return"].to_numpy(dtype=np.float64),
        seq_len=seq_len,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CryptoSequenceNet(
        input_dim=len(FEATURE_COLUMNS),
        hidden_dim=hidden_dim,
        num_layers=2,
        dropout=0.2,
    ).to(device)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_tr_seq), torch.from_numpy(y_tr_seq)),
        batch_size=batch_size,
        shuffle=True,
    )
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)

    configure_mlflow(tracking_uri=tracking_uri)

    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None

    with mlflow.start_run(run_name=f"pytorch-gru-{sym.lower()}") as run:
        for epoch in range(1, epochs + 1):
            model.train()
            running_loss = 0.0
            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                logits = model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                running_loss += float(loss.item()) * len(xb)

            train_loss = running_loss / max(1, len(x_tr_seq))
            val_probs = _predict_probs(model, x_va_seq, device=device)
            val_metrics_ep = compute_classification_metrics(y_va_seq.astype(int), val_probs)
            val_loss = val_metrics_ep["log_loss"]

            mlflow.log_metrics(
                {
                    "train_loss": round(train_loss, 6),
                    "val_epoch_loss": val_loss,
                    "val_epoch_roc_auc": val_metrics_ep["roc_auc"],
                },
                step=epoch,
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if best_state is not None:
            model.load_state_dict(best_state)

        val_probs = _predict_probs(model, x_va_seq, device=device)
        test_probs = _predict_probs(model, x_te_seq, device=device)

        val_metrics = compute_classification_metrics(y_va_seq.astype(int), val_probs)
        test_metrics = compute_classification_metrics(y_te_seq.astype(int), test_probs)
        bt_metrics = run_backtest(
            y_prob=test_probs,
            forward_returns=r_te_seq,
            horizon_minutes=horizon,
        )

        mlflow.log_params(
            {
                "model_type": "pytorch_gru",
                "symbol": sym,
                "device": str(device),
                "sequence_length": seq_len,
                "horizon_minutes": horizon,
                "hidden_dim": hidden_dim,
                "epochs": epochs,
                "batch_size": batch_size,
                "learning_rate": learning_rate,
                "train_sequences": len(x_tr_seq),
                "val_sequences": len(x_va_seq),
                "test_sequences": len(x_te_seq),
            }
        )
        mlflow.log_metrics(
            {
                **{f"val_{k}": v for k, v in val_metrics.items()},
                **{f"test_{k}": v for k, v in test_metrics.items()},
                **bt_metrics,
            }
        )

        # Save local serving bundle (weights + scaler + metadata)
        model_path = out_dir / "model.pt"
        torch.save(
            {
                "state_dict": model.cpu().state_dict(),
                "input_dim": len(FEATURE_COLUMNS),
                "hidden_dim": hidden_dim,
                "num_layers": 2,
                "dropout": 0.2,
                "sequence_length": seq_len,
            },
            model_path,
        )

        scaler_payload = {
            "mean": [float(v) for v in scaler.mean_],
            "scale": [float(v) for v in scaler.scale_],
            "feature_columns": FEATURE_COLUMNS,
        }
        (out_dir / "scaler.json").write_text(json.dumps(scaler_payload, indent=2), encoding="utf-8")

        metadata = {
            "model_name": settings.challenger_model_name,
            "model_type": "pytorch_gru",
            "symbol": sym,
            "run_id": run.info.run_id,
            "artifact_path": "model",
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
            "sequence_length": seq_len,
            "horizon_minutes": horizon,
            "feature_columns": FEATURE_COLUMNS,
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
            "backtest_metrics": bt_metrics,
        }
        (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        mlflow.pytorch.log_model(
            model,
            name="model",
            input_example=x_te_seq[:1],
            serialization_format="pickle",
            pip_requirements=["torch", "numpy"],
        )
        mlflow.log_artifact(str(out_dir / "scaler.json"))
        mlflow.log_artifact(str(out_dir / "metadata.json"))

        run_id = run.info.run_id

    registry_result = None
    if register_model:
        try:
            registry_result = register_and_evaluate_promotion(
                model_name=settings.challenger_model_name,
                run_id=run_id,
                artifact_path="model",
                metrics=test_metrics,
                tracking_uri=tracking_uri,
                alias_on_pass="challenger",
            )
        except Exception as exc:
            logger.warning("pytorch_registry_step_skipped", error=str(exc))

    logger.info(
        "pytorch_training_complete",
        symbol=sym,
        run_id=run_id,
        test_roc_auc=test_metrics["roc_auc"],
        test_f1=test_metrics["f1"],
        bt_sharpe=bt_metrics["bt_sharpe"],
    )
    return {
        "run_id": run_id,
        "model_path": str(model_path),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "backtest_metrics": bt_metrics,
        "registry": registry_result,
    }


if __name__ == "__main__":
    train_pytorch_pipeline()
