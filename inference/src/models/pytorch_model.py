import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from common.config import get_settings
from common.logging import configure_logging
from inference.src.models.bundle import bundle_version
from streaming.src.features.pipeline import FEATURE_COLUMNS
from training.networks import CryptoSequenceNet

logger = configure_logging("inference.pytorch")


class SequenceTooShortError(ValueError):
    """Raised when fewer rows than the model's sequence length are available."""


class PyTorchSequencePredictor:
    """Wrapper around a saved PyTorch GRU sequence classifier and its fold StandardScaler."""

    def __init__(self, model_dir: Path | None = None):
        settings = get_settings()
        self.model_dir = model_dir or (settings.models_dir / "pytorch")
        self.model_name = settings.challenger_model_name
        self.model_type = "pytorch_gru"
        self.model_version = "unloaded"
        self.feature_columns: list[str] = list(FEATURE_COLUMNS)
        self.sequence_length: int = settings.sequence_length
        self.model: CryptoSequenceNet | None = None
        self.mean: np.ndarray | None = None
        self.scale: np.ndarray | None = None
        self.metadata: dict[str, Any] = {}
        self.bundle_version = bundle_version(self.model_dir)
        self.load()

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    def load(self) -> bool:
        model_path = self.model_dir / "model.pt"
        scaler_path = self.model_dir / "scaler.json"
        meta_path = self.model_dir / "metadata.json"

        if not model_path.exists():
            logger.warning("pytorch_model_not_found", path=str(model_path))
            self.model = None
            return False

        checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
        net = CryptoSequenceNet(
            input_dim=int(checkpoint["input_dim"]),
            hidden_dim=int(checkpoint["hidden_dim"]),
            num_layers=int(checkpoint.get("num_layers", 2)),
            dropout=float(checkpoint.get("dropout", 0.2)),
        )
        net.load_state_dict(checkpoint["state_dict"])
        net.eval()
        self.model = net
        self.sequence_length = int(checkpoint.get("sequence_length", self.sequence_length))

        if scaler_path.exists():
            scaler_data = json.loads(scaler_path.read_text(encoding="utf-8"))
            self.feature_columns = list(scaler_data.get("feature_columns", FEATURE_COLUMNS))
            self.mean = np.asarray(scaler_data["mean"], dtype=np.float32)
            scale = np.asarray(scaler_data["scale"], dtype=np.float32)
            self.scale = np.where(scale == 0.0, 1.0, scale)

        if meta_path.exists():
            self.metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            self.model_name = self.metadata.get("model_name", self.model_name)
            self.model_version = str(self.metadata.get("run_id", "local"))[:12]
        else:
            self.model_version = "local"

        logger.info("pytorch_model_loaded", path=str(model_path), version=self.model_version)
        return True

    @property
    def gate_passed(self) -> bool:
        return bool(self.metadata.get("gate", {}).get("passed", False))

    def can_predict(self, sequence: list[dict[str, float]] | None) -> bool:
        return self.is_loaded and len(sequence or []) >= self.sequence_length

    def _vectorize(self, row: dict[str, float]) -> np.ndarray:
        return np.array([float(row[col]) for col in self.feature_columns], dtype=np.float32)

    def predict_proba(
        self,
        features: dict[str, float],
        sequence: list[dict[str, float]] | None = None,
    ) -> float:
        if self.model is None:
            raise RuntimeError("PyTorch model is not loaded")

        available = len(sequence or [])
        if available < self.sequence_length:
            raise SequenceTooShortError(
                f"{self.model_name} needs {self.sequence_length} rows, got {available}"
            )
        seq_rows = list(sequence)[-self.sequence_length :]

        mat = np.stack([self._vectorize(r) for r in seq_rows], axis=0)
        if self.mean is not None and self.scale is not None:
            mat = (mat - self.mean) / self.scale

        tensor = torch.from_numpy(mat).unsqueeze(0)  # (1, seq_len, F)
        with torch.no_grad():
            logit = self.model(tensor)
            prob = float(torch.sigmoid(logit).item())
        return max(0.0, min(1.0, prob))
