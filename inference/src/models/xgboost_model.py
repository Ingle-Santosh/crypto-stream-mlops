import json
from pathlib import Path
from typing import Any

import numpy as np
from xgboost import XGBClassifier

from common.config import get_settings
from common.logging import configure_logging
from inference.src.models.bundle import bundle_version
from streaming.src.features.pipeline import FEATURE_COLUMNS

logger = configure_logging("inference.xgboost")


class XGBoostPredictor:
    """Thread-safe wrapper around a saved XGBoost classifier bundle."""

    def __init__(self, model_dir: Path | None = None):
        settings = get_settings()
        self.model_dir = model_dir or (settings.models_dir / "xgboost")
        self.model_name = settings.champion_model_name
        self.model_type = "xgboost"
        self.model_version = "unloaded"
        self.feature_columns: list[str] = list(FEATURE_COLUMNS)
        self.model: XGBClassifier | None = None
        self.metadata: dict[str, Any] = {}
        self.bundle_version = bundle_version(self.model_dir)
        self.load()

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    def load(self) -> bool:
        model_path = self.model_dir / "model.json"
        meta_path = self.model_dir / "metadata.json"

        if not model_path.exists():
            logger.warning("xgboost_model_not_found", path=str(model_path))
            self.model = None
            return False

        clf = XGBClassifier()
        clf.load_model(str(model_path))
        self.model = clf

        if meta_path.exists():
            self.metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            self.model_name = self.metadata.get("model_name", self.model_name)
            self.model_version = str(self.metadata.get("run_id", "local"))[:12]
            self.feature_columns = list(self.metadata.get("feature_columns", FEATURE_COLUMNS))
        else:
            self.model_version = "local"

        logger.info("xgboost_model_loaded", path=str(model_path), version=self.model_version)
        return True

    def predict_proba(self, features: dict[str, float]) -> float:
        if self.model is None:
            raise RuntimeError("XGBoost model is not loaded")

        vec = np.array(
            [[float(features[col]) for col in self.feature_columns]],
            dtype=np.float32,
        )
        prob = float(self.model.predict_proba(vec)[0, 1])
        return max(0.0, min(1.0, prob))
