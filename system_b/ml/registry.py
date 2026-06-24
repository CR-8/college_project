"""Model registry — loads the trained artifacts and exposes typed predictions.

Loading is lazy and forgiving: if an artifact file is missing or unreadable, the
corresponding ``has_*`` flag stays False and the dashboard/integration layers fall back
to the rule-based heuristic. The artifacts are the self-contained dicts produced by the
trainers (fitted pipeline + feature schema + class labels + metrics).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from system_b.config import ModelPaths

logger = logging.getLogger(__name__)


class ModelRegistryB:
    """Holds the maintenance-cost and vehicle-health model artifacts."""

    def __init__(self, paths: ModelPaths) -> None:
        """Create the registry from resolved model paths (does not load yet)."""
        self._paths = paths
        self._maintenance: dict[str, Any] | None = None
        self._health: dict[str, Any] | None = None

    def load(self) -> "ModelRegistryB":
        """Load both artifacts if present; never raises. Returns ``self``."""
        self._maintenance = self._safe_load(self._paths.maintenance_cost_path, "maintenance")
        self._health = self._safe_load(self._paths.vehicle_health_path, "health")
        logger.info(
            "ModelRegistryB loaded (maintenance=%s, health=%s)",
            self.has_maintenance_model, self.has_health_model,
        )
        return self

    @staticmethod
    def _safe_load(path: str, label: str) -> dict[str, Any] | None:
        if not Path(path).exists():
            logger.info("No %s model at %s (using rule-based fallback)", label, path)
            return None
        try:
            return joblib.load(path)
        except Exception as exc:  # noqa: BLE001 — corrupt/incompatible artifact.
            logger.warning("Failed to load %s model (%s)", label, exc)
            return None

    # ------------------------------------------------------------------ #
    # Availability + metadata
    # ------------------------------------------------------------------ #
    @property
    def has_maintenance_model(self) -> bool:
        return self._maintenance is not None

    @property
    def has_health_model(self) -> bool:
        return self._health is not None

    @property
    def maintenance_info(self) -> dict[str, Any] | None:
        return None if self._maintenance is None else self._meta(self._maintenance)

    @property
    def health_info(self) -> dict[str, Any] | None:
        return None if self._health is None else self._meta(self._health)

    @staticmethod
    def _meta(artifact: dict[str, Any]) -> dict[str, Any]:
        return {
            "model_name": artifact.get("model_name"),
            "metrics": artifact.get("metrics"),
            "trained_at": artifact.get("trained_at"),
            "data_source": artifact.get("data_source"),
            "n_rows": artifact.get("n_rows"),
            "classes": artifact.get("classes"),
        }

    # ------------------------------------------------------------------ #
    # Prediction
    # ------------------------------------------------------------------ #
    def predict_maintenance_cost(self, x: pd.DataFrame) -> np.ndarray:
        """Predict maintenance cost for a feature frame. Raises if no model loaded."""
        if self._maintenance is None:
            raise RuntimeError("Maintenance model not loaded.")
        ready = self._align(x, self._maintenance["feature_order"])
        preds = self._maintenance["pipeline"].predict(ready)
        return np.clip(np.asarray(preds, dtype=float), 0.0, None)

    def predict_health(self, x: pd.DataFrame) -> list[str]:
        """Predict health labels for a feature frame. Raises if no model loaded."""
        if self._health is None:
            raise RuntimeError("Health model not loaded.")
        ready = self._align(x, self._health["feature_order"])
        idx = self._health["pipeline"].predict(ready)
        classes = self._health["classes"]
        return [classes[int(i)] for i in idx]

    def predict_health_proba(self, x: pd.DataFrame) -> pd.DataFrame:
        """Return per-class probabilities (columns are the class labels)."""
        if self._health is None:
            raise RuntimeError("Health model not loaded.")
        ready = self._align(x, self._health["feature_order"])
        proba = self._health["pipeline"].predict_proba(ready)
        return pd.DataFrame(proba, columns=self._health["classes"], index=x.index)

    @staticmethod
    def _align(x: pd.DataFrame, feature_order: list[str]) -> pd.DataFrame:
        """Select/order the expected feature columns (extra columns dropped)."""
        missing = [c for c in feature_order if c not in x.columns]
        if missing:
            raise KeyError(f"Feature frame missing columns: {missing}")
        return x[feature_order]
