"""Lazy, fault-tolerant loader for the trained ML artifacts.

Loads the XGBoost traffic model + RandomForest risk model and their preprocessing
transformers from disk. If an artifact is missing (e.g. the training script hasn't
been run yet), the corresponding ``*_model`` stays ``None`` and the agents fall back
to deterministic heuristics — the app still runs end to end.

This module is plain Python (no Streamlit) so it works in tests and the training
pipeline. Streamlit-level caching (``st.cache_resource``) is applied at the app
layer, not here.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib

from src.config import ModelPaths

logger = logging.getLogger(__name__)


def _try_load(path: str) -> Any | None:
    """Load a joblib artifact, returning ``None`` (and logging) on any failure."""
    file_path = Path(path)
    if not file_path.exists():
        logger.warning("Model artifact not found: %s (using heuristic fallback)", file_path)
        return None
    try:
        return joblib.load(file_path)
    except Exception as exc:  # noqa: BLE001 — corrupt/incompatible artifact.
        logger.error("Failed to load %s: %s (using heuristic fallback)", file_path, exc)
        return None


class ModelRegistry:
    """Holds the loaded models + preprocessors, with graceful absence handling."""

    def __init__(self, paths: ModelPaths) -> None:
        """Store paths; call :meth:`load` to actually read the artifacts.

        Args:
            paths: Resolved filesystem locations of the four artifacts.
        """
        self._paths = paths
        self.traffic_model: Any | None = None
        self.traffic_preprocessing: Any | None = None
        self.risk_model: Any | None = None
        self.risk_preprocessing: Any | None = None
        self._loaded = False

    def load(self) -> "ModelRegistry":
        """Load all artifacts from disk (idempotent). Missing files are tolerated.

        Returns:
            ``self``, for fluent use.
        """
        if self._loaded:
            return self
        self.traffic_model = _try_load(self._paths.traffic_model_path)
        self.traffic_preprocessing = _try_load(self._paths.traffic_preprocessing_path)
        self.risk_model = _try_load(self._paths.risk_model_path)
        self.risk_preprocessing = _try_load(self._paths.risk_preprocessing_path)
        self._loaded = True
        logger.info(
            "ModelRegistry loaded (traffic_model=%s, risk_model=%s)",
            self.has_traffic_model,
            self.has_risk_model,
        )
        return self

    @property
    def has_traffic_model(self) -> bool:
        """True if the traffic model is available for inference."""
        return self.traffic_model is not None

    @property
    def has_risk_model(self) -> bool:
        """True if the risk model is available for inference."""
        return self.risk_model is not None
