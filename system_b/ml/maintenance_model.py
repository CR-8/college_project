"""Maintenance-cost regression: train candidates, evaluate, select the best.

Trains Linear Regression, Random Forest and XGBoost regressors inside a shared
preprocessing pipeline, scores each on MAE / RMSE / R², and returns an artifact dict
for the winner (highest R²). The artifact is self-contained — the fitted ``Pipeline``
includes preprocessing — so the registry can load and predict without extra state.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from system_b.ml.features import (
    MAINTENANCE_CATEGORICAL,
    MAINTENANCE_FEATURES,
    MAINTENANCE_NUMERIC,
    MAINTENANCE_TARGET,
    build_preprocessor,
)

logger = logging.getLogger(__name__)


def _candidates(seed: int) -> dict[str, Any]:
    """Return the regressor candidates to compare."""
    return {
        "Linear Regression": LinearRegression(),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=300, max_depth=14, min_samples_leaf=3, random_state=seed, n_jobs=-1
        ),
        "XGBoost Regressor": XGBRegressor(
            n_estimators=400,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=seed,
            n_jobs=-1,
        ),
    }


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """MAE / RMSE / R² for a regression prediction."""
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def train_maintenance_model(
    x: pd.DataFrame, y: pd.Series, *, seed: int = 42, data_source: str = "synthetic"
) -> dict[str, Any]:
    """Train + select the best maintenance-cost regressor.

    Args:
        x: Feature frame with :data:`MAINTENANCE_FEATURES` columns.
        y: Target service/maintenance cost.
        seed: Train/test split + model RNG seed.
        data_source: Provenance label stored in the artifact.

    Returns:
        An artifact dict (see module docstring) ready for :func:`joblib.dump`.

    Raises:
        ValueError: If there are too few rows to train.
    """
    if len(x) < 25:
        raise ValueError(f"Not enough rows to train maintenance model ({len(x)}).")

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=seed
    )
    preprocessor = build_preprocessor(MAINTENANCE_NUMERIC, MAINTENANCE_CATEGORICAL)

    leaderboard: dict[str, dict[str, float]] = {}
    best_name: str | None = None
    best_pipe: Pipeline | None = None
    best_metrics: dict[str, float] | None = None

    for name, model in _candidates(seed).items():
        pipe = Pipeline([("pre", clone(preprocessor)), ("model", model)])
        pipe.fit(x_train, y_train)
        metrics = _metrics(y_test.to_numpy(), pipe.predict(x_test))
        leaderboard[name] = metrics
        logger.info(
            "  %-26s MAE=%.0f RMSE=%.0f R2=%.3f",
            name, metrics["mae"], metrics["rmse"], metrics["r2"],
        )
        if best_metrics is None or metrics["r2"] > best_metrics["r2"]:
            best_name, best_pipe, best_metrics = name, pipe, metrics

    logger.info("Best maintenance model: %s (R2=%.3f)", best_name, best_metrics["r2"])
    return {
        "kind": "regression",
        "pipeline": best_pipe,
        "model_name": best_name,
        "numeric_features": MAINTENANCE_NUMERIC,
        "categorical_features": MAINTENANCE_CATEGORICAL,
        "feature_order": MAINTENANCE_FEATURES,
        "target": MAINTENANCE_TARGET,
        "metrics": best_metrics,
        "leaderboard": leaderboard,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "data_source": data_source,
        "n_rows": int(len(x)),
    }
