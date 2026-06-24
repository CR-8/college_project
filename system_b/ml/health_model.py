"""Vehicle-health classification: train candidates, evaluate, select the best.

Trains Random Forest and XGBoost classifiers in a shared preprocessing pipeline and
scores each on Accuracy / Precision / Recall / F1 (macro). The winner (highest macro
F1) is returned as a self-contained artifact dict. Labels are integer-encoded for
XGBoost compatibility; the original class order is stored so the registry can map
predictions back to ``GOOD`` / ``NEEDS_SERVICE`` / ``CRITICAL``.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

from system_b.ml.features import (
    HEALTH_CATEGORICAL,
    HEALTH_FEATURES,
    HEALTH_NUMERIC,
    HEALTH_TARGET,
    build_preprocessor,
)

logger = logging.getLogger(__name__)


def _candidates(seed: int) -> dict[str, Any]:
    """Return the classifier candidates to compare."""
    return {
        "Random Forest Classifier": RandomForestClassifier(
            n_estimators=300,
            max_depth=14,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        ),
        "XGBoost Classifier": XGBClassifier(
            n_estimators=400,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=seed,
            n_jobs=-1,
            tree_method="hist",
        ),
    }


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Accuracy + macro Precision/Recall/F1 for a classification prediction."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def train_health_model(
    x: pd.DataFrame, y: pd.Series, *, seed: int = 42, data_source: str = "synthetic"
) -> dict[str, Any]:
    """Train + select the best vehicle-health classifier.

    Args:
        x: Feature frame with :data:`HEALTH_FEATURES` columns.
        y: String health labels (``GOOD`` / ``NEEDS_SERVICE`` / ``CRITICAL``).
        seed: Train/test split + model RNG seed.
        data_source: Provenance label stored in the artifact.

    Returns:
        An artifact dict ready for :func:`joblib.dump`.

    Raises:
        ValueError: If there are too few rows or only one class present.
    """
    if len(x) < 25:
        raise ValueError(f"Not enough rows to train health model ({len(x)}).")

    encoder = LabelEncoder().fit(y)
    classes = list(encoder.classes_)
    if len(classes) < 2:
        raise ValueError(f"Need >=2 health classes to train; got {classes}.")
    y_enc = encoder.transform(y)

    stratify = y_enc if min(np.bincount(y_enc)) >= 2 else None
    x_train, x_test, y_train, y_test = train_test_split(
        x, y_enc, test_size=0.2, random_state=seed, stratify=stratify
    )
    preprocessor = build_preprocessor(HEALTH_NUMERIC, HEALTH_CATEGORICAL)

    leaderboard: dict[str, dict[str, float]] = {}
    best_name: str | None = None
    best_pipe: Pipeline | None = None
    best_metrics: dict[str, float] | None = None

    for name, model in _candidates(seed).items():
        pipe = Pipeline([("pre", clone(preprocessor)), ("model", model)])
        pipe.fit(x_train, y_train)
        metrics = _metrics(y_test, pipe.predict(x_test))
        leaderboard[name] = metrics
        logger.info(
            "  %-26s acc=%.3f prec=%.3f rec=%.3f f1=%.3f",
            name, metrics["accuracy"], metrics["precision"], metrics["recall"], metrics["f1"],
        )
        if best_metrics is None or metrics["f1"] > best_metrics["f1"]:
            best_name, best_pipe, best_metrics = name, pipe, metrics

    logger.info("Best health model: %s (F1=%.3f)", best_name, best_metrics["f1"])
    return {
        "kind": "classification",
        "pipeline": best_pipe,
        "model_name": best_name,
        "numeric_features": HEALTH_NUMERIC,
        "categorical_features": HEALTH_CATEGORICAL,
        "feature_order": HEALTH_FEATURES,
        "target": HEALTH_TARGET,
        "classes": classes,
        "metrics": best_metrics,
        "leaderboard": leaderboard,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "data_source": data_source,
        "n_rows": int(len(x)),
    }
