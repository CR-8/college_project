"""Ground-truth evaluation — compare predictions against actual observations.

Supports:
- Traffic volume: predicted vs observed
- Congestion ratio: predicted vs observed (live API)
- Risk score: model probability vs observed incidents
- Fleet health: ML prediction vs rule-based / observed label
- Fleet maintenance cost: predicted vs actual (when available)

Usage:
    from src.evaluation.evaluation_pipeline import EvaluationPipeline
    pipeline = EvaluationPipeline()
    result = pipeline.evaluate_traffic(predictions, ground_truth)
    print(result.report())
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_absolute_percentage_error,
    precision_score,
    recall_score,
    r2_score,
    roc_auc_score,
)

logger = logging.getLogger(__name__)


class EvaluationStatus(str, Enum):
    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"


@dataclass
class MetricValue:
    name: str
    value: float
    threshold: float | None = None
    status: EvaluationStatus = EvaluationStatus.PASS
    higher_is_better: bool = False

    def __post_init__(self) -> None:
        if self.threshold is not None:
            if self.higher_is_better:
                if self.value < self.threshold:
                    self.status = EvaluationStatus.FAIL
                elif self.value < self.threshold * 1.2:
                    self.status = EvaluationStatus.WARN
            else:
                # Lower is better (MAE, RMSE, MAPE)
                if self.value > self.threshold:
                    self.status = EvaluationStatus.FAIL
                elif self.value > self.threshold * 1.2:
                    self.status = EvaluationStatus.WARN

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value": round(float(self.value), 4),
            "threshold": round(float(self.threshold), 4) if self.threshold is not None else None,
            "status": self.status.value,
        }


@dataclass
class EvaluationResult:
    model_name: str
    timestamp: str
    n_samples: int
    metrics: list[MetricValue]
    confusion_matrix: list[list[int]] | None = None
    classification_report: str | None = None
    drift_detected: bool = False
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def passed(self) -> bool:
        return all(m.status == EvaluationStatus.PASS for m in self.metrics)

    def report(self) -> str:
        lines = [
            f"# Evaluation Report: {self.model_name}",
            f"",
            f"- **Timestamp:** {self.timestamp}",
            f"- **Samples:** {self.n_samples}",
            f"- **Overall:** {'✅ PASS' if self.passed() else '⚠️ WARN' if any(m.status == EvaluationStatus.WARN for m in self.metrics) else '❌ FAIL'}",
            f"",
            f"## Metrics",
            f"",
            f"| Metric | Value | Threshold | Status |",
            f"|--------|-------|-----------|--------|",
        ]
        for m in self.metrics:
            threshold_str = f"{m.threshold:.4f}" if m.threshold is not None else "—"
            status_icon = {"PASS": "✅", "WARN": "⚠️", "FAIL": "❌"}.get(m.status.value, "—")
            lines.append(f"| {m.name} | {m.value:.4f} | {threshold_str} | {status_icon} |")

        if self.confusion_matrix:
            lines.extend([
                "",
                "## Confusion Matrix",
                "",
                f"| | Pred Neg | Pred Pos |",
                f"|---|---|---|",
                f"| Actual Neg | {self.confusion_matrix[0][0]} | {self.confusion_matrix[0][1]} |",
                f"| Actual Pos | {self.confusion_matrix[1][0]} | {self.confusion_matrix[1][1]} |",
            ])
        if self.classification_report:
            lines.extend(["", "## Classification Report", "", "```", self.classification_report, "```"])
        if self.warnings:
            lines.extend(["", "## Warnings", ""])
            for w in self.warnings:
                lines.append(f"- ⚠️ {w}")
        return "\n".join(lines)

    def to_json(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "timestamp": self.timestamp,
            "n_samples": self.n_samples,
            "passed": self.passed(),
            "metrics": [m.to_dict() for m in self.metrics],
            "drift_detected": self.drift_detected,
            "warnings": self.warnings,
        }


class EvaluationPipeline:
    """Compare model predictions against ground truth and produce evaluations."""

    # Default thresholds for traffic volume prediction
    TRAFFIC_THRESHOLDS = {
        "mae": 300.0,  # MAE > 300 vph is concerning
        "rmse": 450.0,
        "mape": 25.0,  # MAPE > 25% is concerning
        "r2": 0.7,  # R² < 0.7 is concerning
    }
    # Default thresholds for risk classification
    RISK_THRESHOLDS = {
        "accuracy": 0.6,
        "precision": 0.4,
        "recall": 0.4,
        "f1": 0.4,
        "roc_auc": 0.65,
    }
    # Default thresholds for fleet health
    HEALTH_THRESHOLDS = {
        "accuracy": 0.6,
        "f1": 0.5,
    }

    def __init__(self, thresholds: dict[str, dict[str, float]] | None = None) -> None:
        self._thresholds = thresholds or {}
        self._history: list[EvaluationResult] = []

    @property
    def evaluation_history(self) -> list[EvaluationResult]:
        return list(self._history)

    # ------------------------------------------------------------------ #
    # Traffic evaluation
    # ------------------------------------------------------------------ #
    def evaluate_traffic(
        self,
        y_pred: np.ndarray | pd.Series | list[float],
        y_true: np.ndarray | pd.Series | list[float],
        *,
        model_name: str = "traffic_xgb",
        thresholds: dict[str, float] | None = None,
    ) -> EvaluationResult:
        """Evaluate traffic volume predictions against ground truth."""
        y_pred = np.asarray(y_pred, dtype=float)
        y_true = np.asarray(y_true, dtype=float)
        t = thresholds or self._thresholds.get("traffic", self.TRAFFIC_THRESHOLDS)

        mae = float(mean_absolute_error(y_true, y_pred))
        rmse = float(np.sqrt(((y_true - y_pred) ** 2).mean()))
        mape = float(mean_absolute_percentage_error(y_true, y_pred) * 100)
        r2 = float(r2_score(y_true, y_pred))
        # Median Absolute Error (robust to outliers)
        medae = float(np.median(np.abs(y_true - y_pred)))
        # Within 10% accuracy
        within_10pct = float(np.mean(np.abs(y_true - y_pred) / (y_true + 1e-10) <= 0.1))

        metrics = [
            MetricValue("MAE (vph)", mae, t.get("mae"), higher_is_better=False),
            MetricValue("RMSE (vph)", rmse, t.get("rmse"), higher_is_better=False),
            MetricValue("MAPE (%)", mape, t.get("mape"), higher_is_better=False),
            MetricValue("R²", r2, t.get("r2"), higher_is_better=True),
            MetricValue("MedAE (vph)", medae, None, higher_is_better=False),
            MetricValue("Within 10%", within_10pct, None, higher_is_better=True),
        ]

        warnings = []
        if mape > 30:
            warnings.append(f"High MAPE ({mape:.1f}%) — model may be degrading")
        if r2 < 0.5:
            warnings.append(f"Low R² ({r2:.3f}) — model explains <50% of variance")
        drift = self._detect_drift(mae, "traffic_mae")

        result = EvaluationResult(
            model_name=model_name,
            timestamp=datetime.now(timezone.utc).isoformat(),
            n_samples=len(y_true),
            metrics=metrics,
            drift_detected=drift,
            warnings=warnings,
        )
        self._history.append(result)
        return result

    def evaluate_risk(
        self,
        y_pred_proba: np.ndarray | pd.Series | list[float],
        y_true: np.ndarray | pd.Series | list[float],
        threshold: float = 0.5,
        *,
        model_name: str = "risk_rf",
        thresholds: dict[str, float] | None = None,
    ) -> EvaluationResult:
        """Evaluate risk predictions against ground truth incident data."""
        y_prob = np.asarray(y_pred_proba, dtype=float)
        y_true = np.asarray(y_true, dtype=int)
        y_pred = (y_prob >= threshold).astype(int)
        t = thresholds or self._thresholds.get("risk", self.RISK_THRESHOLDS)

        acc = float(accuracy_score(y_true, y_pred))
        prec = float(precision_score(y_true, y_pred, zero_division=0))
        rec = float(recall_score(y_true, y_pred, zero_division=0))
        f1 = float(f1_score(y_true, y_pred, zero_division=0))
        try:
            auc = float(roc_auc_score(y_true, y_prob))
        except ValueError:
            auc = 0.5

        cm = confusion_matrix(y_true, y_pred).tolist()

        metrics = [
            MetricValue("Accuracy", acc, t.get("accuracy"), higher_is_better=True),
            MetricValue("Precision", prec, t.get("precision"), higher_is_better=True),
            MetricValue("Recall", rec, t.get("recall"), higher_is_better=True),
            MetricValue("F1 Score", f1, t.get("f1"), higher_is_better=True),
            MetricValue("ROC-AUC", auc, t.get("roc_auc"), higher_is_better=True),
        ]

        warnings = []
        if f1 < 0.3:
            warnings.append(f"Low F1 ({f1:.3f}) — model may need retraining")
        if acc < 0.5:
            warnings.append(f"Accuracy below random ({acc:.3f}) — model is not better than chance")

        result = EvaluationResult(
            model_name=model_name,
            timestamp=datetime.now(timezone.utc).isoformat(),
            n_samples=len(y_true),
            metrics=metrics,
            confusion_matrix=cm,
            drift_detected=self._detect_drift(auc, "risk_roc_auc"),
            warnings=warnings,
        )
        self._history.append(result)
        return result

    def evaluate_health(
        self,
        y_pred: list[str] | np.ndarray,
        y_true: list[str] | np.ndarray,
        *,
        model_name: str = "fleet_health",
        thresholds: dict[str, float] | None = None,
    ) -> EvaluationResult:
        """Evaluate fleet health classification against ground truth labels."""
        y_pred = np.asarray(y_pred)
        y_true = np.asarray(y_true)
        t = thresholds or self._thresholds.get("health", self.HEALTH_THRESHOLDS)

        acc = float(accuracy_score(y_true, y_pred))
        f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

        metrics = [
            MetricValue("Accuracy", acc, t.get("accuracy"), higher_is_better=True),
            MetricValue("F1 (macro)", f1, t.get("f1"), higher_is_better=True),
        ]

        result = EvaluationResult(
            model_name=model_name,
            timestamp=datetime.now(timezone.utc).isoformat(),
            n_samples=len(y_true),
            metrics=metrics,
            classification_report=str(classification_report(y_true, y_pred, zero_division=0))
            if len(np.unique(y_true)) > 1 else None,
        )
        self._history.append(result)
        return result

    def evaluate_maintenance_cost(
        self,
        y_pred: np.ndarray | pd.Series | list[float],
        y_true: np.ndarray | pd.Series | list[float],
        *,
        model_name: str = "maintenance_cost",
    ) -> EvaluationResult:
        """Evaluate maintenance cost regression predictions."""
        y_pred = np.asarray(y_pred, dtype=float)
        y_true = np.asarray(y_true, dtype=float)

        mae = float(mean_absolute_error(y_true, y_pred))
        rmse = float(np.sqrt(((y_true - y_pred) ** 2).mean()))
        mape = float(mean_absolute_percentage_error(y_true, y_pred) * 100)
        r2 = float(r2_score(y_true, y_pred))

        metrics = [
            MetricValue("MAE (₹)", mae),
            MetricValue("RMSE (₹)", rmse),
            MetricValue("MAPE (%)", mape),
            MetricValue("R²", r2),
        ]

        result = EvaluationResult(
            model_name=model_name,
            timestamp=datetime.now(timezone.utc).isoformat(),
            n_samples=len(y_true),
            metrics=metrics,
        )
        self._history.append(result)
        return result

    def compare_sources(
        self,
        predicted: pd.Series,
        observed: pd.Series | None,
        *,
        label: str = "traffic_source",
    ) -> dict[str, object]:
        """Compare predicted vs observed values across different data sources."""
        if observed is None or np.asarray(pd.isna(observed)).all():
            return {"note": "No observed data available for comparison"}

        mask = ~np.asarray(pd.isna(observed))
        if mask.sum() < 10:
            return {"note": f"Only {mask.sum()} observed points — insufficient for comparison"}

        y_pred = predicted[mask]
        y_obs = observed[mask]
        result = self.evaluate_traffic(y_pred, y_obs, model_name=f"{label}_vs_observed")
        return {
            "mae": result.metrics[0].value,
            "r2": result.metrics[3].value,
            "n_observed": int(mask.sum()),
            "status": result.passed(),
        }

    # ------------------------------------------------------------------ #
    # Drift detection
    # ------------------------------------------------------------------ #
    def _detect_drift(self, current_value: float, metric_key: str) -> bool:
        """Simple drift detection: flag if current metric has degraded significantly.

        Compares against the last evaluation for the same metric key.
        """
        for prev in self._history:
            for m in prev.metrics:
                composite_key = f"{prev.model_name}_{m.name.lower().replace(' ', '_')}"
                if composite_key == metric_key:
                    # If previous was better and current is >20% worse
                    if m.value > 0 and current_value > m.value * 1.2:
                        logger.warning(
                            "Drift detected in %s: %.4f -> %.4f (%.1f%% degradation)",
                            metric_key, m.value, current_value,
                            (current_value / m.value - 1) * 100,
                        )
                        return True
        return False

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def save_history(self, path: str | Path) -> None:
        """Save evaluation history to JSON for tracking model degradation over time."""
        data = [r.to_json() for r in self._history]
        Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")
        logger.info("Saved evaluation history (%d entries) to %s", len(data), path)

    def load_history(self, path: str | Path) -> None:
        """Load evaluation history from JSON."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        self._history = []
        for entry in data:
            self._history.append(
                EvaluationResult(
                    model_name=entry["model_name"],
                    timestamp=entry["timestamp"],
                    n_samples=entry["n_samples"],
                    metrics=[MetricValue(**m) for m in entry["metrics"]],
                    drift_detected=entry.get("drift_detected", False),
                    warnings=entry.get("warnings", []),
                )
            )
        logger.info("Loaded %d evaluation history entries", len(self._history))
