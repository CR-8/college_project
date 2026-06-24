"""Tests for the ground-truth evaluation pipeline."""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluation.evaluation_pipeline import EvaluationPipeline, EvaluationStatus


@pytest.fixture
def pipeline() -> EvaluationPipeline:
    return EvaluationPipeline()


class TestTrafficEvaluation:
    def test_perfect_predictions(self, pipeline: EvaluationPipeline) -> None:
        y_true = np.array([1000.0, 2000.0, 3000.0, 4000.0, 5000.0])
        result = pipeline.evaluate_traffic(y_true, y_true)
        assert result.metrics[0].value == 0.0  # MAE = 0
        assert result.metrics[3].value == 1.0  # R² = 1
        assert result.passed()

    def test_imperfect_predictions(self, pipeline: EvaluationPipeline) -> None:
        y_true = np.array([1000.0, 2000.0, 3000.0, 4000.0, 5000.0])
        y_pred = y_true + np.array([100.0, -200.0, 50.0, 300.0, -150.0])
        result = pipeline.evaluate_traffic(y_pred, y_true)
        assert result.metrics[0].value > 0  # MAE > 0
        assert 0 < result.metrics[3].value < 1  # R² between 0 and 1

    def test_model_name_stored(self, pipeline: EvaluationPipeline) -> None:
        y = np.array([1.0, 2.0, 3.0])
        result = pipeline.evaluate_traffic(y, y, model_name="test-model")
        assert result.model_name == "test-model"

    def test_n_samples(self, pipeline: EvaluationPipeline) -> None:
        y = np.random.rand(100)
        result = pipeline.evaluate_traffic(y, y)
        assert result.n_samples == 100

    def test_history(self, pipeline: EvaluationPipeline) -> None:
        y = np.array([1.0, 2.0, 3.0])
        pipeline.evaluate_traffic(y, y)
        pipeline.evaluate_traffic(y, y)
        assert len(pipeline.evaluation_history) == 2


class TestRiskEvaluation:
    def test_perfect_risk(self, pipeline: EvaluationPipeline) -> None:
        y_true = np.array([0, 0, 1, 1, 0, 1])
        y_prob = np.array([0.1, 0.2, 0.9, 0.8, 0.3, 0.7])
        result = pipeline.evaluate_risk(y_prob, y_true, threshold=0.5)
        assert result.metrics[3].value >= 0.5  # F1 > 0.5

    def test_risk_metrics_present(self, pipeline: EvaluationPipeline) -> None:
        y_true = np.array([0, 0, 0, 1, 1, 1])
        y_prob = np.array([0.1, 0.2, 0.3, 0.8, 0.7, 0.9])
        result = pipeline.evaluate_risk(y_prob, y_true)
        metric_names = {m.name for m in result.metrics}
        assert "Accuracy" in metric_names
        assert "Precision" in metric_names
        assert "Recall" in metric_names
        assert "F1 Score" in metric_names
        assert "ROC-AUC" in metric_names

    def test_confusion_matrix_present(self, pipeline: EvaluationPipeline) -> None:
        y_true = np.array([0, 0, 1, 1])
        y_prob = np.array([0.1, 0.2, 0.9, 0.8])
        result = pipeline.evaluate_risk(y_prob, y_true)
        assert result.confusion_matrix is not None
        assert len(result.confusion_matrix) == 2

    def test_risk_single_class(self, pipeline: EvaluationPipeline) -> None:
        """Single-class targets should not crash."""
        y_true = np.zeros(10, dtype=int)
        y_prob = np.random.rand(10)
        result = pipeline.evaluate_risk(y_prob, y_true)
        assert result.n_samples == 10


class TestHealthEvaluation:
    def test_health_perfect(self, pipeline: EvaluationPipeline) -> None:
        y = ["GOOD", "NEEDS_SERVICE", "CRITICAL", "GOOD"]
        result = pipeline.evaluate_health(y, y)
        assert result.metrics[0].value == 1.0  # Accuracy = 1

    def test_health_mismatch(self, pipeline: EvaluationPipeline) -> None:
        y_true = ["GOOD", "GOOD", "CRITICAL"]
        y_pred = ["GOOD", "CRITICAL", "GOOD"]
        result = pipeline.evaluate_health(y_pred, y_true)
        assert result.metrics[0].value < 1.0


class TestMaintenanceEvaluation:
    def test_maintenance_metrics(self, pipeline: EvaluationPipeline) -> None:
        y_true = np.array([1000.0, 2000.0, 3000.0, 4000.0])
        y_pred = np.array([1100.0, 1900.0, 3200.0, 3800.0])
        result = pipeline.evaluate_maintenance_cost(y_pred, y_true)
        metric_names = {m.name for m in result.metrics}
        assert "MAE (₹)" in metric_names
        assert "RMSE (₹)" in metric_names
        assert "MAPE (%)" in metric_names
        assert "R²" in metric_names


class TestComparison:
    def test_compare_sources_no_observed(self, pipeline: EvaluationPipeline) -> None:
        result = pipeline.compare_sources(
            predicted=np.array([1.0, 2.0, 3.0]),
            observed=None,
        )
        assert "note" in result

    def test_compare_sources_few_observed(self, pipeline: EvaluationPipeline) -> None:
        result = pipeline.compare_sources(
            predicted=np.array([1.0, 2.0]),
            observed=np.array([1.5, np.nan]),
        )
        assert "note" in result


class TestSerialization:
    def test_save_load_history(self, pipeline: EvaluationPipeline, tmp_path: pytest.TempPathFactory) -> None:
        y = np.array([1.0, 2.0, 3.0])
        pipeline.evaluate_traffic(y, y, model_name="m1")
        pipeline.evaluate_risk(np.array([0.1, 0.9]), np.array([0, 1]), model_name="m2")

        path = tmp_path / "eval_history.json"
        pipeline.save_history(str(path))
        assert path.exists()

        new_pipeline = EvaluationPipeline()
        new_pipeline.load_history(str(path))
        assert len(new_pipeline.evaluation_history) == 2
        assert new_pipeline.evaluation_history[0].model_name == "m1"
        assert new_pipeline.evaluation_history[1].model_name == "m2"
