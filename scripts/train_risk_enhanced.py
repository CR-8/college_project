"""Enhanced risk model training — KaggleHub real data, benchmark comparison, calibration.

Usage:
    python scripts/train_risk_enhanced.py
    python scripts/train_risk_enhanced.py --kaggle-only   # fail if no KaggleHub

Sources tried in order:
    1. US Accidents (2016-2025)
    2. India Road Accidents
    3. UK Road Traffic Accidents
    4. Synthetic fallback

Output:
    REAL_DATA:<Dataset Name>
    or
    SYNTHETIC_FALLBACK

Artifacts:
    models/risk_rf_model.joblib
    models/risk_preprocessing.joblib
    models/risk_metrics.json
    docs/training_report_risk.md
    docs/benchmark_report.md (appended)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.accident_dataset_registry import AccidentDatasetRegistry, SOURCE_TAG_FALLBACK  # noqa: E402
from src.data.traffic_dataset_registry import TrafficDatasetRegistry  # noqa: E402
from src.twin.features import RISK_FEATURES, RISK_TARGET  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("train_risk_enhanced")

DEFAULT_OUT_DIR = PROJECT_ROOT / "models"
DOCS_DIR = PROJECT_ROOT / "docs"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train enhanced risk model with real Kaggle accident data")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory")
    p.add_argument("--rows", type=int, default=20000, help="Synthetic row count")
    p.add_argument("--seed", type=int, default=42, help="RNG seed")
    p.add_argument("--use-smote", action="store_true", default=True, help="Apply SMOTE oversampling")
    p.add_argument("--kaggle-only", action="store_true", help="Fail if no KaggleHub dataset available")
    return p.parse_args()


def apply_smote(x: np.ndarray, y: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    try:
        from imblearn.over_sampling import SMOTE  # noqa: PLC0415
        smote = SMOTE(random_state=seed)
        x_res, y_res = smote.fit_resample(x, y)
        logger.info("SMOTE applied: %d -> %d rows", len(y), len(y_res))
        return x_res, y_res
    except ImportError:
        logger.warning("imblearn not installed; skipping SMOTE")
        return x, y


def threshold_optimized_metrics(
    y_true: np.ndarray, y_prob: np.ndarray,
) -> tuple[dict[str, float], dict[str, float], float]:
    """Find threshold that maximises F1, return metrics at both thresholds."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    f1_scores = 2 * (precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-10)
    best_idx = int(np.argmax(f1_scores))
    best_threshold = float(thresholds[best_idx]) if len(thresholds) > best_idx else 0.5
    y_pred_opt = (y_prob >= best_threshold).astype(int)
    y_pred_def = (y_prob >= 0.5).astype(int)

    opt = {
        "accuracy": float(accuracy_score(y_true, y_pred_opt)),
        "precision": float(precision_score(y_true, y_pred_opt, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred_opt, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred_opt, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "best_threshold": best_threshold,
    }
    default = {
        "accuracy": float(accuracy_score(y_true, y_pred_def)),
        "precision": float(precision_score(y_true, y_pred_def, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred_def, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred_def, zero_division=0)),
    }
    return opt, default, best_threshold


# ------------------------------------------------------------------ #
# Benchmark: train multiple classifiers on the same split
# ------------------------------------------------------------------ #


def benchmark_risk_models(
    x_train: np.ndarray, y_train: np.ndarray,
    x_test: np.ndarray, y_test: np.ndarray,
    seed: int,
) -> dict[str, dict[str, float]]:
    """Train LogisticRegression, RF, XGBoost; return metrics per model."""
    scaler = StandardScaler()
    x_tr = scaler.fit_transform(x_train)
    x_te = scaler.transform(x_test)

    estimators: dict[str, object] = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=12, min_samples_leaf=5,
            class_weight="balanced", random_state=seed, n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=400, max_depth=6, learning_rate=0.1,
            random_state=seed, n_jobs=-1,
            eval_metric="logloss",
        ),
    }

    results: dict[str, dict[str, float]] = {}
    for name, est in estimators.items():
        est.fit(x_tr, y_train)
        proba = est.predict_proba(x_te)[:, 1]
        opt, _, _ = threshold_optimized_metrics(y_test, proba)
        results[name] = opt
        logger.info("  %-20s F1=%.4f ROC-AUC=%.4f", name, opt["f1"], opt["roc_auc"])
    return results


# ------------------------------------------------------------------ #
# Reports
# ------------------------------------------------------------------ #


def calibration_curve_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, object]:
    from sklearn.calibration import calibration_curve  # noqa: PLC0415
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=10)
    ece = float(np.mean(np.abs(prob_true - prob_pred)))
    return {
        "expected_calibration_error": round(ece, 4),
        "calibration_bins": [
            {"bin_mean": round(float(p), 3), "fraction_positives": round(float(t), 3)}
            for p, t in zip(prob_pred, prob_true)
        ],
    }


def generate_report(
    opt_metrics: dict[str, float],
    default_metrics: dict[str, float],
    calibration: dict[str, object],
    conf_matrix: np.ndarray,
    class_report: str,
    n_rows: int,
    n_pos: int,
    n_neg: int,
    data_source: str,
    used_smote: bool,
) -> str:
    data_tag = "REAL DATA" if data_source.upper().startswith("REAL") else "SYNTHETIC DATA"
    lines = [
        "# Risk Model — Training Report",
        "",
        f"- **Trained at:** {datetime.now(timezone.utc).isoformat()[:19]} UTC",
        f"- **Data source:** `{data_source}`",
        f"- **Data type:** **{data_tag}**",
        f"- **Training rows:** {n_rows}",
        f"- **Class distribution:** {n_pos} pos ({n_pos/max(1,n_rows)*100:.1f}%), {n_neg} neg ({n_neg/max(1,n_rows)*100:.1f}%)",
        f"- **SMOTE applied:** {used_smote}",
        f"- **Model:** RandomForest (threshold-optimized)",
        "",
        "## Threshold-Optimized Metrics",
        "",
        f"- **Best threshold:** {opt_metrics.get('best_threshold', 0.5):.3f}",
        f"- **Accuracy:** {opt_metrics['accuracy']:.4f}",
        f"- **Precision:** {opt_metrics['precision']:.4f}",
        f"- **Recall:** {opt_metrics['recall']:.4f}",
        f"- **F1 Score:** {opt_metrics['f1']:.4f}",
        f"- **ROC-AUC:** {opt_metrics['roc_auc']:.4f}",
        "",
        "## Default Threshold (0.5) Metrics",
        "",
        f"- **Accuracy:** {default_metrics['accuracy']:.4f}",
        f"- **Precision:** {default_metrics['precision']:.4f}",
        f"- **Recall:** {default_metrics['recall']:.4f}",
        f"- **F1 Score:** {default_metrics['f1']:.4f}",
        "",
        "## Confusion Matrix",
        "",
        "| | Pred Neg | Pred Pos |",
        "|---|---|---|",
        f"| Actual Neg | {int(conf_matrix[0,0])} | {int(conf_matrix[0,1])} |",
        f"| Actual Pos | {int(conf_matrix[1,0])} | {int(conf_matrix[1,1])} |",
        "",
        "## Classification Report",
        "",
        "```",
        class_report,
        "```",
        "",
        "## Calibration",
        "",
        f"- **Expected Calibration Error (ECE):** {calibration.get('expected_calibration_error', 'N/A')}",
        "",
        "| Bin Mean | Fraction Positives |",
        "|----------|-------------------|",
    ]
    for bin_data in calibration.get("calibration_bins", []):
        lines.append(f"| {bin_data['bin_mean']:.3f} | {bin_data['fraction_positives']:.3f} |")

    lines.extend([
        "",
        "## Interpretation",
        "",
        f"- ROC-AUC **{opt_metrics['roc_auc']:.3f}**: {'strong' if opt_metrics['roc_auc'] > 0.8 else 'moderate' if opt_metrics['roc_auc'] > 0.7 else 'weak'} discriminative ability.",
        f"- Optimal threshold **{opt_metrics.get('best_threshold', 0.5):.2f}** gives F1 **{opt_metrics['f1']:.3f}**.",
    ])
    if data_tag == "SYNTHETIC DATA":
        lines.extend([
            "",
            "> ⚠️ **WARNING:** This model was trained on **SYNTHETIC** data.",
            "> Metrics reflect synthetic patterns, not real-world accident risk.",
        ])
    return "\n".join(lines)


# ------------------------------------------------------------------ #
# Main
# ------------------------------------------------------------------ #


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    # ── Load traffic data (for feature merging) ───────────────────────
    traffic_registry = TrafficDatasetRegistry()
    traffic_df, _ = traffic_registry.load(synthetic_fallback=True, synthetic_rows=args.rows, seed=args.seed)

    # ── Load accident data via registry ───────────────────────────────
    registry = AccidentDatasetRegistry()
    df, data_source = registry.load(
        traffic_df,
        synthetic_fallback=not args.kaggle_only,
        synthetic_rows=args.rows,
        seed=args.seed,
    )
    logger.info("Data source: %s, rows: %d", data_source, len(df))

    x = df[RISK_FEATURES].values
    y = df[RISK_TARGET].values
    n_pos = int(y.sum())
    n_neg = int((1 - y).sum())
    logger.info("Class: %d pos (%.1f%%), %d neg (%.1f%%)",
                n_pos, n_pos / len(y) * 100, n_neg, n_neg / len(y) * 100)

    # ── Split ─────────────────────────────────────────────────────────
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=args.seed, stratify=y,
    )
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    # ── SMOTE ─────────────────────────────────────────────────────────
    used_smote = False
    if args.use_smote:
        try:
            x_train_res, y_train_res = apply_smote(x_train_scaled, y_train, args.seed)
            used_smote = True
        except Exception as exc:
            logger.warning("SMOTE failed (%s); proceeding without", exc)
            x_train_res, y_train_res = x_train_scaled, y_train
    else:
        x_train_res, y_train_res = x_train_scaled, y_train

    # ── Benchmark ─────────────────────────────────────────────────────
    logger.info("Benchmarking risk models...")
    benchmark_results: dict[str, dict[str, float]] = {}
    try:
        benchmark_results = benchmark_risk_models(x_train, y_train, x_test, y_test, args.seed)
    except Exception as exc:
        logger.warning("Benchmark failed (%s); continuing", exc)

    # ── Train RF with threshold search ────────────────────────────────
    model = RandomForestClassifier(
        n_estimators=300, max_depth=12, min_samples_leaf=5,
        class_weight="balanced", random_state=args.seed, n_jobs=-1,
    )
    model.fit(x_train_res, y_train_res)
    proba = model.predict_proba(x_test_scaled)[:, 1]
    opt_metrics, default_metrics, best_threshold = threshold_optimized_metrics(y_test, proba)

    y_pred = (proba >= best_threshold).astype(int)
    conf_matrix = confusion_matrix(y_test, y_pred)
    class_report_str = classification_report(y_test, y_pred, zero_division=0)
    calibration = calibration_curve_metrics(y_test, proba)

    # ── Save artifacts ────────────────────────────────────────────────
    joblib.dump(model, args.out_dir / "risk_rf_model.joblib")
    joblib.dump(scaler, args.out_dir / "risk_preprocessing.joblib")

    metrics_payload = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "data_source": data_source,
        "data_type": "REAL" if data_source.upper().startswith("REAL") else "SYNTHETIC",
        "n_rows": len(df),
        "class_distribution": {"positive": n_pos, "negative": n_neg},
        "used_smote": used_smote,
        "threshold_optimized": {k: round(float(v), 4) for k, v in opt_metrics.items()},
        "default_threshold": {k: round(float(v), 4) for k, v in default_metrics.items()},
        "benchmark": {
            name: {k: round(float(v), 4) for k, v in m.items()}
            for name, m in benchmark_results.items()
        },
        "confusion_matrix": conf_matrix.tolist(),
        "calibration": {
            "ece": calibration.get("expected_calibration_error"),
        },
    }
    (args.out_dir / "risk_metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    report = generate_report(
        opt_metrics, default_metrics, calibration, conf_matrix, class_report_str,
        len(df), n_pos, n_neg, data_source, used_smote,
    )
    (DOCS_DIR / "training_report_risk.md").write_text(report, encoding="utf-8")
    logger.info("Training report → docs/training_report_risk.md")

    # ── Append risk benchmark to benchmark_report.md ──────────────────
    if benchmark_results:
        _append_risk_benchmark(benchmark_results, data_source)

    logger.info("Artifacts saved to %s", args.out_dir)

    is_real = data_source.upper().startswith("REAL")
    logger.info("TRAINING OUTPUT: %s", data_source)
    if not is_real:
        logger.warning("⚠️  SYNTHETIC FALLBACK — install kagglehub and configure credentials for real data")


def _append_risk_benchmark(benchmark_results: dict[str, dict[str, float]], data_source: str) -> None:
    """Append risk results to the benchmark report generated by traffic training."""
    path = DOCS_DIR / "benchmark_report.md"
    data_tag = "REAL DATA" if data_source.upper().startswith("REAL") else "SYNTHETIC DATA"

    risk_section = [
        "",
        "## Accident Risk Prediction",
        "",
        f"- **Data source:** `{data_source}`",
        f"- **Data type:** **{data_tag}**",
        "",
        "| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |",
        "|-------|----------|-----------|--------|----|---------|",
    ]
    for name, m in benchmark_results.items():
        risk_section.append(
            f"| {name} | {m.get('accuracy', '-'):.4f} | {m.get('precision', '-'):.4f} "
            f"| {m.get('recall', '-'):.4f} | {m.get('f1', '-'):.4f} | {m.get('roc_auc', '-'):.4f} |"
        )

    try:
        if path.exists():
            existing = path.read_text(encoding="utf-8")
            # Replace or append risk section
            if "## Accident Risk Prediction" in existing:
                existing = existing[:existing.index("## Accident Risk Prediction")]
            path.write_text(existing.strip() + "\n" + "\n".join(risk_section), encoding="utf-8")
        else:
            # Create minimal header
            header = [
                "# Benchmark Report — Model Comparison",
                "",
                f"- **Generated:** {datetime.now(timezone.utc).isoformat()[:19]} UTC",
                "",
            ]
            path.write_text("\n".join(header) + "\n" + "\n".join(risk_section), encoding="utf-8")
        logger.info("Benchmark report updated: %s", path)
    except Exception as exc:
        logger.warning("Could not update benchmark report: %s", exc)


if __name__ == "__main__":
    main()
