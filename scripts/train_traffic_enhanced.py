"""Enhanced traffic model training — KaggleHub real data, benchmark comparison, SHAP.

Usage:
    python scripts/train_traffic_enhanced.py
    python scripts/train_traffic_enhanced.py --kaggle-only   # fail if no KaggleHub

Sources tried in order:
    1. METR-LA (LA highway sensors)
    2. Traffic Volume Dataset (I-94, Minneapolis)
    3. Traffic Prediction Dataset
    4. India Traffic Dataset (Bangalore)
    5. Synthetic fallback

Output:
    REAL_DATA:<Dataset Name>
    or
    SYNTHETIC_FALLBACK

Artifacts:
    models/traffic_xgb_model.joblib
    models/traffic_preprocessing.joblib
    models/traffic_metrics.json
    docs/training_report_traffic.md
    docs/benchmark_report.md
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
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyRegressor
from xgboost import XGBRegressor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.traffic_dataset_registry import TrafficDatasetRegistry, SOURCE_TAG_FALLBACK  # noqa: E402
from src.twin.features import TRAFFIC_FEATURES, TRAFFIC_TARGET  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("train_traffic_enhanced")

DEFAULT_OUT_DIR = PROJECT_ROOT / "models"
DOCS_DIR = PROJECT_ROOT / "docs"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train enhanced traffic model with real Kaggle data")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory")
    p.add_argument("--rows", type=int, default=20000, help="Synthetic row count")
    p.add_argument("--seed", type=int, default=42, help="RNG seed")
    p.add_argument("--n-splits", type=int, default=5, help="TimeSeriesSplit n_splits")
    p.add_argument("--kaggle-only", action="store_true", help="Fail if no KaggleHub dataset available")
    return p.parse_args()


# ------------------------------------------------------------------ #
# Walk-forward validation
# ------------------------------------------------------------------ #


def walk_forward_validation(
    model, scaler: StandardScaler,
    x: pd.DataFrame, y: pd.Series, n_splits: int,
) -> dict[str, list[float]]:
    tscv = TimeSeriesSplit(n_splits=n_splits)
    metrics: dict[str, list[float]] = {"mae": [], "rmse": [], "mape": [], "r2": [], "n_test": []}
    for fold, (train_idx, test_idx) in enumerate(tscv.split(x)):
        x_train, x_test = x.iloc[train_idx], x.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        x_train_scaled = scaler.fit_transform(x_train)
        x_test_scaled = scaler.transform(x_test)
        model.fit(x_train_scaled, y_train)
        preds = model.predict(x_test_scaled)
        metrics["mae"].append(float(mean_absolute_error(y_test, preds)))
        metrics["rmse"].append(float(np.sqrt(((y_test - preds) ** 2).mean())))
        metrics["mape"].append(float(mean_absolute_percentage_error(y_test, preds) * 100))
        metrics["r2"].append(float(r2_score(y_test, preds)))
        metrics["n_test"].append(int(len(y_test)))
        logger.info(
            "  Fold %d: MAE=%.1f, RMSE=%.1f, MAPE=%.1f%%, R²=%.4f (n=%d)",
            fold + 1, metrics["mae"][-1], metrics["rmse"][-1],
            metrics["mape"][-1], metrics["r2"][-1], metrics["n_test"][-1],
        )
    return metrics


# ------------------------------------------------------------------ #
# Benchmark: train multiple models on the same split
# ------------------------------------------------------------------ #


def benchmark_models(
    x_train: pd.DataFrame, y_train: pd.Series,
    x_test: pd.DataFrame, y_test: pd.Series,
    seed: int,
) -> dict[str, dict[str, float]]:
    """Train multiple regressors and compare on a common hold-out set.

    Returns {model_name: {mae, rmse, mape, r2}}.
    """
    scaler = StandardScaler()
    x_tr = scaler.fit_transform(x_train)
    x_te = scaler.transform(x_test)

    estimators: dict[str, object] = {
        "Mean Baseline": DummyRegressor(strategy="mean"),
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=12, random_state=seed, n_jobs=-1,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=400, max_depth=6, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9,
            random_state=seed, n_jobs=-1,
        ),
    }

    results: dict[str, dict[str, float]] = {}
    for name, est in estimators.items():
        est.fit(x_tr, y_train)
        preds = est.predict(x_te)
        results[name] = {
            "mae": round(float(mean_absolute_error(y_test, preds)), 2),
            "rmse": round(float(np.sqrt(((y_test - preds) ** 2).mean())), 2),
            "mape": round(float(mean_absolute_percentage_error(y_test, preds) * 100), 2),
            "r2": round(float(r2_score(y_test, preds)), 4),
        }
        logger.info("  %-20s MAE=%.1f R²=%.4f", name, results[name]["mae"], results[name]["r2"])
    return results


# ------------------------------------------------------------------ #
# SHAP
# ------------------------------------------------------------------ #


def compute_shap_importance(model, x_test: np.ndarray, feature_names: list[str]) -> dict[str, float]:
    try:
        import shap  # noqa: PLC0415
    except ImportError:
        logger.warning("shap not installed; skipping SHAP (pip install shap)")
        return {}
    explainer = shap.Explainer(model, x_test)
    shap_values = explainer(x_test)
    mean_shap = np.abs(shap_values.values).mean(axis=0)
    return dict(zip(feature_names, [float(v) for v in mean_shap]))


# ------------------------------------------------------------------ #
# Reports
# ------------------------------------------------------------------ #


def generate_report(
    metrics: dict[str, list[float]],
    holdout: dict[str, float],
    benchmark: dict[str, dict[str, float]] | None,
    feat_importance: dict[str, float],
    shap_importance: dict[str, float],
    n_rows: int,
    data_source: str,
    hyperparams: dict[str, object],
) -> str:
    cv_mae = float(np.mean(metrics["mae"]))
    cv_r2 = float(np.mean(metrics["r2"]))
    cv_mape = float(np.mean(metrics["mape"]))
    data_tag = "REAL DATA" if data_source.upper().startswith("REAL") else "SYNTHETIC DATA"

    lines = [
        "# Traffic Model — Training Report",
        "",
        f"- **Trained at:** {datetime.now(timezone.utc).isoformat()[:19]} UTC",
        f"- **Data source:** `{data_source}`",
        f"- **Data type:** **{data_tag}**",
        f"- **Training rows:** {n_rows}",
        f"- **TimeSeriesSplit folds:** {len(metrics['mae'])}",
        f"- **Model:** XGBoost Regressor",
        "",
        "## Hyperparameters",
        "",
    ]
    for k, v in hyperparams.items():
        lines.append(f"- **{k}:** `{v}`")

    lines.extend([
        "",
        "## Walk-Forward Cross-Validation",
        "",
        "| Fold | MAE (vph) | RMSE (vph) | MAPE (%) | R² | Test Size |",
        "|------|-----------|------------|----------|----|-----------|",
    ])
    for i in range(len(metrics["mae"])):
        lines.append(
            f"| {i+1} | {metrics['mae'][i]:.1f} | {metrics['rmse'][i]:.1f} "
            f"| {metrics['mape'][i]:.1f} | {metrics['r2'][i]:.4f} | {metrics['n_test'][i]} |"
        )
    lines.extend([
        "",
        "### Cross-Validation Averages",
        "",
        f"- **Mean MAE:** {cv_mae:.1f} vehicles/hour",
        f"- **Mean RMSE:** {float(np.mean(metrics['rmse'])):.1f} vehicles/hour",
        f"- **Mean MAPE:** {cv_mape:.1f}%",
        f"- **Mean R²:** {cv_r2:.4f}",
        "",
        "## Hold-Out Test Performance",
        "",
        f"- **MAE:** {holdout.get('mae', 0):.1f} vph",
        f"- **RMSE:** {holdout.get('rmse', 0):.1f} vph",
        f"- **MAPE:** {holdout.get('mape', 0):.1f}%",
        f"- **R²:** {holdout.get('r2', 0):.4f}",
        "",
    ])

    if benchmark:
        lines.extend([
            "## Benchmark: Model Comparison",
            "",
            "| Model | MAE (vph) | RMSE (vph) | MAPE (%) | R² |",
            "|-------|-----------|------------|----------|----|",
        ])
        for name, m in benchmark.items():
            lines.append(f"| {name} | {m['mae']} | {m['rmse']} | {m['mape']} | {m['r2']} |")
        lines.append("")

    if feat_importance:
        lines.extend(["## Feature Importance (XGBoost intrinsic)", "", "| Feature | Importance |", "|---------|-----------|"])
        sorted_feat = sorted(feat_importance.items(), key=lambda x: -x[1])
        for name, imp in sorted_feat:
            lines.append(f"| {name} | {imp:.4f} |")

    if shap_importance:
        lines.extend(["", "## SHAP Feature Importance (Mean |SHAP|)", "", "| Feature | Mean |SHAP| |", "|---------|-----------|"])
        sorted_shap = sorted(shap_importance.items(), key=lambda x: -x[1])
        for name, imp in sorted_shap:
            lines.append(f"| {name} | {imp:.4f} |")

    lines.extend([
        "",
        "## Interpretation",
        "",
        f"- The XGBoost model explains **{cv_r2*100:.1f}%** of traffic volume variance (CV).",
        f"- Average prediction error: **±{cv_mae:.0f} vehicles/hour**.",
    ])

    if data_tag == "SYNTHETIC DATA":
        lines.extend([
            "",
            "> ⚠️ **WARNING:** This model was trained on **SYNTHETIC** data.",
            "> All metrics are on synthetic patterns, not real-world traffic.",
            "> Metrics here are NOT comparable to published results.",
        ])

    return "\n".join(lines)


def generate_benchmark_report(
    traffic_results: dict[str, dict[str, float]],
    risk_results: dict[str, dict[str, float]] | None,
    data_source_traffic: str,
    data_source_risk: str | None,
) -> str:
    lines = [
        "# Benchmark Report — Model Comparison",
        "",
        f"- **Generated:** {datetime.now(timezone.utc).isoformat()[:19]} UTC",
        "",
    ]

    # Traffic
    traffic_tag = "REAL DATA" if data_source_traffic.upper().startswith("REAL") else "SYNTHETIC DATA"
    lines.extend([
        "## Traffic Volume Prediction",
        "",
        f"- **Data source:** `{data_source_traffic}`",
        f"- **Data type:** **{traffic_tag}**",
        "",
        "| Model | MAE (vph) | RMSE (vph) | MAPE (%) | R² |",
        "|-------|-----------|------------|----------|----|",
    ])
    for name, m in traffic_results.items():
        lines.append(f"| {name} | {m['mae']} | {m['rmse']} | {m['mape']} | {m['r2']} |")

    # Risk
    if risk_results:
        risk_tag = "REAL DATA" if data_source_risk and data_source_risk.upper().startswith("REAL") else "SYNTHETIC DATA"
        lines.extend([
            "",
            "## Accident Risk Prediction",
            "",
            f"- **Data source:** `{data_source_risk or 'N/A'}`",
            f"- **Data type:** **{risk_tag}**",
            "",
            "| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |",
            "|-------|----------|-----------|--------|----|---------|",
        ])
        for name, m in risk_results.items():
            lines.append(
                f"| {name} | {m.get('accuracy', '-'):.4f} | {m.get('precision', '-'):.4f} "
                f"| {m.get('recall', '-'):.4f} | {m.get('f1', '-'):.4f} | {m.get('roc_auc', '-'):.4f} |"
            )

    lines.extend([
        "",
        "---",
        "",
        "**Note:** Metrics marked `REAL DATA` are from KaggleHub datasets and",
        "reflect real-world performance. Metrics marked `SYNTHETIC DATA` are from",
        "procedurally generated data and are for demonstration only.",
    ])
    return "\n".join(lines)


# ------------------------------------------------------------------ #
# Main
# ------------------------------------------------------------------ #


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    # ── Load data via registry ────────────────────────────────────────
    registry = TrafficDatasetRegistry()
    df, data_source = registry.load(
        synthetic_fallback=not args.kaggle_only,
        synthetic_rows=args.rows,
        seed=args.seed,
    )
    logger.info("Data source: %s, rows: %d", data_source, len(df))

    x = df[TRAFFIC_FEATURES].values
    y = df[TRAFFIC_TARGET].values

    # ── Train/Test split (80/20 temporal) ─────────────────────────────
    split_idx = int(len(df) * 0.8)
    x_train, x_test = x[:split_idx], x[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    # ── Model definition ──────────────────────────────────────────────
    hyperparams = {
        "n_estimators": 400, "max_depth": 6, "learning_rate": 0.05,
        "subsample": 0.9, "colsample_bytree": 0.9, "random_state": args.seed,
        "n_jobs": -1,
    }
    model = XGBRegressor(**hyperparams)
    scaler = StandardScaler()

    x_train_df = pd.DataFrame(x_train, columns=TRAFFIC_FEATURES)
    x_test_df = pd.DataFrame(x_test, columns=TRAFFIC_FEATURES)

    # ── Walk-forward CV ───────────────────────────────────────────────
    logger.info("Walk-forward validation (%d splits)...", args.n_splits)
    cv_metrics = walk_forward_validation(
        model, scaler,
        pd.DataFrame(x, columns=TRAFFIC_FEATURES),
        pd.Series(y),
        args.n_splits,
    )

    # ── Benchmark all models ──────────────────────────────────────────
    logger.info("Benchmarking models...")
    benchmark_results = benchmark_models(
        x_train_df, pd.Series(y_train),
        x_test_df, pd.Series(y_test),
        args.seed,
    )

    # ── Final XGBoost training ────────────────────────────────────────
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    model = XGBRegressor(**hyperparams)
    model.fit(x_train_scaled, y_train)
    x_test_scaled = scaler.transform(x_test)
    preds = model.predict(x_test_scaled)

    holdout = {
        "mae": float(mean_absolute_error(y_test, preds)),
        "rmse": float(np.sqrt(((y_test - preds) ** 2).mean())),
        "mape": float(mean_absolute_percentage_error(y_test, preds) * 100),
        "r2": float(r2_score(y_test, preds)),
    }
    logger.info("Hold-out: MAE=%.1f, RMSE=%.1f, MAPE=%.1f%%, R²=%.4f",
                holdout["mae"], holdout["rmse"], holdout["mape"], holdout["r2"])

    feat_importance = dict(zip(TRAFFIC_FEATURES, [float(v) for v in model.feature_importances_]))
    shap_importance = compute_shap_importance(model, x_test_scaled, TRAFFIC_FEATURES)

    # ── Save artifacts ────────────────────────────────────────────────
    joblib.dump(model, args.out_dir / "traffic_xgb_model.joblib")
    joblib.dump(scaler, args.out_dir / "traffic_preprocessing.joblib")

    metrics_payload = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "data_source": data_source,
        "data_type": "REAL" if data_source.upper().startswith("REAL") else "SYNTHETIC",
        "n_rows": len(df),
        "hyperparams": hyperparams,
        "cross_validation": {
            "n_splits": args.n_splits,
            "per_fold": {
                "mae": [round(v, 2) for v in cv_metrics["mae"]],
                "rmse": [round(v, 2) for v in cv_metrics["rmse"]],
                "mape": [round(v, 2) for v in cv_metrics["mape"]],
                "r2": [round(v, 4) for v in cv_metrics["r2"]],
            },
            "mean_mae": round(float(np.mean(cv_metrics["mae"])), 2),
            "mean_rmse": round(float(np.mean(cv_metrics["rmse"])), 2),
            "mean_mape": round(float(np.mean(cv_metrics["mape"])), 2),
            "mean_r2": round(float(np.mean(cv_metrics["r2"])), 4),
        },
        "holdout_test": {k: round(float(v), 4) for k, v in holdout.items()},
        "benchmark": {
            name: {k: round(float(v), 4) for k, v in m.items()}
            for name, m in benchmark_results.items()
        },
        "feature_importance": {k: round(float(v), 4) for k, v in feat_importance.items()},
        "shap_importance": {k: round(float(v), 4) for k, v in shap_importance.items()},
    }
    (args.out_dir / "traffic_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )

    # ── Reports ───────────────────────────────────────────────────────
    report = generate_report(
        cv_metrics, holdout, benchmark_results, feat_importance, shap_importance,
        len(df), data_source, hyperparams,
    )
    (DOCS_DIR / "training_report_traffic.md").write_text(report, encoding="utf-8")
    logger.info("Training report → docs/training_report_traffic.md")

    benchmark_report = generate_benchmark_report(benchmark_results, None, data_source, None)
    (DOCS_DIR / "benchmark_report.md").write_text(benchmark_report, encoding="utf-8")
    logger.info("Benchmark report → docs/benchmark_report.md")

    logger.info("Artifacts saved to %s", args.out_dir)

    is_real = data_source.upper().startswith("REAL")
    logger.info("TRAINING OUTPUT: %s", data_source)
    if not is_real:
        logger.warning("⚠️  SYNTHETIC FALLBACK — install kagglehub and configure credentials for real data")


if __name__ == "__main__":
    main()
