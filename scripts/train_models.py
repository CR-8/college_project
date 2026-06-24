"""Train the CityTwin traffic (XGBoost) and risk (RandomForest) models.

Produces the four artifacts the app loads:
    models/traffic_xgb_model.joblib    + models/traffic_preprocessing.joblib
    models/risk_rf_model.joblib        + models/risk_preprocessing.joblib

Data sources
------------
PRIMARY (recommended): the Kaggle datasets named in docs/idea.md. Download and place
the CSVs under ``data/raw/`` then pass their paths:

    Bengaluru traffic:
      https://www.kaggle.com/datasets/preethamgouda/banglore-city-traffic-dataset
    India road accidents:
      https://www.kaggle.com/datasets/khushikyad001/india-road-accident-dataset-predictive-analysis

    python scripts/train_models.py \\
        --traffic-csv data/raw/Banglore_traffic_Dataset.csv \\
        --accidents-csv data/raw/india_road_accident.csv

The adapter functions ``adapt_traffic_csv`` / ``adapt_accidents_csv`` map raw columns
onto the shared feature schema (src/twin/features.py). Column names in public Kaggle
datasets drift, so these adapters are intentionally defensive and may need a one-line
tweak for your exact download — they fall back to synthetic data if the expected
columns are absent.

FALLBACK (default when no CSVs given): a clearly-labelled SYNTHETIC generator so the
pipeline is runnable out of the box and produces valid artifacts. Synthetic models are
fine for wiring/demo but NOT for real analysis — re-run with the Kaggle data for that.

Usage:
    python scripts/train_models.py                 # synthetic, runnable anywhere
    python scripts/train_models.py --traffic-csv ... --accidents-csv ...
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

# Make ``src`` importable when run as a script.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.twin.features import (  # noqa: E402
    RISK_FEATURES,
    RISK_TARGET,
    TRAFFIC_FEATURES,
    TRAFFIC_TARGET,
)
from src.twin.scoring import bpr_congestion_ratio  # noqa: E402

# ── KaggleHub real-data backends ──────────────────────────────────────
try:
    from src.data.traffic_dataset_registry import TrafficDatasetRegistry as _TrafficReg  # noqa: E402
    from src.data.accident_dataset_registry import AccidentDatasetRegistry as _AccidentReg  # noqa: E402
    _HAS_KAGGLE_REGISTRY = True
except ImportError:
    _HAS_KAGGLE_REGISTRY = False

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("train_models")

DEFAULT_OUT_DIR = PROJECT_ROOT / "models"


# --------------------------------------------------------------------------- #
# Synthetic data (fallback)
# --------------------------------------------------------------------------- #
def synthesize_traffic(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Generate a synthetic traffic dataset with realistic diurnal structure."""
    hour = rng.integers(0, 24, n)
    dow = rng.integers(0, 7, n)
    is_weekend = (dow >= 5).astype(float)
    temp = rng.normal(27, 4, n).clip(15, 42)
    precip = (rng.random(n) < 0.2) * rng.exponential(4, n)
    wind = rng.normal(10, 5, n).clip(0, 50)
    free_flow_speed = rng.choice([35, 38, 42, 45], n).astype(float)
    length = rng.uniform(4, 12, n)
    capacity = rng.choice([6000, 7200, 8000], n).astype(float)

    # Two rush peaks, weekend damping, mild rain bump, plus noise.
    morning = np.exp(-((hour - 9) ** 2) / (2 * 1.6**2))
    evening = np.exp(-((hour - 18) ** 2) / (2 * 1.8**2))
    load = 0.18 + 0.64 * np.maximum(morning, evening)
    load = load * np.where(is_weekend > 0, 0.7, 1.0)
    load = load * np.where(precip > 0.5, 1.08, 1.0)
    volume = (capacity * load * rng.normal(1.0, 0.07, n)).clip(0, capacity * 1.2)

    return pd.DataFrame(
        {
            "hour": hour.astype(float),
            "day_of_week": dow.astype(float),
            "is_weekend": is_weekend,
            "temperature_c": temp,
            "precipitation_mm": precip,
            "wind_speed_kmh": wind,
            "free_flow_speed_kmh": free_flow_speed,
            "length_km": length,
            "capacity_vph": capacity,
            TRAFFIC_TARGET: volume,
        }
    )


def synthesize_risk(traffic_df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Derive a synthetic risk dataset from the traffic features."""
    df = traffic_df.copy()
    df["congestion_ratio"] = [
        bpr_congestion_ratio(v, c)
        for v, c in zip(df[TRAFFIC_TARGET], df["capacity_vph"])
    ]
    df[TRAFFIC_TARGET] = df[TRAFFIC_TARGET]  # keep volume column (volume_vph)

    rain_term = (df["precipitation_mm"] / 8.0).clip(0, 1)
    night_term = ((df["hour"] >= 21) | (df["hour"] <= 5)).astype(float)
    congestion_term = ((df["congestion_ratio"] - 1.0) / 1.5).clip(0, 1)
    logit = -1.6 + 2.4 * rain_term + 1.0 * night_term + 1.4 * congestion_term
    prob = 1.0 / (1.0 + np.exp(-logit))
    df[RISK_TARGET] = (rng.random(len(df)) < prob).astype(int)
    return df


# --------------------------------------------------------------------------- #
# Kaggle adapters (primary) — defensive; fall back to synthetic on mismatch.
# --------------------------------------------------------------------------- #
def adapt_traffic_csv(path: Path) -> pd.DataFrame | None:
    """Map a Kaggle Bengaluru-traffic CSV onto ``TRAFFIC_FEATURES`` + target.

    Returns ``None`` if the file/columns can't be adapted (caller uses synthetic).
    Adjust the column mapping below to match your exact download if needed.
    """
    try:
        raw = pd.read_csv(path)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not read %s (%s)", path, exc)
        return None

    cols = {c.lower().strip(): c for c in raw.columns}

    def pick(*names: str) -> str | None:
        for n in names:
            if n in cols:
                return cols[n]
        return None

    def num_col(name: str | None, default: float) -> pd.Series:
        """Numeric Series for column ``name``, or a constant Series if absent.

        Returns a full-length Series so downstream ``.fillna``/``.clip`` always work,
        even when the source CSV lacks the column.
        """
        if name and name in raw.columns:
            return pd.to_numeric(raw[name], errors="coerce").fillna(default)
        return pd.Series(default, index=raw.index, dtype=float)

    vol_col = pick("traffic volume", "volume", "vehicle count", "count")
    if vol_col is None:
        logger.warning("No volume column found in %s; using synthetic traffic", path.name)
        return None

    df = pd.DataFrame(index=raw.index)
    # Time: prefer an explicit datetime column; else hour/day columns.
    dt_col = pick("date", "datetime", "timestamp")
    if dt_col is not None:
        ts = pd.to_datetime(raw[dt_col], errors="coerce")
        df["hour"] = ts.dt.hour.fillna(12).astype(float)
        df["day_of_week"] = ts.dt.dayofweek.fillna(0).astype(float)
    else:
        df["hour"] = num_col(pick("hour", "hour of day"), 12.0)
        df["day_of_week"] = num_col(pick("day", "weekday"), 0.0)
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(float)

    df["temperature_c"] = num_col(pick("temperature", "temp"), 27.0)
    df["precipitation_mm"] = num_col(pick("precipitation", "rain", "rainfall"), 0.0)
    df["wind_speed_kmh"] = num_col(pick("wind", "wind speed"), 8.0)
    df["free_flow_speed_kmh"] = num_col(pick("average speed", "speed"), 40.0).clip(10, 80)
    df["length_km"] = num_col(pick("road length", "length"), 8.0)
    df["capacity_vph"] = num_col(pick("capacity"), 7000.0)
    df[TRAFFIC_TARGET] = pd.to_numeric(raw[vol_col], errors="coerce")

    df = df.dropna(subset=[TRAFFIC_TARGET])
    if len(df) < 200:
        logger.warning("Adapted traffic data too small (%d rows); using synthetic", len(df))
        return None
    logger.info("Adapted %d rows from %s", len(df), path.name)
    return df[TRAFFIC_FEATURES + [TRAFFIC_TARGET]]


def adapt_accidents_csv(path: Path, traffic_df: pd.DataFrame) -> pd.DataFrame | None:
    """Map a Kaggle accidents CSV onto ``RISK_FEATURES`` + target.

    The accidents dataset doesn't share rows with traffic, so we extract temporal
    features from timestamps, merge weather/road conditions, and label severity.
    Falls back to synthetic only when the schema cannot be matched.
    """
    try:
        raw = pd.read_csv(path)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not read %s (%s)", path, exc)
        return None

    if len(raw) < 10:
        logger.warning("Accidents CSV %s has <10 rows; using synthetic", path.name)
        return None

    cols = {c.lower().strip(): c for c in raw.columns}

    def pick(*names: str) -> str | None:
        for n in names:
            if n in cols:
                return cols[n]
        return None

    sev_col = pick("accident severity", "severity", "is_high_risk", "fatal", "casualties")
    if sev_col is None:
        logger.warning("No severity column found in %s; using synthetic risk", path.name)
        return None

    df = pd.DataFrame(index=raw.index)

    # --- Temporal features from datetime column ---
    dt_col = pick("date", "datetime", "timestamp", "accident_date", "time")
    if dt_col is not None:
        ts = pd.to_datetime(raw[dt_col], errors="coerce", dayfirst=True)
        df["hour"] = ts.dt.hour.fillna(12).astype(float)
        df["day_of_week"] = ts.dt.dayofweek.fillna(0).astype(float)
    else:
        df["hour"] = 12.0
        df["day_of_week"] = 0.0
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(float)

    # --- Weather features (optional in accident data) ---
    df["temperature_c"] = _num_col(raw, pick("temperature", "temp"), 27.0)
    df["precipitation_mm"] = _num_col(raw, pick("precipitation", "rain", "rainfall"), 0.0)
    df["wind_speed_kmh"] = _num_col(raw, pick("wind", "wind speed"), 8.0)

    # --- Volume & congestion: merge from traffic baseline if available ---
    if traffic_df is not None and not traffic_df.empty and "hour" in traffic_df.columns:
        traffic_hourly = traffic_df.groupby("hour")[[TRAFFIC_TARGET, "capacity_vph"]].mean().reset_index()
        merged = df.merge(traffic_hourly, on="hour", how="left")
        df["volume_vph"] = merged[TRAFFIC_TARGET].fillna(traffic_df[TRAFFIC_TARGET].median())
        cap = merged["capacity_vph"].fillna(6500.0)
        from src.twin.scoring import bpr_congestion_ratio
        df["congestion_ratio"] = [bpr_congestion_ratio(v, c) for v, c in zip(df["volume_vph"], cap)]
    else:
        df["volume_vph"] = 5000.0
        df["congestion_ratio"] = 1.5
    df["length_km"] = 8.0

    # --- Risk target: binarize severity ---
    sev = pd.to_numeric(raw[sev_col], errors="coerce").fillna(0)
    # Assuming severity coded 0-5+ where >=2 is "high risk"
    threshold = sev.median() if sev.nunique() > 2 else 0.5
    df[RISK_TARGET] = (sev >= threshold).astype(int)

    df = df.dropna(subset=[RISK_TARGET])
    if len(df) < 50:
        logger.warning("Adapted accident data too small (%d rows); using synthetic", len(df))
        return None

    logger.info(
        "Adapted %d accident rows from %s (severity column: %s, threshold: %.2f)",
        len(df), path.name, sev_col, threshold,
    )
    return df[RISK_FEATURES + [RISK_TARGET]]


def _num_col(raw: pd.DataFrame, col_name: str | None, default: float) -> pd.Series:
    """Helper: return numeric series or constant default."""
    if col_name and col_name in raw.columns:
        return pd.to_numeric(raw[col_name], errors="coerce").fillna(default)
    return pd.Series(default, index=raw.index, dtype=float)


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def train_traffic(df: pd.DataFrame, out_dir: Path) -> dict:
    """Train + save the XGBoost traffic model and its scaler. Returns metrics."""
    x = df[TRAFFIC_FEATURES]
    y = df[TRAFFIC_TARGET]
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

    scaler = StandardScaler().fit(x_train)
    model = XGBRegressor(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(scaler.transform(x_train), y_train)

    pred = model.predict(scaler.transform(x_test))
    metrics = {
        "mae": float(mean_absolute_error(y_test, pred)),
        "r2": float(r2_score(y_test, pred)),
        "n_rows": int(len(df)),
    }
    joblib.dump(model, out_dir / "traffic_xgb_model.joblib")
    joblib.dump(scaler, out_dir / "traffic_preprocessing.joblib")
    logger.info("Traffic model: MAE=%.1f vph, R2=%.3f", metrics["mae"], metrics["r2"])
    return metrics


def train_risk(df: pd.DataFrame, out_dir: Path) -> dict:
    """Train + save the RandomForest risk model and its scaler. Returns metrics."""
    x = df[RISK_FEATURES]
    y = df[RISK_TARGET]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler().fit(x_train)
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(scaler.transform(x_train), y_train)

    proba = model.predict_proba(scaler.transform(x_test))[:, 1]
    metrics = {
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "positive_rate": float(y.mean()),
        "n_rows": int(len(df)),
    }
    joblib.dump(model, out_dir / "risk_rf_model.joblib")
    joblib.dump(scaler, out_dir / "risk_preprocessing.joblib")
    logger.info("Risk model: ROC-AUC=%.3f (pos rate %.2f)", metrics["roc_auc"], metrics["positive_rate"])
    return metrics


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description="Train CityTwin traffic + risk models.")
    p.add_argument("--traffic-csv", type=Path, default=None, help="Kaggle traffic CSV.")
    p.add_argument("--accidents-csv", type=Path, default=None, help="Kaggle accidents CSV.")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Artifact output dir.")
    p.add_argument("--rows", type=int, default=20000, help="Synthetic row count.")
    p.add_argument("--seed", type=int, default=42, help="RNG seed for synthetic data.")
    p.add_argument("--kaggle", action="store_true", help="Auto-download real datasets via KaggleHub (preferred).")
    p.add_argument("--kaggle-only", action="store_true", help="Fail if KaggleHub dataset unavailable.")
    return p.parse_args()


def main() -> None:
    """Train both models from the best available data and save artifacts."""
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    use_kagglehub = args.kaggle or args.kaggle_only

    # --- Traffic data: KaggleHub (preferred), then Kaggle CSV, else synthetic ---
    traffic_df = None
    data_source = "synthetic_csv"
    if use_kagglehub and _HAS_KAGGLE_REGISTRY:
        try:
            registry = _TrafficReg()
            traffic_df, data_source = registry.load(
                synthetic_fallback=not args.kaggle_only,
                synthetic_rows=args.rows,
                seed=args.seed,
            )
            logger.info("KaggleHub traffic: %s (%d rows)", data_source, len(traffic_df))
        except Exception as exc:
            logger.warning("KaggleHub traffic failed (%s); trying CSV fallback", exc)
            traffic_df = None
    if traffic_df is None and args.traffic_csv and args.traffic_csv.exists():
        traffic_df = adapt_traffic_csv(args.traffic_csv)
        if traffic_df is not None:
            data_source = "kaggle_csv"
    if traffic_df is None:
        logger.warning("Using SYNTHETIC traffic data (demo only -- not real analysis).")
        traffic_df = synthesize_traffic(args.rows, rng)
        data_source = "synthetic"
    is_traffic_real = data_source.upper().startswith("REAL") or data_source in ("kaggle_csv", "kaggle")

    # --- Risk data: KaggleHub (preferred), then Kaggle CSV, else synthetic ---
    risk_df = None
    risk_source = "synthetic"
    if use_kagglehub and _HAS_KAGGLE_REGISTRY:
        try:
            accident_reg = _AccidentReg()
            risk_df, risk_source = accident_reg.load(
                traffic_df,
                synthetic_fallback=not args.kaggle_only,
                synthetic_rows=args.rows,
                seed=args.seed,
            )
            logger.info("KaggleHub risk: %s (%d rows)", risk_source, len(risk_df))
        except Exception as exc:
            logger.warning("KaggleHub risk failed (%s); trying CSV fallback", exc)
            risk_df = None
    if risk_df is None and args.accidents_csv and args.accidents_csv.exists():
        risk_df = adapt_accidents_csv(args.accidents_csv, traffic_df)
        if risk_df is not None:
            risk_source = "kaggle_csv"
    if risk_df is None:
        risk_df = synthesize_risk(synthesize_traffic(args.rows, rng), rng)
        risk_source = "synthetic"

    traffic_metrics = train_traffic(traffic_df, args.out_dir)
    risk_metrics = train_risk(risk_df, args.out_dir)

    metadata = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "data_source": data_source,
        "risk_data_source": risk_source,
        "traffic_features": TRAFFIC_FEATURES,
        "risk_features": RISK_FEATURES,
        "traffic_metrics": traffic_metrics,
        "risk_metrics": risk_metrics,
    }
    (args.out_dir / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    logger.info("Saved artifacts to %s", args.out_dir)
    logger.info("TRAFFIC SOURCE: %s", data_source)
    logger.info("RISK SOURCE: %s", risk_source)
    if not is_traffic_real and "synthetic" in data_source:
        logger.warning(
            "Models trained on SYNTHETIC data. Use --kaggle for KaggleHub auto-download "
            "or --traffic-csv/--accidents-csv for local CSV files."
        )


if __name__ == "__main__":
    main()
