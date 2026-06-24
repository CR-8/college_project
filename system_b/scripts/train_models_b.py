"""Train the System B models and export cleaned datasets.

Produces two artifacts the dashboard/integration layer loads:
    models/maintenance_cost_model.joblib   (regression: best of LinReg/RF/XGB)
    models/vehicle_health_model.joblib     (classification: best of RF/XGB)
plus models/system_b_model_metadata.json and CSV exports under data/processed/.

Data sources
------------
* **Maintenance cost** is always trained on a SYNTHETIC cost target — the real Airtable
  base has no cost field — using features that *do* exist for real vehicles, so the model
  can be applied to live data.
* **Vehicle health** is trained on the assembled health label: the real ``Vehicle
  Condition`` when Airtable has enough rows, otherwise synthetic. ``--source`` controls
  where the fleet (for health + exports) is read from.

Usage:
    python -m system_b.scripts.train_models_b                  # auto (synthetic if no key)
    python -m system_b.scripts.train_models_b --source airtable
    python -m system_b.scripts.train_models_b --rows 2000 --cost-rows 6000 --seed 7
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import joblib

# Make the project root importable when run as a script.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from system_b.config import get_airtable_token, load_config  # noqa: E402
from system_b.data.airtable_client import AirtableClient  # noqa: E402
from system_b.data.export import export_datasets, export_frame  # noqa: E402
from system_b.data.repository import VehicleRepository  # noqa: E402
from system_b.data.synthetic import generate_maintenance_training  # noqa: E402
from system_b.ml.features import build_health_dataset, prepare_maintenance_features  # noqa: E402
from system_b.ml.health_model import train_health_model  # noqa: E402
from system_b.ml.maintenance_model import train_maintenance_model  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("train_models_b")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description="Train System B models + export datasets.")
    p.add_argument("--source", choices=["auto", "airtable", "synthetic"], default="auto")
    p.add_argument("--rows", type=int, default=1500, help="Synthetic vehicle count (fleet).")
    p.add_argument("--cost-rows", type=int, default=5000, help="Synthetic maintenance-cost rows.")
    p.add_argument("--seed", type=int, default=42, help="RNG seed.")
    p.add_argument("--export-dir", type=Path, default=PROJECT_ROOT / "data" / "processed")
    return p.parse_args()


def main() -> None:
    """Load data, train both models, save artifacts + metadata + CSV exports."""
    args = parse_args()
    config = load_config()

    client: AirtableClient | None = None
    if args.source in ("auto", "airtable"):
        client = AirtableClient(
            base_id=config.airtable.base_id,
            token=get_airtable_token(),
            api_url=config.airtable.api_url,
            timeout_s=config.airtable.timeout_s,
            page_size=config.airtable.page_size,
        )
        if args.source == "airtable" and not client.is_configured:
            logger.error("--source airtable but no Airtable token is set.")
            sys.exit(2)

    repo = VehicleRepository(config, client)
    dataset = repo.load(allow_synthetic=args.source != "airtable", n_synthetic=args.rows)
    logger.info(
        "Loaded data source=%s vehicles=%d usage=%d",
        dataset.source, len(dataset.vehicles), len(dataset.usage),
    )
    if dataset.note:
        logger.warning("Data note: %s", dataset.note)

    out_dir = Path(config.models.maintenance_cost_path).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    metadata: dict = {"fleet_source": dataset.source}

    # --- Maintenance cost (always synthetic target) ---
    logger.info("Training maintenance-cost regressor (synthetic cost target)...")
    x_cost_raw, y_cost = generate_maintenance_training(args.cost_rows, seed=args.seed)
    x_cost = prepare_maintenance_features(x_cost_raw)
    cost_art = train_maintenance_model(x_cost, y_cost, seed=args.seed, data_source="synthetic")
    joblib.dump(cost_art, config.models.maintenance_cost_path)
    metadata["maintenance"] = {k: cost_art[k] for k in ("model_name", "metrics", "leaderboard", "n_rows")}
    logger.info("Saved %s", config.models.maintenance_cost_path)

    # --- Vehicle health (real labels when available) ---
    logger.info("Training vehicle-health classifier (labels source=%s)...", dataset.source)
    x_health, y_health = build_health_dataset(dataset)
    health_art = train_health_model(x_health, y_health, seed=args.seed, data_source=dataset.source)
    joblib.dump(health_art, config.models.vehicle_health_path)
    metadata["health"] = {
        k: health_art[k] for k in ("model_name", "metrics", "leaderboard", "classes", "n_rows")
    }
    logger.info("Saved %s", config.models.vehicle_health_path)

    # --- Metadata + dataset exports ---
    Path(config.models.metadata_path).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    export_datasets(dataset, args.export_dir)
    export_frame(x_cost.assign(maintenance_cost=y_cost), args.export_dir / "maintenance_training.csv")
    export_frame(x_health.assign(health_status=y_health), args.export_dir / "health_training.csv")
    logger.info("Exported cleaned datasets to %s", args.export_dir)

    if dataset.source == "synthetic":
        logger.warning(
            "Health model trained on SYNTHETIC labels (only a few real records). "
            "Re-run with --source airtable once your base has more Usage Logs."
        )


if __name__ == "__main__":
    main()
