"""Synthetic data generator for System B, aligned to the real Airtable vocabulary.

Produces a fake fleet shaped like the cleaned real data — a ``vehicles`` frame and a
``usage`` frame (linked by registration number) whose ``vehicle_condition`` values use
the base's own labels — so the repository's assembly/enrichment path is identical for
synthetic and real data. Also provides a stand-alone synthetic *maintenance-cost*
training set (the real base has no cost field, so the regressor is trained synthetically
and applied to real vehicle features). Clearly demo-only; wire up Airtable for real use.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from system_b.core.derived import HealthThresholds, rule_based_health
from system_b.core.schemas import FuelType

# vehicle_type -> (base monthly km, base service cost INR). Keys match the base's
# "Vehicle Type" single-select options.
TYPE_PROFILE: dict[str, tuple[float, float]] = {
    "Two-Wheeler": (600, 1200),
    "Motorcycle": (700, 1400),
    "Three-Wheeler": (2200, 2200),
    "Auto Rickshaw": (2500, 2300),
    "E-Rickshaw": (1800, 1500),
    "Hatchback": (1000, 3200),
    "Sedan": (1300, 4200),
    "SUV": (1500, 5500),
    "LMV": (1400, 4000),
    "LGV": (3500, 7000),
    "HGV": (6000, 16000),
    "Bus": (5000, 13000),
    "Truck": (5500, 15000),
    "Mini Truck": (3000, 6000),
    "Taxi/Cab": (3500, 5000),
}
_TRANSPORT_TYPES = {
    "Three-Wheeler", "Auto Rickshaw", "E-Rickshaw", "LGV", "HGV", "Bus",
    "Truck", "Mini Truck", "Taxi/Cab",
}
_FUEL_FACTOR = {
    FuelType.PETROL.value: 1.00, FuelType.DIESEL.value: 1.12, FuelType.CNG.value: 0.90,
    FuelType.ELECTRIC.value: 0.70, FuelType.HYBRID.value: 0.95,
}
_STATES = ["KA", "MH", "DL", "TN", "AP", "GJ", "RJ", "UP", "WB", "KL"]
_LETTERS = np.array(list("ABCDEFGHJKLMNPQRSTUVWXYZ"))
_MAKERS = ["Tata", "Maruti", "Hyundai", "Mahindra", "Toyota", "Honda", "Ashok Leyland", "Bajaj", "TVS"]
_ISSUE_POOL = ["None", "Engine", "Brakes", "Tyres", "Electrical", "AC/Cooling", "Low oil level"]


def _random_registration(rng: np.random.Generator, used: set[str]) -> str:
    """Generate a unique, format-valid Indian registration number."""
    while True:
        reg = (
            f"{rng.choice(_STATES)}{int(rng.integers(1, 40)):02d}"
            f"{''.join(rng.choice(_LETTERS, size=2))}{int(rng.integers(1, 9999)):04d}"
        )
        if reg not in used:
            used.add(reg)
            return reg


def _condition_label(rule_label: str, rng: np.random.Generator) -> str:
    """Map a rule-based health label to a raw Vehicle-Condition string, with noise."""
    base = {
        "GOOD": "GOOD",
        "NEEDS_SERVICE": str(rng.choice(["NEEDS-SERVICE", "Needs Attention", "Fair"])),
        "CRITICAL": "CRITICAL",
    }[rule_label]
    if rng.random() < 0.10:  # 10% label noise so the classifier isn't trivial
        base = str(rng.choice(["GOOD", "Fair", "NEEDS-SERVICE", "CRITICAL"]))
    return base


def generate_fleet(
    n_vehicles: int = 400, *, seed: int = 42, today: date | None = None
) -> dict[str, pd.DataFrame]:
    """Generate a synthetic ``vehicles`` + ``usage`` pair matching the cleaned schema."""
    rng = np.random.default_rng(seed)
    today = today or date.today()
    thresholds = HealthThresholds()
    used: set[str] = set()
    vehicles: list[dict] = []
    usage: list[dict] = []
    types = list(TYPE_PROFILE)

    for _ in range(n_vehicles):
        reg = _random_registration(rng, used)
        vtype = str(rng.choice(types))
        base_monthly, _ = TYPE_PROFILE[vtype]
        if vtype == "E-Rickshaw":
            fuel = FuelType.ELECTRIC.value
        else:
            fuel = str(rng.choice([f.value for f in FuelType if f != FuelType.ELECTRIC]))
        category = (
            str(rng.choice(["Transport", "Commercial"]))
            if vtype in _TRANSPORT_TYPES
            else str(rng.choice(["Private", "Non-Transport"]))
        )

        age_years = float(rng.uniform(0.4, 18.0))
        reg_date = today - timedelta(days=int(age_years * 365.25))
        monthly_km = float(base_monthly * rng.uniform(0.6, 1.5))
        odometer = float(monthly_km * age_years * 12 * rng.uniform(0.8, 1.15))
        service_freq = int(rng.choice([120, 180, 270, 365]))
        days_since_service = int(rng.uniform(10, service_freq * 2.4))
        last_service_date = today - timedelta(days=days_since_service)

        ins_expiry = today + timedelta(days=int(rng.uniform(-120, 365)))
        puc_expiry = today + timedelta(days=int(rng.uniform(-90, 180)))
        fit_expiry = today + timedelta(days=int(rng.uniform(-200, 900)))
        permit_expiry = today + timedelta(days=int(rng.uniform(-150, 1200)))

        rule_label = rule_based_health(
            age_years=age_years,
            odometer_km=odometer,
            days_since_service=days_since_service,
            service_frequency_days=service_freq,
            remaining_insurance_days=(ins_expiry - today).days,
            remaining_puc_days=(puc_expiry - today).days,
            thresholds=thresholds,
        )

        # Usage logs: monthly snapshots back from today; latest carries the condition.
        n_logs = int(rng.integers(3, 8))
        odo_cursor = odometer
        for m in range(n_logs):
            log_date = today - timedelta(days=30 * m)
            dist = float(monthly_km * rng.uniform(0.7, 1.3))
            fuel_used = 0.0 if fuel == FuelType.ELECTRIC.value else float(dist / rng.uniform(8, 22))
            cond = _condition_label(rule_label, rng) if m == 0 else str(rng.choice(["GOOD", "Fair", "Good"]))
            usage.append(
                {
                    "log_id": f"{len(usage) + 1}",
                    "registration_number": reg,
                    "vehicle_link_ids": None,
                    "log_date": log_date.isoformat(),
                    "odometer_reading": round(odo_cursor, 1),
                    "distance_travelled": round(dist, 1),
                    "average_speed": round(float(rng.uniform(25, 70)), 1),
                    "fuel_consumed": round(fuel_used, 2),
                    "last_servicing_date": last_service_date.isoformat(),
                    "servicing_odometer": round(odometer * 0.9, 1),
                    "reported_issues": [str(rng.choice(_ISSUE_POOL))],
                    "vehicle_condition": cond,
                }
            )
            odo_cursor = max(0.0, odo_cursor - dist)

        vehicles.append(
            {
                "registration_number": reg,
                "airtable_id": f"recSYN{len(vehicles):06d}",
                "owner_name": f"Owner {reg[-4:]}",
                "owner_mobile": f"9{int(rng.integers(100000000, 999999999))}",
                "registration_date": reg_date.isoformat(),
                "vehicle_category": category,
                "vehicle_type": vtype,
                "rto": f"{rng.choice(_STATES)} RTO",
                "manufacturer": str(rng.choice(_MAKERS)),
                "model_name": f"Model-{int(rng.integers(1, 30))}",
                "manufacturing_year": reg_date.year,
                "fuel_type": fuel,
                "cubic_capacity_cc": int(rng.choice([100, 125, 150, 800, 1200, 1500, 2000, 3000])),
                "seating_capacity": int(rng.choice([2, 4, 5, 7, 18, 40])),
                "color": str(rng.choice(["White", "Grey", "Black", "Red", "Blue", "Silver"])),
                "fitness_certificate_expiry": fit_expiry.isoformat(),
                "puc_expiry_date": puc_expiry.isoformat(),
                "insurance_expiry_date": ins_expiry.isoformat(),
                "insurance_type": str(rng.choice(["Comprehensive", "Third Party"])),
                "road_tax_status": str(rng.choice(["Paid", "Pending"])),
                "hypothecation": str(rng.choice(["No", "Yes", "Financed", "None"])),
                "lender_name": "",
                "permit_expiry": permit_expiry.isoformat(),
                "_service_frequency_days": service_freq,  # hint consumed during assembly
            }
        )

    return {"vehicles": pd.DataFrame(vehicles), "usage": pd.DataFrame(usage)}


def generate_maintenance_training(
    n: int = 4000, *, seed: int = 42
) -> tuple[pd.DataFrame, pd.Series]:
    """Generate a synthetic maintenance-cost dataset (features available on real data).

    Returns ``(X, y)`` with columns ``[vehicle_age_years, odometer_reading,
    average_monthly_distance, days_since_last_service, vehicle_type, fuel_type]`` and a
    cost target driven by an explicit, signal-bearing model.
    """
    rng = np.random.default_rng(seed)
    types = list(TYPE_PROFILE)
    rows: list[dict] = []
    for _ in range(n):
        vtype = str(rng.choice(types))
        base_monthly, base_cost = TYPE_PROFILE[vtype]
        fuel = (
            FuelType.ELECTRIC.value
            if vtype == "E-Rickshaw"
            else str(rng.choice([f.value for f in FuelType if f != FuelType.ELECTRIC]))
        )
        age = float(rng.uniform(0.3, 18.0))
        monthly = float(base_monthly * rng.uniform(0.6, 1.5))
        odo = float(monthly * age * 12 * rng.uniform(0.8, 1.15))
        freq = float(rng.choice([120, 180, 270, 365]))
        days_since = float(rng.uniform(10, freq * 2.4))
        overdue = max(0.0, days_since / freq - 1.0)
        cost = (
            base_cost
            * (1 + 0.05 * age)
            * (1 + odo / 200_000.0)
            * (1 + 0.30 * overdue)
            * _FUEL_FACTOR[fuel]
            * rng.normal(1.0, 0.12)
        )
        rows.append(
            {
                "vehicle_age_years": round(age, 2),
                "odometer_reading": round(odo, 1),
                "average_monthly_distance": round(monthly, 1),
                "days_since_last_service": round(days_since, 1),
                "vehicle_type": vtype,
                "fuel_type": fuel,
                "maintenance_cost": round(float(max(300.0, cost)), 2),
            }
        )
    df = pd.DataFrame(rows)
    return df.drop(columns=["maintenance_cost"]), df["maintenance_cost"]
