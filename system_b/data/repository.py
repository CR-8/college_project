"""Repository layer — the single entry point for cleaned System B data.

Reads the real Airtable base (``Vehicles`` + ``Usage Logs``) when a token is configured,
otherwise falls back to a synthetic fleet. Usage logs link to vehicles by Airtable
record id, so after loading both tables we resolve that link to a registration number,
aggregate each vehicle's usage history (latest odometer, last service, monthly distance,
service count, observed condition), then enrich with derived compliance metrics and a
health label (observed Vehicle Condition when present, else the rule-based fallback).
Both the Airtable and synthetic paths share one assembly/enrichment routine.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
from pydantic import ValidationError

from system_b.config import AppConfig
from system_b.core.derived import (
    HealthThresholds,
    compute_derived_fields,
    rule_based_health,
    service_overdue_ratio,
)
from system_b.core.schemas import (
    USAGE_FIELD_MAP,
    VEHICLE_FIELD_MAP,
    UsageLog,
    Vehicle,
    map_airtable_record,
    normalize_condition,
)
from system_b.data.airtable_client import AirtableClient, AirtableError
from system_b.data.synthetic import generate_fleet

logger = logging.getLogger(__name__)

_DEFAULT_SERVICE_FREQ_DAYS = 180.0


@dataclass
class VehicleDataset:
    """A cleaned, enriched snapshot of the fleet (vehicles + their usage logs)."""

    vehicles: pd.DataFrame
    usage: pd.DataFrame
    source: str  # "airtable" | "synthetic"
    note: str = ""


class VehicleRepository:
    """Loads and cleans the two tables, joins them, and enriches vehicles."""

    def __init__(
        self,
        config: AppConfig,
        client: AirtableClient | None = None,
        *,
        today: date | None = None,
    ) -> None:
        self._config = config
        self._client = client
        self._today = today or date.today()
        t = config.thresholds
        self._thresholds = HealthThresholds(
            service_overdue_ratio=t.service_overdue_ratio,
            critical_overdue_ratio=t.critical_overdue_ratio,
            compliance_warn_days=t.compliance_warn_days,
            high_odometer_km=t.high_odometer_km,
            old_vehicle_years=t.old_vehicle_years,
        )

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def load(self, *, allow_synthetic: bool = True, n_synthetic: int = 400) -> VehicleDataset:
        """Return the cleaned, enriched dataset (Airtable or synthetic)."""
        source, note = "synthetic", ""
        vehicles = usage = pd.DataFrame()

        if self._client is not None and self._client.is_configured:
            try:
                vehicles = self._fetch_vehicles()
                usage = self._fetch_usage()
                source = "airtable"
            except AirtableError as exc:
                logger.warning("Airtable read failed (%s); using synthetic data", exc)
                note, vehicles, usage = f"Airtable error: {exc}", pd.DataFrame(), pd.DataFrame()

        if vehicles.empty and allow_synthetic:
            if source == "airtable":
                note = note or "Airtable returned no vehicles"
            fleet = generate_fleet(n_synthetic, today=self._today)
            vehicles, usage, source = fleet["vehicles"], fleet["usage"], "synthetic"

        vehicles, usage = self._assemble(vehicles, usage)
        return VehicleDataset(vehicles=vehicles, usage=usage, source=source, note=note)

    # ------------------------------------------------------------------ #
    # Airtable fetch (record id preserved for the link join)
    # ------------------------------------------------------------------ #
    def _fetch_vehicles(self) -> pd.DataFrame:
        records = self._client.list_records(self._config.airtable.table("vehicles"))  # type: ignore[union-attr]
        rows, skipped = [], 0
        for rec in records:
            mapped = map_airtable_record(rec.get("fields", {}), VEHICLE_FIELD_MAP)
            mapped["airtable_id"] = rec.get("id")
            try:
                rows.append(Vehicle(**mapped).model_dump())
            except ValidationError as exc:
                skipped += 1
                logger.debug("Skipping invalid vehicle: %s", exc)
        if skipped:
            logger.warning("Vehicles: skipped %d invalid record(s)", skipped)
        return pd.DataFrame(rows)

    def _fetch_usage(self) -> pd.DataFrame:
        records = self._client.list_records(self._config.airtable.table("usage_logs"))  # type: ignore[union-attr]
        rows, skipped = [], 0
        for rec in records:
            mapped = map_airtable_record(rec.get("fields", {}), USAGE_FIELD_MAP)
            mapped["airtable_id"] = rec.get("id")
            try:
                rows.append(UsageLog(**mapped).model_dump())
            except ValidationError as exc:
                skipped += 1
                logger.debug("Skipping invalid usage log: %s", exc)
        if skipped:
            logger.warning("Usage Logs: skipped %d invalid record(s)", skipped)
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------ #
    # Assembly + enrichment (shared by both sources)
    # ------------------------------------------------------------------ #
    def _assemble(
        self, vehicles: pd.DataFrame, usage: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        if vehicles.empty:
            return vehicles, usage

        usage = self._resolve_usage_links(vehicles, usage)
        agg = self._aggregate_usage(usage)
        vehicles = vehicles.merge(agg, on="registration_number", how="left")
        vehicles = self._enrich_vehicles(vehicles)
        return vehicles, usage

    @staticmethod
    def _resolve_usage_links(vehicles: pd.DataFrame, usage: pd.DataFrame) -> pd.DataFrame:
        """Populate ``registration_number`` on usage rows via the record-id link."""
        if usage.empty:
            return usage
        usage = usage.copy()
        has_reg = "registration_number" in usage and usage["registration_number"].notna().any()
        if not has_reg and "vehicle_link_ids" in usage and "airtable_id" in vehicles:
            id_to_reg = dict(zip(vehicles["airtable_id"], vehicles["registration_number"]))
            usage["registration_number"] = usage["vehicle_link_ids"].apply(
                lambda ids: id_to_reg.get(ids[0]) if isinstance(ids, list) and ids else None
            )
        return usage

    def _aggregate_usage(self, usage: pd.DataFrame) -> pd.DataFrame:
        """Aggregate usage logs to one enriched row per vehicle."""
        cols = [
            "registration_number", "odometer_reading", "last_service_date",
            "servicing_odometer", "usage_log_count", "previous_service_count",
            "service_frequency_days", "average_monthly_distance", "health_status_observed",
        ]
        if usage.empty or "registration_number" not in usage:
            return pd.DataFrame(columns=cols)

        u = usage.dropna(subset=["registration_number"]).copy()
        if u.empty:
            return pd.DataFrame(columns=cols)
        u["_log_dt"] = pd.to_datetime(u.get("log_date"), errors="coerce")
        u["_svc_dt"] = pd.to_datetime(u.get("last_servicing_date"), errors="coerce")
        u = u.sort_values("_log_dt")
        grp = u.groupby("registration_number", sort=False)

        latest = grp.tail(1).set_index("registration_number")
        out = pd.DataFrame(index=latest.index)
        out["odometer_reading"] = latest["odometer_reading"]
        max_odo = grp["odometer_reading"].max()
        out["odometer_reading"] = out["odometer_reading"].fillna(max_odo)
        out["last_service_date"] = grp["_svc_dt"].max()
        out["servicing_odometer"] = grp["servicing_odometer"].max()
        out["usage_log_count"] = grp.size()
        out["previous_service_count"] = grp["_svc_dt"].nunique()
        out["service_frequency_days"] = grp["_svc_dt"].apply(_service_interval)
        out["average_monthly_distance"] = grp[["_log_dt", "distance_travelled"]].apply(
            _monthly_distance
        )
        out["health_status_observed"] = latest["vehicle_condition"].map(normalize_condition)
        return out.reset_index()

    def _enrich_vehicles(self, vehicles: pd.DataFrame) -> pd.DataFrame:
        """Add derived compliance metrics, fill service frequency, and the health label."""
        out = vehicles.copy()
        warn = self._config.thresholds.compliance_warn_days

        derived_rows = [
            compute_derived_fields(rec, today=self._today, warn_days=warn)
            for rec in out.to_dict("records")
        ]
        out = pd.concat([out, pd.DataFrame(derived_rows, index=out.index)], axis=1)

        # Service frequency: usage-derived, else synthetic hint, else a sensible default.
        freq = pd.to_numeric(out.get("service_frequency_days"), errors="coerce")
        if "_service_frequency_days" in out.columns:
            freq = freq.fillna(pd.to_numeric(out["_service_frequency_days"], errors="coerce"))
        out["service_frequency_days"] = freq.fillna(_DEFAULT_SERVICE_FREQ_DAYS)

        for col, default in [("previous_service_count", 0), ("usage_log_count", 0)]:
            out[col] = pd.to_numeric(out.get(col), errors="coerce").fillna(default).astype(int)

        out["service_overdue_ratio"] = [
            service_overdue_ratio(d, f)
            for d, f in zip(out["days_since_last_service"], out["service_frequency_days"])
        ]
        out["health_status_rule"] = [
            rule_based_health(
                age_years=rec.get("vehicle_age_years"),
                odometer_km=rec.get("odometer_reading"),
                days_since_service=rec.get("days_since_last_service"),
                service_frequency_days=rec.get("service_frequency_days"),
                remaining_insurance_days=rec.get("remaining_insurance_days"),
                remaining_puc_days=rec.get("remaining_puc_days"),
                thresholds=self._thresholds,
            )
            for rec in out.to_dict("records")
        ]
        # Training/display label: observed condition when available, else the rule.
        observed = out.get("health_status_observed")
        if observed is None:
            out["health_status"] = out["health_status_rule"]
        else:
            out["health_status"] = observed.fillna(out["health_status_rule"])
        out = out.drop(columns=[c for c in ["_service_frequency_days"] if c in out.columns])
        return out


# --------------------------------------------------------------------------- #
# Aggregation helpers
# --------------------------------------------------------------------------- #
def _service_interval(svc_dates: pd.Series) -> float:
    """Mean gap (days) between distinct servicing dates, or NaN if <2."""
    ds = np.sort(pd.to_datetime(svc_dates.dropna().unique()))
    if len(ds) < 2:
        return float("nan")
    gaps = np.diff(ds) / np.timedelta64(1, "D")
    return float(np.mean(gaps))


def _monthly_distance(g: pd.DataFrame) -> float:
    """Total trip distance divided by the months the logs span, or NaN."""
    dates = g["_log_dt"].dropna()
    total = pd.to_numeric(g["distance_travelled"], errors="coerce").sum()
    if dates.empty or total <= 0:
        return float("nan")
    span_days = (dates.max() - dates.min()).days
    months = max(span_days / 30.44, 1.0)
    return float(total / months)
