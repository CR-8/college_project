"""Fleet tab — System B vehicle register (operational view).

Reads the enriched vehicles frame produced by the System B repository (real Airtable
``Vehicles`` + ``Usage Logs`` joined by record id, or a synthetic demo fleet). Shows
three KPI cards, then a single operational table with compliance-aware columns and a
CSV export. No charts, no ML metrics.

All derived quantities (km-since-service, compliance status) are computed here in
pandas, not in Airtable.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import streamlit as st

from src.dashboard import components as ui

_COMPLIANCE_DAY_COLS = (
    "remaining_fitness_days",
    "remaining_puc_days",
    "remaining_insurance_days",
)
_HEALTH_DOT = {"GOOD": "🟢", "NEEDS_SERVICE": "🟡", "CRITICAL": "🔴"}
_HEALTH_LABEL = {"GOOD": "GOOD", "NEEDS_SERVICE": "NEEDS-SERVICE", "CRITICAL": "CRITICAL"}


def _norm_health(series: pd.Series) -> pd.Series:
    """Normalise a health column to GOOD / NEEDS_SERVICE / CRITICAL strings."""
    return series.astype(str).str.upper().str.replace("-", "_").str.replace(" ", "_")


def _compliance_status(vehicles: pd.DataFrame) -> pd.Series:
    """EXPIRED (any doc past) / DUE-SOON (any < 30 days) / OK, per vehicle.

    Uses the repository's ``remaining_*_days`` columns when present; otherwise
    recomputes from the FC/PUC/Insurance expiry date columns against today.
    """
    present = [c for c in _COMPLIANCE_DAY_COLS if c in vehicles.columns]
    if present:
        mins = vehicles[present].apply(pd.to_numeric, errors="coerce").min(axis=1)
    else:
        today = pd.Timestamp(date.today())
        date_cols = [
            "fitness_certificate_expiry", "puc_expiry_date", "insurance_expiry_date",
        ]
        frames = [
            (pd.to_datetime(vehicles[c], errors="coerce") - today).dt.days
            for c in date_cols if c in vehicles.columns
        ]
        mins = pd.concat(frames, axis=1).min(axis=1) if frames else pd.Series(
            np.nan, index=vehicles.index
        )
    out = pd.Series("OK", index=vehicles.index, dtype="object")
    out[mins < 30] = "DUE-SOON"
    out[mins < 0] = "EXPIRED"
    out[mins.isna()] = "OK"
    return out


def render(
    vehicles_df: pd.DataFrame | None,
    logs_df: pd.DataFrame | None,
    source: str = "synthetic",
) -> None:
    """Render the Fleet tab.

    Args:
        vehicles_df: Enriched vehicles frame from the repository.
        logs_df: Raw usage-logs frame (unused in the table; kept for parity/exports).
        source: ``"airtable"`` | ``"synthetic"`` | ``"none"`` (drives the demo notice).
    """
    if vehicles_df is None or vehicles_df.empty:
        st.warning("No fleet data available (Airtable unreachable and demo generation failed).")
        return

    if source != "airtable":
        st.info("Showing demo data. Connect Airtable in secrets.toml.")

    v = vehicles_df.copy()
    odo = pd.to_numeric(v.get("odometer_reading"), errors="coerce")
    svc = pd.to_numeric(v.get("servicing_odometer"), errors="coerce")
    km_since = (odo - svc).clip(lower=0)
    compliance = _compliance_status(v)
    health = _norm_health(v.get("health_status", pd.Series("", index=v.index)))

    # ---- Row 1: three KPI cards ---------------------------------------- #
    total = len(v)
    good_pct = 100.0 * (health == "GOOD").mean() if total else 0.0
    alerts = int(compliance.isin(["EXPIRED", "DUE-SOON"]).sum())

    k1, k2, k3 = st.columns(3)
    with k1:
        ui.render_kpi("Total Registered Vehicles", f"{total:,}", caption=f"source: {source}")
    with k2:
        color = ui.COLORS["success"] if good_pct >= 70 else (
            ui.COLORS["warning"] if good_pct >= 40 else ui.COLORS["danger"]
        )
        ui.render_kpi("Fleet Health", f"{good_pct:.0f}%",
                      caption="vehicles in GOOD condition", color=color)
    with k3:
        ui.render_kpi(
            "Compliance Alerts", f"{alerts}",
            caption="FC / PUC / Insurance expired or due within 30 days",
            color=ui.COLORS["danger"] if alerts else ui.COLORS["success"],
        )

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

    # ---- Row 2: operational table -------------------------------------- #
    health_display = health.map(
        lambda h: f"{_HEALTH_DOT.get(h, '⚪')} {_HEALTH_LABEL.get(h, h or '—')}"
    )
    table = pd.DataFrame({
        "Registration No": v.get("registration_number"),
        "Type": v.get("vehicle_type"),
        "Fuel": v.get("fuel_type"),
        "Odometer (km)": odo,
        "km Since Service": km_since,
        "FC Expiry": pd.to_datetime(v.get("fitness_certificate_expiry"), errors="coerce"),
        "PUC Expiry": pd.to_datetime(v.get("puc_expiry_date"), errors="coerce"),
        "Health Status": health_display,
    })

    st.dataframe(
        table,
        width="stretch",
        hide_index=True,
        column_config={
            "Registration No": st.column_config.TextColumn("Registration No"),
            "Type": st.column_config.TextColumn("Type"),
            "Fuel": st.column_config.TextColumn("Fuel"),
            "Odometer (km)": st.column_config.NumberColumn("Odometer (km)", format="%d"),
            "km Since Service": st.column_config.NumberColumn("km Since Service", format="%d"),
            "FC Expiry": st.column_config.DateColumn("FC Expiry", format="DD MMM YYYY"),
            "PUC Expiry": st.column_config.DateColumn("PUC Expiry", format="DD MMM YYYY"),
            "Health Status": st.column_config.TextColumn("Health Status"),
        },
    )

    st.download_button(
        "⬇ Export fleet as CSV",
        data=table.to_csv(index=False).encode("utf-8"),
        file_name=f"citytwin_fleet_{date.today()}.csv",
        mime="text/csv",
    )
