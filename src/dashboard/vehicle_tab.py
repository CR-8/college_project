"""Vehicle Analytics — detailed view of a single vehicle.

Used both as a standalone tab and as a dialog opened from the live-camera ANPR
detections. Given a registration number (typed, picked from the fleet, or read off a
number plate), it shows the vehicle profile, headline KPIs, compliance status, and
usage analytics derived from the ``Usage Logs`` (odometer trend, trip distance,
average speed). If the plate is not in the fleet, it falls back to a VAHAN/demo
lookup and offers registration.
"""

from __future__ import annotations

import html
from datetime import date

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.dashboard import components as ui


def _norm(reg: str) -> str:
    """Normalise a registration/plate string (drop spaces/hyphens, upper-case)."""
    return str(reg).upper().replace(" ", "").replace("-", "").strip()


def _find_vehicle(reg: str, vehicles_df: pd.DataFrame | None) -> pd.Series | None:
    """Return the fleet row matching ``reg`` (normalised), or ``None``."""
    if vehicles_df is None or vehicles_df.empty or "registration_number" not in vehicles_df:
        return None
    target = _norm(reg)
    norm = vehicles_df["registration_number"].astype(str).map(_norm)
    hits = vehicles_df[norm == target]
    return hits.iloc[0] if not hits.empty else None


def _compliance_row(label: str, expiry, remaining_days) -> str:
    """One compliance line: doc name, expiry date, remaining days, coloured state."""
    if pd.isna(remaining_days) if remaining_days is not None else True:
        try:
            remaining_days = None if pd.isna(remaining_days) else int(remaining_days)
        except (TypeError, ValueError):
            remaining_days = None
    if remaining_days is None:
        state, color = "—", ui.COLORS["muted"]
    elif remaining_days < 0:
        state, color = f"EXPIRED {abs(int(remaining_days))}d ago", ui.COLORS["danger"]
    elif remaining_days < 30:
        state, color = f"{int(remaining_days)}d left", ui.COLORS["warning"]
    else:
        state, color = f"{int(remaining_days)}d left", ui.COLORS["success"]
    exp = "—"
    if expiry is not None and not (isinstance(expiry, float) and pd.isna(expiry)):
        try:
            exp = pd.to_datetime(expiry).strftime("%d %b %Y")
        except Exception:  # noqa: BLE001
            exp = str(expiry)
    return (f'<div class="ct-row"><span class="k">{label} · {exp}</span>'
            f'<span class="v" style="color:{color}">{state}</span></div>')


def _usage_charts(reg: str, logs_df: pd.DataFrame | None) -> None:
    """Plot odometer trend, trip distance and average speed from the usage logs."""
    if logs_df is None or logs_df.empty or "registration_number" not in logs_df:
        st.caption("No usage logs available for this vehicle.")
        return
    target = _norm(reg)
    norm = logs_df["registration_number"].astype(str).map(_norm)
    rows = logs_df[norm == target].copy()
    if rows.empty:
        st.caption("No usage logs recorded for this vehicle yet.")
        return
    rows["_dt"] = pd.to_datetime(rows.get("log_date"), errors="coerce")
    rows = rows.dropna(subset=["_dt"]).sort_values("_dt")
    if rows.empty:
        st.caption("Usage logs have no valid dates.")
        return

    c1, c2 = st.columns(2)
    with c1:
        odo = pd.to_numeric(rows.get("odometer_reading"), errors="coerce")
        fig = go.Figure(go.Scatter(
            x=rows["_dt"], y=odo, mode="lines+markers",
            line=dict(color=ui.COLORS["accent"]), name="Odometer",
        ))
        ui.apply_plotly_theme(fig)
        fig.update_layout(title=dict(text="Odometer (km)", x=0.02, font=dict(size=13, color=ui.COLORS["text"])),
                          height=240, showlegend=False)
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    with c2:
        dist = pd.to_numeric(rows.get("distance_travelled"), errors="coerce")
        fig = go.Figure(go.Bar(x=rows["_dt"], y=dist, marker_color=ui.COLORS["success"]))
        ui.apply_plotly_theme(fig)
        fig.update_layout(title=dict(text="Trip distance (km)", x=0.02, font=dict(size=13, color=ui.COLORS["text"])),
                          height=240, showlegend=False)
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    spd = pd.to_numeric(rows.get("average_speed"), errors="coerce")
    if spd.notna().any():
        fig = go.Figure(go.Scatter(x=rows["_dt"], y=spd, mode="lines+markers",
                                   line=dict(color=ui.COLORS["warning"]), name="Avg speed"))
        ui.apply_plotly_theme(fig)
        fig.update_layout(title=dict(text="Average speed (km/h)", x=0.02, font=dict(size=13, color=ui.COLORS["text"])),
                          height=220, showlegend=False)
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def _vahan_fallback(reg: str) -> None:
    """Show VAHAN/demo details for a plate not present in the fleet."""
    st.warning(f"**{reg}** is not in the registered fleet.")
    try:
        from system_b.vision.vahan_client import VahanClient  # noqa: PLC0415

        details = VahanClient().lookup(_norm(reg))
    except Exception as exc:  # noqa: BLE001
        details = None
        st.caption(f"VAHAN lookup unavailable: {exc}")
    if details is None:
        st.info("No external record found. Use the **Register** tab to add this vehicle.")
        return
    st.caption(f"External lookup · source: {details.source}")
    pairs = [
        ("Owner", details.owner_name), ("Maker", details.manufacturer),
        ("Model", details.model_name), ("Year", details.manufacturing_year),
        ("Fuel", details.fuel_type), ("Class", details.vehicle_class),
        ("Colour", details.color), ("Insurance expiry", details.insurance_expiry),
        ("PUC expiry", details.puc_expiry), ("Fitness expiry", details.fitness_expiry),
    ]
    rows = "".join(
        f'<div class="ct-row"><span class="k">{k}</span><span class="v">{html.escape(str(v))}</span></div>'
        for k, v in pairs if v is not None
    )
    st.markdown(f'<div class="ct-card">{rows}</div>', unsafe_allow_html=True)


def render_vehicle_analytics(reg: str, vehicles_df, logs_df) -> None:
    """Render the full analytics block for one vehicle (reused by tab + dialog)."""
    if not reg:
        st.info("Enter or select a registration number to see its analytics.")
        return

    row = _find_vehicle(reg, vehicles_df)
    if row is None:
        _vahan_fallback(reg)
        return

    # ---- Profile header ------------------------------------------------ #
    title = str(row.get("registration_number", reg))
    sub = " · ".join(str(x) for x in [
        row.get("manufacturer"), row.get("model_name"), row.get("vehicle_type"),
        row.get("fuel_type"), row.get("manufacturing_year"),
    ] if x is not None and str(x) != "nan")
    st.markdown(
        f'<div class="ct-card"><div style="font-weight:800;font-size:1.2rem">{html.escape(title)}</div>'
        f'<div class="ct-kpi-caption">{html.escape(sub)}</div>'
        f'<div class="ct-kpi-caption">Owner: {html.escape(str(row.get("owner_name", "—")))} · '
        f'RTO: {html.escape(str(row.get("rto", "—")))} · {html.escape(str(row.get("color", "")))}</div></div>',
        unsafe_allow_html=True,
    )
    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

    # ---- KPIs ---------------------------------------------------------- #
    odo = pd.to_numeric(pd.Series([row.get("odometer_reading")]), errors="coerce").iloc[0]
    svc = pd.to_numeric(pd.Series([row.get("servicing_odometer")]), errors="coerce").iloc[0]
    km_since = (odo - svc) if pd.notna(odo) and pd.notna(svc) else float("nan")
    age = row.get("vehicle_age_years")
    health = str(row.get("health_status", "—")).upper().replace("-", "_")
    maint = row.get("ml_maintenance_cost")

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        ui.render_kpi("Vehicle Age", f"{age:.1f} yr" if pd.notna(age) else "—")
    with k2:
        ui.render_kpi("Odometer", f"{odo:,.0f} km" if pd.notna(odo) else "—")
    with k3:
        ui.render_kpi("km Since Service",
                      f"{km_since:,.0f}" if pd.notna(km_since) else "—")
    with k4:
        ui.render_kpi("Health", health.replace("_", "-"),
                      color=ui.status_color(health))

    if pd.notna(maint):
        st.caption(f"Predicted maintenance cost (model): ₹{float(maint):,.0f}")

    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

    # ---- Compliance + usage ------------------------------------------- #
    col_comp, col_usage = st.columns([4, 8], gap="medium")
    with col_comp:
        st.markdown("<div class='ct-kpi-label'>Compliance</div>", unsafe_allow_html=True)
        comp_rows = (
            _compliance_row("Fitness", row.get("fitness_certificate_expiry"),
                            row.get("remaining_fitness_days"))
            + _compliance_row("PUC", row.get("puc_expiry_date"), row.get("remaining_puc_days"))
            + _compliance_row("Insurance", row.get("insurance_expiry_date"),
                              row.get("remaining_insurance_days"))
        )
        st.markdown(f'<div class="ct-card">{comp_rows}</div>', unsafe_allow_html=True)
    with col_usage:
        st.markdown("<div class='ct-kpi-label'>Usage analytics</div>", unsafe_allow_html=True)
        _usage_charts(title, logs_df)


def open_vehicle_dialog(reg: str, vehicles_df, logs_df) -> None:
    """Open the vehicle analytics in a modal dialog (or route to the tab)."""
    if hasattr(st, "dialog"):
        @st.dialog(f"Vehicle · {reg}", width="large")
        def _dlg() -> None:
            render_vehicle_analytics(reg, vehicles_df, logs_df)

        _dlg()
    else:  # pragma: no cover — older Streamlit without st.dialog
        st.session_state["vehicle_query"] = reg
        st.info(f"Open the **Vehicle** tab to see analytics for {reg}.")


def render(vehicles_df, logs_df) -> None:
    """Render the Vehicle Analytics tab."""
    st.markdown("#### Vehicle analytics")
    regs: list[str] = []
    if vehicles_df is not None and not vehicles_df.empty and "registration_number" in vehicles_df:
        regs = sorted(vehicles_df["registration_number"].dropna().astype(str).unique())

    prefill = st.session_state.get("vehicle_query", "")
    col_sel, col_txt = st.columns([1, 1])
    with col_sel:
        options = ["—"] + regs
        idx = options.index(prefill) if prefill in options else 0
        picked = st.selectbox("Select a fleet vehicle", options, index=idx, key="vehicle_select")
    with col_txt:
        typed = st.text_input(
            "…or enter a registration / plate", value="" if picked != "—" else prefill,
            key="vehicle_text", placeholder="e.g. KA01AB1234",
        )

    reg = typed.strip() if typed.strip() else (picked if picked != "—" else "")
    st.session_state["vehicle_query"] = reg
    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
    render_vehicle_analytics(reg, vehicles_df, logs_df)
