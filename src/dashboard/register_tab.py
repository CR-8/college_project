"""Register tab — vehicle registration & usage logging via Airtable form embeds.

Embeds the two public Airtable forms configured in ``system_b/configs/config.yaml``
(``forms.vehicle_registration`` and ``forms.vehicle_usage_log``). Submissions write
straight into the Airtable base and surface in the Fleet / Vehicle tabs once the
300 s fleet cache refreshes.
"""

from __future__ import annotations

import streamlit.components.v1 as components
import streamlit as st

from src.dashboard import data_loaders as dl

_FRAME_HEIGHT = 720


def _embed(url: str) -> None:
    """Render an Airtable form embed as a responsive iframe."""
    if not url:
        st.info("No Airtable form URL configured.")
        return
    components.html(
        f'<iframe class="airtable-embed" src="{url}" frameborder="0" '
        f'onmousewheel="" width="100%" height="{_FRAME_HEIGHT}" '
        f'style="background:transparent;border:1px solid rgba(0,0,0,0.1);border-radius:12px">'
        f'</iframe>',
        height=_FRAME_HEIGHT + 20,
    )


def render() -> None:
    """Render the Register tab with both Airtable forms."""
    st.markdown("#### Register a vehicle / log usage")
    st.caption(
        "Submissions write directly to the Airtable base and appear in the Fleet and "
        "Vehicle tabs after the fleet cache refreshes (~5 min, or hit Refresh on Overview)."
    )

    try:
        forms = dl.load_systemb_config().forms
        reg_url = forms.vehicle_registration
        usage_url = forms.vehicle_usage_log
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not load form configuration: {exc}")
        return

    sub_reg, sub_usage = st.tabs(["Vehicle Registration", "Usage Log"])
    with sub_reg:
        _embed(reg_url)
    with sub_usage:
        _embed(usage_url)
