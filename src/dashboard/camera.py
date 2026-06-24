"""Live camera ANPR for the Overview tab.

Wraps the existing System B vision pipeline (Ultralytics YOLO + EasyOCR + a VAHAN
lookup client) and offers three input modes:

* **Upload image** — run ANPR on an uploaded photo. Works on any origin (no camera
  permission, no secure context) — the reliable default.
* **Snapshot** — a single ``st.camera_input`` frame.
* **Live (WebRTC)** — a live ``streamlit-webrtc`` stream with on-frame annotation.
  Browsers expose the camera only on ``localhost`` or over HTTPS; on an insecure
  origin the component errors with ``navigator.mediaDevices undefined`` — use Upload
  or Snapshot there, or open the app at http://localhost.

Detected plates accumulate in ``st.session_state['anpr_plates']``; selecting one
opens the vehicle's detailed analytics. The heavy models load only when the section
is toggled on.
"""

from __future__ import annotations

import logging
import threading

import streamlit as st

from src.dashboard import components as ui

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Pipeline loading (cached for the session)
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading vision models (YOLO + OCR)…")
def load_anpr() -> dict:
    """Build the ANPR :class:`FrameProcessor`, or return an error string.

    Returns:
        ``{"processor": FrameProcessor | None, "error": str | None}``.
    """
    try:
        from system_b.vision.detector import VehicleDetector  # noqa: PLC0415
        from system_b.vision.plate_reader import PlateReader  # noqa: PLC0415
        from system_b.vision.processor import FrameProcessor  # noqa: PLC0415
        from system_b.vision.vahan_client import VahanClient  # noqa: PLC0415

        detector = VehicleDetector(conf_threshold=0.4, device="cpu")
        reader = PlateReader(gpu=False)
        vahan = VahanClient()
        return {"processor": FrameProcessor(detector, reader, vahan), "error": None}
    except Exception as exc:  # noqa: BLE001 — missing weights/deps must not crash.
        logger.warning("ANPR pipeline init failed: %s", exc)
        return {"processor": None, "error": str(exc)}


def _webrtc_available() -> bool:
    try:
        import av  # noqa: F401,PLC0415
        import streamlit_webrtc  # noqa: F401,PLC0415

        return True
    except Exception:  # noqa: BLE001
        return False


def _record_plates(plates: list[str]) -> None:
    """Merge newly seen plates into session state (most-recent last, deduped)."""
    store: list[str] = st.session_state.setdefault("anpr_plates", [])
    for p in plates:
        if p and p not in store:
            store.append(p)
    if len(store) > 30:  # keep the list bounded
        del store[:-30]


def _process_and_show(processor, img) -> None:
    """Run the ANPR pipeline on a BGR image, show it annotated, record plates."""
    import cv2  # noqa: PLC0415

    if img is None:
        st.warning("Could not decode the image.")
        return
    with st.spinner("Detecting vehicles and reading plates…"):
        result = processor.process_frame(img)
    st.image(
        cv2.cvtColor(result.annotated, cv2.COLOR_BGR2RGB),
        caption=f"{result.vehicle_count} vehicle(s) detected",
        width="stretch",
    )
    found = result.detected_plates
    _record_plates([p.plate_text for p in found if p.plate_text])
    st.markdown(f"**{result.vehicle_count}** vehicle(s) detected.")
    if found:
        for p in found:
            st.markdown(f"- **{p.plate_text}** · {p.confidence:.0%} confidence")
    else:
        st.caption("No readable number plate found — try a clearer or closer image.")


# --------------------------------------------------------------------------- #
# Input modes
# --------------------------------------------------------------------------- #
def _render_upload(processor) -> None:
    """ANPR on an uploaded image — works on any origin (no camera needed)."""
    import numpy as np  # noqa: PLC0415
    import cv2  # noqa: PLC0415

    up = st.file_uploader("Upload a vehicle image", type=["jpg", "jpeg", "png"],
                          key="anpr_upload")
    if up is None:
        return
    arr = np.frombuffer(up.getvalue(), np.uint8)
    _process_and_show(processor, cv2.imdecode(arr, cv2.IMREAD_COLOR))


def _render_video(processor) -> None:
    """Analyse an uploaded traffic video: count vehicles + read plates across frames."""
    up = st.file_uploader("Upload a traffic video", type=["mp4", "mov", "avi", "mkv", "webm"],
                          key="anpr_video")
    if up is None:
        st.caption("Upload a short clip; ~1 frame/second is analysed for vehicles and plates.")
        return
    max_frames = st.slider("Frames to analyse", 5, 60, 24, 1, key="anpr_video_frames")
    if not st.button("Analyse video", key="anpr_video_run", type="primary"):
        return

    import os  # noqa: PLC0415
    import tempfile  # noqa: PLC0415

    import cv2  # noqa: PLC0415

    suffix = os.path.splitext(up.name)[1] or ".mp4"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(up.getvalue())
    tmp.close()

    cap = cv2.VideoCapture(tmp.name)
    if not cap.isOpened():
        st.error("Could not open the video file.")
        os.unlink(tmp.name)
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(fps)))  # ~1 frame per second
    prog = st.progress(0.0, text="Analysing…")
    slot = st.empty()
    counts: list[int] = []
    processed = 0
    i = 0
    while processed < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        if i % step == 0:
            res = processor.process_frame(frame)
            counts.append(res.vehicle_count)
            _record_plates([p.plate_text for p in res.detected_plates if p.plate_text])
            slot.image(cv2.cvtColor(res.annotated, cv2.COLOR_BGR2RGB),
                       caption=f"Frame {i} · {res.vehicle_count} vehicle(s)", width="stretch")
            processed += 1
            prog.progress(min(1.0, processed / max_frames),
                          text=f"Analysed {processed}/{max_frames} frames")
        i += 1
    cap.release()
    os.unlink(tmp.name)
    prog.progress(1.0, text="Done")

    if not counts:
        st.warning("No frames could be analysed.")
        return
    peak = max(counts)
    avg = sum(counts) / len(counts)
    uniq = len(set(st.session_state.get("anpr_plates", [])))
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        ui.render_kpi("Peak Vehicles", str(peak))
    with k2:
        ui.render_kpi("Avg / Frame", f"{avg:.1f}")
    with k3:
        ui.render_kpi("Frames Analysed", str(processed))
    with k4:
        ui.render_kpi("Unique Plates", str(uniq))
    st.caption("Avg vehicles/frame is a live traffic-density proxy — a real observed "
               "input you can compare against the corridor model's predicted volume.")


def _render_snapshot(processor) -> None:
    """Single-frame ANPR via ``st.camera_input`` (needs localhost/HTTPS)."""
    import numpy as np  # noqa: PLC0415
    import cv2  # noqa: PLC0415

    shot = st.camera_input("Capture a frame for ANPR", key="anpr_snapshot")
    if shot is None:
        return
    arr = np.frombuffer(shot.getvalue(), np.uint8)
    _process_and_show(processor, cv2.imdecode(arr, cv2.IMREAD_COLOR))


def _render_webrtc(processor) -> None:
    """Live WebRTC stream with on-frame ANPR annotation."""
    import av  # noqa: PLC0415
    from streamlit_webrtc import WebRtcMode, webrtc_streamer  # noqa: PLC0415

    class ANPRProcessor:
        """streamlit-webrtc video processor: runs ANPR on a subset of frames."""

        def __init__(self) -> None:
            self.processor = processor
            self.lock = threading.Lock()
            self.plates: list[str] = []
            self.vehicle_count = 0
            self._i = 0

        def recv(self, frame):
            img = frame.to_ndarray(format="bgr24")
            self._i += 1
            if self._i % 3 == 0:  # process every 3rd frame to spare CPU
                try:
                    result = self.processor.process_frame(img)
                    img = result.annotated
                    with self.lock:
                        self.vehicle_count = result.vehicle_count
                        for p in result.detected_plates:
                            if p.plate_text and p.plate_text not in self.plates:
                                self.plates.append(p.plate_text)
                except Exception as exc:  # noqa: BLE001
                    logger.debug("Frame processing failed: %s", exc)
            return av.VideoFrame.from_ndarray(img, format="bgr24")

    ctx = webrtc_streamer(
        key="anpr-stream",
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=ANPRProcessor,
        media_stream_constraints={"video": True, "audio": False},
        rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
        async_processing=True,
    )
    if ctx.video_processor:
        with ctx.video_processor.lock:
            plates = list(ctx.video_processor.plates)
            count = ctx.video_processor.vehicle_count
        _record_plates(plates)
        st.session_state["anpr_vehicle_count"] = count
        st.caption(f"Live · {count} vehicle(s) in frame")


# --------------------------------------------------------------------------- #
# Detected-plate list → analytics
# --------------------------------------------------------------------------- #
def _render_detections(vehicles_df, logs_df) -> None:
    """List detected plates; each opens the vehicle's detailed analytics."""
    st.markdown("<div class='ct-kpi-label'>Detected plates</div>", unsafe_allow_html=True)
    plates = st.session_state.get("anpr_plates", [])
    if not plates:
        st.caption("No plates yet — upload/capture a vehicle image on the left.")
        return

    if st.button("Clear detections", key="anpr_clear"):
        st.session_state["anpr_plates"] = []
        st.rerun()

    for i, plate in enumerate(reversed(plates[-8:])):
        col_p, col_b = st.columns([0.55, 0.45])
        with col_p:
            st.markdown(ui.badge_html(plate, ui.COLORS["accent"]), unsafe_allow_html=True)
        with col_b:
            if st.button("View analytics", key=f"anpr_view_{i}_{plate}", width="stretch"):
                st.session_state["vehicle_query"] = plate
                from src.dashboard.vehicle_tab import open_vehicle_dialog  # noqa: PLC0415

                open_vehicle_dialog(plate, vehicles_df, logs_df)


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def render_camera(vehicles_df, logs_df) -> None:
    """Render the live-camera ANPR section (gated behind a toggle)."""
    col_cam, col_det = st.columns([6, 4], gap="medium")

    with col_cam:
        st.markdown("##### Live ANPR camera")
        enabled = st.toggle("Enable ANPR (YOLO + OCR)", value=False, key="anpr_enabled")
        if not enabled:
            st.caption("Toggle on to detect vehicles and read number plates. "
                       "Detected plates appear on the right; click one for full analytics.")
            return

        anpr = load_anpr()
        processor = anpr["processor"]
        if processor is None:
            st.info(
                "Vision models couldn't load "
                f"({anpr['error']}). Ensure `ultralytics` + `easyocr` are installed "
                "and the model weights can download on first run."
            )
            return

        mode = st.radio(
            "Input mode", ["Upload image", "Upload video", "Snapshot", "Live (WebRTC)"],
            horizontal=True, key="anpr_mode",
        )
        if mode == "Upload image":
            _render_upload(processor)
        elif mode == "Upload video":
            _render_video(processor)
        elif mode == "Snapshot":
            st.caption("Camera capture needs the app opened at http://localhost or over HTTPS.")
            _render_snapshot(processor)
        else:
            st.caption(
                "Live WebRTC needs http://localhost or HTTPS — browsers block camera "
                "access on insecure origins (the *ondevicechange* error). "
                "On a remote/IP origin, use **Upload image** instead."
            )
            if _webrtc_available():
                _render_webrtc(processor)
            else:
                st.info("Install `streamlit-webrtc` + `av` for live streaming.")
                _render_upload(processor)

    with col_det:
        _render_detections(vehicles_df, logs_df)
