"""Drawing utilities — bounding boxes, plate text, vehicle info overlays.

All functions operate on BGR numpy arrays (OpenCV format).
"""

from __future__ import annotations

from typing import Any, Protocol

import cv2
import numpy as np

from system_b.vision.detector import Detection


class _PlateInfo(Protocol):
    plate_text: str | None
    confidence: float
    bbox: tuple[int, int, int, int]
    vehicle_details: Any | None

# Color palette (BGR)
COLOR_CAR = (0, 255, 0)       # green
COLOR_BIKE = (255, 191, 0)    # cyan
COLOR_BUS = (0, 165, 255)     # orange
COLOR_TRUCK = (0, 69, 255)    # red
COLOR_PLATE = (204, 204, 0)   # yellow
COLOR_TEXT = (255, 255, 255)   # white
COLOR_BG = (0, 0, 0)          # black

CLASS_COLORS: dict[str, tuple[int, int, int]] = {
    "car": COLOR_CAR,
    "motorcycle": COLOR_BIKE,
    "bicycle": COLOR_BIKE,
    "bus": COLOR_BUS,
    "truck": COLOR_TRUCK,
    "auto": (255, 204, 0),
    "rickshaw": (255, 204, 0),
}


def draw_annotations(
    frame: np.ndarray,
    vehicles: list[Detection],
    plates: list[_PlateInfo],
) -> np.ndarray:
    """Draw all bounding boxes, labels, and plate info on the frame.

    Returns a copy; does not modify the input.
    """
    canvas = frame.copy()

    for v in vehicles:
        color = CLASS_COLORS.get(v.class_name, (128, 128, 128))
        _draw_box(canvas, v.x1, v.y1, v.x2, v.y2, color, v.class_name, v.confidence)

    for p in plates:
        x1, y1, x2, y2 = p.bbox
        color = COLOR_PLATE
        if p.plate_text:
            color = (0, 255, 255)  # bright yellow if OCR succeeded

        _draw_box(canvas, x1, y1, x2, y2, color, "plate", p.confidence)

        if p.plate_text:
            _draw_plate_text(canvas, p.plate_text, x1, y1)

        if p.vehicle_details:
            _draw_details_panel(canvas, p.vehicle_details, x2, y1)

    return canvas


def _draw_box(
    canvas: np.ndarray,
    x1: int, y1: int, x2: int, y2: int,
    color: tuple[int, int, int],
    label: str,
    confidence: float,
) -> None:
    """Draw a rounded bounding box with class + confidence label."""
    cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

    text = f"{label} {confidence:.2f}"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(canvas, (x1, y1 - th - 6), (x1 + tw + 6, y1), color, -1)
    cv2.putText(
        canvas, text, (x1 + 3, y1 - 3),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_TEXT, 1, cv2.LINE_AA,
    )


def _draw_plate_text(
    canvas: np.ndarray,
    plate_text: str,
    x1: int, y1: int,
) -> None:
    """Draw the OCR'd plate number below the plate bounding box."""
    text = f"Plate: {plate_text}"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    label_y = y1 + th + 10
    cv2.rectangle(
        canvas,
        (x1, label_y - 2),
        (x1 + tw + 6, label_y + th + 4),
        (0, 0, 0), -1,
    )
    cv2.putText(
        canvas, text, (x1 + 3, label_y + th),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA,
    )


def _draw_details_panel(
    canvas: np.ndarray,
    details: Any,
    x2: int, y1: int,
) -> None:
    """Draw a semi-transparent info panel with vehicle details."""
    lines = [
        f"Reg: {details.registration_number}",
        f"Owner: {details.owner_name or 'N/A'}",
        f"Model: {details.manufacturer or ''} {details.model_name or ''}",
        f"Year: {details.manufacturing_year or 'N/A'}",
        f"Fuel: {details.fuel_type or 'N/A'}",
        f"Insurance: {details.insurance_expiry or 'N/A'}",
        f"Source: {details.source}",
    ]
    panel_w = 260
    line_h = 18
    panel_h = len(lines) * line_h + 10
    panel_x1 = max(0, x2 - panel_w)
    panel_y1 = y1
    panel_x2 = min(canvas.shape[1] - 1, x2)
    panel_y2 = min(canvas.shape[0] - 1, y1 + panel_h)

    overlay = canvas.copy()
    cv2.rectangle(overlay, (panel_x1, panel_y1), (panel_x2, panel_y2), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.85, canvas, 0.15, 0, canvas)
    cv2.rectangle(canvas, (panel_x1, panel_y1), (panel_x2, panel_y2), (100, 100, 100), 1)

    for i, line in enumerate(lines):
        y = panel_y1 + 12 + i * line_h
        cv2.putText(
            canvas, line, (panel_x1 + 5, y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA,
        )
