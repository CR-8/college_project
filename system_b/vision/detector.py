"""YOLO-based vehicle detection — bounding boxes, classes, confidence.

Uses Ultralytics YOLO (latest stable model). Detects vehicles (car, bike, bus, truck, auto)
and license plates. Returns normalized bounding boxes with class labels.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Vehicle class IDs in COCO / YOLO (common subset)
_VEHICLE_CLASSES: dict[int, str] = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
    1: "bicycle",
}

# License plate class ID — YOLO models may not have this natively;
# we train a small classifier or use heuristic crop from vehicle box bottom.
_LP_CLASS_ID = 999  # placeholder if model has plate class


@dataclass
class Detection:
    """One detected object in a video frame."""

    class_id: int
    class_name: str
    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int
    center_x: float = 0.0
    center_y: float = 0.0

    def __post_init__(self) -> None:
        self.center_x = (self.x1 + self.x2) / 2.0
        self.center_y = (self.y1 + self.y2) / 2.0

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    @property
    def area(self) -> int:
        return self.width * self.height

    def iou(self, other: Detection) -> float:
        """Intersection-over-Union with another detection."""
        xa = max(self.x1, other.x1)
        ya = max(self.y1, other.y1)
        xb = min(self.x2, other.x2)
        yb = min(self.y2, other.y2)
        inter = max(0, xb - xa) * max(0, yb - ya)
        union = self.area + other.area - inter
        return inter / union if union else 0.0


@dataclass
class FrameResult:
    """Results of processing one video frame."""

    vehicles: list[Detection] = field(default_factory=list)
    plates: list[Detection] = field(default_factory=list)
    annotated: np.ndarray | None = None


class VehicleDetector:
    """YOLO-based vehicle + license plate detector.

    Args:
        model_path: Path to a YOLO model file (``.pt``). If ``None``, downloads the
            latest Ultralytics YOLO model (``yolo11n.pt`` by default).
        conf_threshold: Minimum confidence for detections.
        iou_threshold: NMS IoU threshold.
        device: Inference device (``"cpu"``, ``"cuda:0"``, or ``None`` for auto).
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        device: str | None = None,
        imgsz: int = 960,
    ) -> None:
        self._conf = conf_threshold
        self._iou = iou_threshold
        self._imgsz = imgsz
        self._device = device or ("cuda:0" if _cuda_available() else "cpu")

        from ultralytics import YOLO

        if model_path:
            model_path = str(model_path)
        else:
            model_path = "yolo11n.pt"
        logger.info("Loading YOLO model: %s (device=%s)", model_path, self._device)
        self._model = YOLO(model_path)

    @property
    def model_name(self) -> str:
        return str(self._model.model_name) if hasattr(self._model, "model_name") else "YOLO"

    def detect(self, frame: np.ndarray) -> FrameResult:
        """Run inference on a single BGR frame.

        Returns:
            A :class:`FrameResult` with detected vehicles, plates, and annotated image.
        """
        results = self._model(
            frame,
            conf=self._conf,
            iou=self._iou,
            imgsz=self._imgsz,
            device=self._device,
            verbose=False,
        )[0]

        vehicles: list[Detection] = []
        plates: list[Detection] = []

        if results.boxes is not None:
            for box, cls_id, conf in zip(
                results.boxes.xyxy.cpu().numpy(),
                results.boxes.cls.cpu().numpy().astype(int),
                results.boxes.conf.cpu().numpy(),
            ):
                x1, y1, x2, y2 = map(int, box)
                class_name = self._model.names.get(cls_id, f"class_{cls_id}")
                det = Detection(
                    class_id=cls_id,
                    class_name=class_name,
                    confidence=float(conf),
                    x1=x1, y1=y1, x2=x2, y2=y2,
                )
                if cls_id in _VEHICLE_CLASSES:
                    vehicles.append(det)
                elif class_name.lower() in ("license plate", "number plate", "plate"):
                    plates.append(det)

        # Heuristic: if no plates detected, crop from bottom of each vehicle box
        if not plates and vehicles:
            plates = self._heuristic_plates(frame, vehicles)

        annotated = results.plot() if results.boxes is not None else frame.copy()

        return FrameResult(vehicles=vehicles, plates=plates, annotated=annotated)

    @staticmethod
    def _heuristic_plates(frame: np.ndarray, vehicles: list[Detection]) -> list[Detection]:
        """Crop the lower portion of each vehicle bounding box as a potential plate region."""
        h, w = frame.shape[:2]
        plates: list[Detection] = []
        for v in vehicles:
            plate_h = int(v.height * 0.2)
            plate_y1 = v.y2 - plate_h
            plate_y2 = v.y2
            margin = int(v.width * 0.1)
            plate_x1 = max(0, v.x1 + margin)
            plate_x2 = min(w, v.x2 - margin)
            if plate_x2 > plate_x1 and plate_y2 > plate_y1:
                plates.append(Detection(
                    class_id=_LP_CLASS_ID,
                    class_name="plate_heuristic",
                    confidence=v.confidence * 0.6,
                    x1=plate_x1, y1=plate_y1, x2=plate_x2, y2=plate_y2,
                ))
        return plates


def _cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False
