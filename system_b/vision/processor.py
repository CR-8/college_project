"""Video-frame ANPR pipeline — detection, OCR, and VAHAN lookup.

For each frame:
    1. YOLO detects vehicles (and counts them).
    2. Each vehicle crop (slightly padded) is OCR'd for a plate — EasyOCR localises the
       plate text itself, which is far more reliable than a guessed crop. If no vehicle
       yields a plate, a single whole-frame OCR pass is tried.
    3. Validated plate numbers are looked up via the VAHAN client (cached per plate).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import numpy as np

from system_b.vision.detector import Detection, VehicleDetector
from system_b.vision.overlay import draw_annotations
from system_b.vision.vahan_client import VahanClient, VehicleDetails

logger = logging.getLogger(__name__)


@dataclass
class ProcessedPlate:
    """Result of OCR + VAHAN lookup for one plate detection."""

    plate_text: str | None
    confidence: float
    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2
    vehicle_details: VehicleDetails | None = None
    vehicle_reg: str | None = None
    lookup_error: str | None = None


@dataclass
class ProcessedFrame:
    """Complete results for one processed frame."""

    vehicles: list[Detection]
    plates: list[ProcessedPlate]
    annotated: np.ndarray
    processing_time_ms: float = 0.0
    vehicle_count: int = 0

    @property
    def detected_plates(self) -> list[ProcessedPlate]:
        return [p for p in self.plates if p.plate_text is not None]


class FrameProcessor:
    """Orchestrates the full ANPR pipeline for each video frame."""

    def __init__(
        self,
        detector: VehicleDetector,
        plate_reader,
        vahan_client: VahanClient | None = None,
        cache_results: bool = True,
    ) -> None:
        self._detector = detector
        self._plate_reader = plate_reader
        self._vahan = vahan_client
        self._cache_results = cache_results
        self._plate_cache: dict[str, VehicleDetails | None] = {}

    @property
    def has_vahan(self) -> bool:
        return self._vahan is not None

    def process_frame(self, frame: np.ndarray) -> ProcessedFrame:
        """Detect + count vehicles and read plates from a single BGR frame."""
        t0 = time.perf_counter()
        h, w = frame.shape[:2]
        det_result = self._detector.detect(frame)
        processed: list[ProcessedPlate] = []
        seen: set[str] = set()

        for v in det_result.vehicles:
            pad_x, pad_y = int(v.width * 0.06), int(v.height * 0.06)
            x1, y1 = max(0, v.x1 - pad_x), max(0, v.y1 - pad_y)
            x2, y2 = min(w, v.x2 + pad_x), min(h, v.y2 + pad_y)
            plate, conf = self._read(frame[y1:y2, x1:x2])
            if not plate or plate in seen:
                continue
            seen.add(plate)
            details, err = self._lookup(plate)
            processed.append(ProcessedPlate(
                plate_text=plate, confidence=conf, bbox=(v.x1, v.y1, v.x2, v.y2),
                vehicle_details=details, vehicle_reg=v.class_name, lookup_error=err,
            ))

        # Whole-frame fallback when no vehicle yielded a plate (e.g. close-up shot).
        if not processed:
            plate, conf = self._read(frame)
            if plate:
                details, err = self._lookup(plate)
                processed.append(ProcessedPlate(
                    plate_text=plate, confidence=conf,
                    bbox=(0, 0, min(w, 200), min(h, 60)),
                    vehicle_details=details, vehicle_reg=None, lookup_error=err,
                ))

        annotated = draw_annotations(frame, det_result.vehicles, processed)
        elapsed = (time.perf_counter() - t0) * 1000
        return ProcessedFrame(
            vehicles=det_result.vehicles, plates=processed, annotated=annotated,
            processing_time_ms=elapsed, vehicle_count=len(det_result.vehicles),
        )

    def clear_cache(self) -> None:
        self._plate_cache.clear()

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    def _read(self, crop: np.ndarray) -> tuple[str | None, float]:
        """Read a plate from a crop, tolerant of reader API differences."""
        if crop is None or crop.size == 0:
            return None, 0.0
        reader = self._plate_reader
        if hasattr(reader, "read_region"):
            return reader.read_region(crop)
        return reader.read_plate(crop), 0.5

    def _lookup(self, plate_text: str) -> tuple[VehicleDetails | None, str | None]:
        """VAHAN lookup with per-plate caching; never raises."""
        plate_clean = plate_text.upper().replace(" ", "").replace("-", "")
        if self._cache_results and plate_clean in self._plate_cache:
            return self._plate_cache[plate_clean], None
        if not self._vahan:
            return None, None
        try:
            details = self._vahan.lookup(plate_clean)
            if self._cache_results:
                self._plate_cache[plate_clean] = details
            return details, None
        except Exception as exc:  # noqa: BLE001
            logger.warning("VAHAN lookup failed for %s: %s", plate_text, exc)
            return None, str(exc)
