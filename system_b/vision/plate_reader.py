"""License plate OCR — Indian number-plate recognition (EasyOCR).

Accuracy-oriented rewrite. The previous version cropped a guessed strip and binarised
it before OCR, which fought EasyOCR (a natural-image model) and lost most reads. This
version instead:

* upscales the region and boosts contrast with CLAHE (no destructive thresholding);
* runs EasyOCR with a character **allowlist** and lets its own detector localise the
  plate text anywhere in the region;
* **assembles** multi-box reads (``KA01`` + ``AB1234`` → ``KA01AB1234``);
* applies **structure-aware** confusion correction (letters in the state code, digits
  in the number) rather than a blind ``O→0`` replace.

Public API used by the pipeline:
    PlateReader.read_region(bgr)  -> (plate_str | None, confidence)
    PlateReader.read_plate(bgr)   -> plate_str | None   (back-compat thin wrapper)
"""

from __future__ import annotations

import logging
import re

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Characters EasyOCR is allowed to emit for plates.
ALLOWLIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"

# Canonical Indian plate shape on a cleaned (no separators) string:
#   2 state letters · 1-2 RTO digits · 0-3 series letters · 3-4 number digits
_PLATE_RE = re.compile(r"^[A-Z]{2}[0-9]{1,2}[A-Z]{0,3}[0-9]{3,4}$")
# "Bharat" (BH) series: 2 digits · BH · 4 digits · 1-2 letters
_BH_RE = re.compile(r"^[0-9]{2}BH[0-9]{4}[A-Z]{1,2}$")

STATE_CODES = {
    "AN", "AP", "AR", "AS", "BR", "CH", "CG", "DD", "DL", "DN", "GA", "GJ", "HR",
    "HP", "JH", "JK", "KA", "KL", "LA", "LD", "MH", "ML", "MN", "MP", "MZ", "NL",
    "OD", "OR", "PB", "PY", "RJ", "SK", "TN", "TR", "TS", "UK", "UP", "UA", "WB",
}

# Position-aware character confusion maps.
_TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "J": "1", "Z": "2",
             "S": "5", "B": "8", "G": "6", "A": "4", "T": "7"}
_TO_LETTER = {"0": "O", "1": "I", "2": "Z", "4": "A", "5": "S", "6": "G", "8": "B", "7": "T"}


def _to_digits(s: str) -> str:
    return "".join(_TO_DIGIT.get(c, c) for c in s)


def _to_letters(s: str) -> str:
    return "".join(_TO_LETTER.get(c, c) for c in s)


def normalize_plate(raw: str | None) -> str | None:
    """Clean + correct an OCR token into a valid Indian plate, or ``None``."""
    s = re.sub(r"[^A-Z0-9]", "", (raw or "").upper())
    if not (6 <= len(s) <= 11):
        return None

    candidates = [s]
    if len(s) >= 8:
        # Force state letters at the front and digits at the tail.
        candidates.append(_to_letters(s[:2]) + s[2:-4] + _to_digits(s[-4:]))
        candidates.append(_to_letters(s[:2]) + _to_digits(s[2:4]) + s[4:-4] + _to_digits(s[-4:]))

    # Prefer a real state code, then any well-formed plate.
    for require_state in (True, False):
        for c in candidates:
            if _PLATE_RE.match(c) and (not require_state or c[:2] in STATE_CODES):
                return c
            if _BH_RE.match(c):
                return c
    return None


def extract_plate(results: list) -> tuple[str | None, float]:
    """Pick the best plate from EasyOCR ``readtext`` results.

    ``results`` is a list of ``(box, text, confidence)``. Tries contiguous joins of up
    to four reading-order tokens so split reads are reassembled.
    """
    items = []
    for box, text, conf in results:
        clean = re.sub(r"[^A-Z0-9]", "", str(text).upper())
        if clean:
            ys = [p[1] for p in box]
            xs = [p[0] for p in box]
            items.append((min(ys), min(xs), clean, float(conf)))
    if not items:
        return None, 0.0
    # Reading order: top-to-bottom (bucketed), then left-to-right.
    items.sort(key=lambda r: (round(r[0] / 20.0), r[1]))

    best: str | None = None
    best_conf = 0.0
    n = len(items)
    for i in range(n):
        for j in range(i + 1, min(i + 4, n) + 1):
            toks = items[i:j]
            joined = "".join(t[2] for t in toks)
            conf = sum(t[3] for t in toks) / len(toks)
            plate = normalize_plate(joined)
            if plate and conf > best_conf:
                best, best_conf = plate, conf
    return best, best_conf


def _enhance(region: np.ndarray) -> np.ndarray:
    """Right-size for OCR (upscale tiny crops, downscale huge frames) + CLAHE contrast."""
    img = region
    h, w = img.shape[:2]
    if w > 0:
        if w < 480:                          # tiny crop → upscale so text is legible
            scale = 480.0 / w
            img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
        elif w > 1280:                       # huge frame → downscale to bound OCR time
            scale = 1280.0 / w
            img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)


class PlateReader:
    """OCR engine for Indian vehicle license plates (EasyOCR)."""

    def __init__(self, reader=None, lang: list[str] | None = None, gpu: bool = True) -> None:
        self._reader = reader
        self._lang = lang or ["en"]
        self._gpu = gpu and _torch_cuda()
        self._initialized = reader is not None

    def _lazy_init(self) -> None:
        if self._initialized:
            return
        import easyocr

        logger.info("Initializing EasyOCR (lang=%s, gpu=%s)", self._lang, self._gpu)
        self._reader = easyocr.Reader(self._lang, gpu=self._gpu)
        self._initialized = True

    def _ocr(self, region: np.ndarray) -> list:
        """Run EasyOCR on an enhanced region with plate-friendly settings."""
        proc = _enhance(region)
        mag = 1.0 if proc.shape[1] >= 640 else 1.8  # only magnify small crops
        try:
            return self._reader.readtext(
                proc, allowlist=ALLOWLIST, detail=1, paragraph=False,
                mag_ratio=mag, text_threshold=0.5, low_text=0.3,
                width_ths=0.9, canvas_size=1280,
            )
        except Exception as exc:  # noqa: BLE001 — fall back to default params.
            logger.debug("readtext(allowlist) failed (%s); retrying plain", exc)
            return self._reader.readtext(proc)

    def read_region(self, region: np.ndarray) -> tuple[str | None, float]:
        """Return ``(plate, confidence)`` read anywhere in ``region``."""
        if region is None or region.size == 0 or region.shape[0] < 8 or region.shape[1] < 16:
            return None, 0.0
        self._lazy_init()
        plate, conf = extract_plate(self._ocr(region))
        if plate:
            logger.info("Plate OCR: %s (conf=%.2f)", plate, conf)
        return plate, conf

    def read_plate(self, region: np.ndarray) -> str | None:
        """Back-compat wrapper returning just the plate string (or ``None``)."""
        return self.read_region(region)[0]


class DummyPlateReader:
    """No-op reader for environments without EasyOCR."""

    def __init__(self) -> None:
        logger.warning("Using DummyPlateReader — OCR disabled")

    def read_region(self, region: np.ndarray) -> tuple[str | None, float]:
        return None, 0.0

    def read_plate(self, region: np.ndarray) -> str | None:
        return None


def _torch_cuda() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except ImportError:
        return False
