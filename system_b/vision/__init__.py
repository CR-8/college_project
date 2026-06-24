"""Vehicle ANPR subsystem — YOLO detection + OCR + Indian govt portal integration.

Pipeline flow:
    Camera/Video frame
        → YOLO vehicle detection (ultralytics)
        → License plate region cropping
        → OCR via EasyOCR
        → Indian registration number validation (regex)
        → VAHAN/Parivahan portal lookup
        → Airtable cross-reference
        → Display overlay with vehicle details
"""
