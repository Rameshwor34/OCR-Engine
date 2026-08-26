"""
core/config.py
Centralized, tweakable settings for the OCR service layer.
"""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

OCR_CONFIDENCE_THRESHOLD = 0.75
CONFIDENCE_HIGH = 0.85
CONFIDENCE_ACCEPTABLE = 0.75


def confidence_tier(confidence: float | None) -> str | None:
    if confidence is None:
        return None
    if confidence >= CONFIDENCE_HIGH:
        return "high"
    if confidence >= CONFIDENCE_ACCEPTABLE:
        return "acceptable"
    return "low"


CACHE_DIR = BASE_DIR / ".cache" / "ocr_results"
CACHE_ENABLED = True

# Off by default — the 38-page benchmark showed PaddleOCR alone clears
# threshold on real handwritten material. Flip on only if a concrete
# document type actually fails.
USE_HANDWRITING_FALLBACK = False

# "auto" | "none" | explicit list, e.g. ["resolution", "grayscale", "contrast", "deskew"]
PREPROCESSING_MODE = "none"  # off by default — enable per-document via OCRService