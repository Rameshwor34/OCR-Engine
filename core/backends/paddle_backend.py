"""
core/backends/paddle_backend.py
Wraps the existing OCREngine behind OCRBackend. ocr_engine.py is not modified.
"""
from pathlib import Path
from ocr_engine import OCREngine
from core.backends.base import OCRBackend
from core.config import USE_HANDWRITING_FALLBACK


class PaddleOCRBackend(OCRBackend):
    def __init__(self, **engine_kwargs):
        engine_kwargs.setdefault("use_handwriting_fallback", USE_HANDWRITING_FALLBACK)
        self._engine = OCREngine(**engine_kwargs)

    def process(self, path: str | Path, page_range: tuple[int, int] | None = None) -> dict:
        return self._engine.process_file(path, page_range=page_range)