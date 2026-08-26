"""
core/backends/base.py
Every OCR backend implements this. Callers depend on this interface,
not on PaddleOCR/TrOCR directly.
"""
from abc import ABC, abstractmethod
from pathlib import Path


class OCRBackend(ABC):
    @abstractmethod
    def process(self, path: str | Path, page_range: tuple[int, int] | None = None) -> dict:
        """Must return the same shape OCREngine.process_file() returns."""
        raise NotImplementedError