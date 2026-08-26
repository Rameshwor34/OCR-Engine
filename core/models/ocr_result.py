"""
core/models/ocr_result.py
Structured OCR output consumed by the rest of the project instead of raw dicts.
"""
from dataclasses import dataclass, field
from typing import Optional
from core.config import confidence_tier


@dataclass
class PageResult:
    page_num: int | str
    text: str
    source: str
    confidence: Optional[float]
    status: str = "success"
    error: Optional[str] = None
    processing_time: Optional[float] = None

    @property
    def tier(self) -> Optional[str]:
        return confidence_tier(self.confidence)

    def to_dict(self) -> dict:
        return {
            "page": self.page_num, "text": self.text, "source": self.source,
            "confidence": self.confidence, "confidence_tier": self.tier,
            "status": self.status, "error": self.error,
            "processing_time": self.processing_time,
        }


@dataclass
class DocumentResult:
    path: str
    source_type: str
    pages: list = field(default_factory=list)
    total_pages: int = 0
    processing_time: Optional[float] = None
    cache_hit: bool = False

    @property
    def average_confidence(self) -> Optional[float]:
        scored = [p.confidence for p in self.pages if p.confidence is not None]
        return sum(scored) / len(scored) if scored else None

    @property
    def failed_pages(self) -> list:
        return [p.page_num for p in self.pages if p.status == "failed"]

    @property
    def low_confidence_pages(self) -> list:
        return [p.page_num for p in self.pages if p.tier == "low"]

    def to_dict(self) -> dict:
        return {
            "document": self.path, "source_type": self.source_type,
            "total_pages": self.total_pages,
            "average_confidence": self.average_confidence,
            "failed_pages": self.failed_pages,
            "low_confidence_pages": self.low_confidence_pages,
            "processing_time": self.processing_time,
            "cache_hit": self.cache_hit,
            "pages": [p.to_dict() for p in self.pages],
        }