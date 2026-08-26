"""
core/ocr_service.py
The interface the rest of your project calls:

    from core.ocr_service import OCRService
    result = OCRService().process_document("file.pdf").to_dict()

Handles per-page failure isolation (PDFs), content-hash caching, and
confidence-gated preprocessing retries, without knowing anything about
PaddleOCR internals.
"""
from pathlib import Path
import tempfile

import cv2
import fitz  # only used here to count PDF pages before looping

from core.backends.base import OCRBackend
from core.backends.paddle_backend import PaddleOCRBackend
from core.cache import get_cached, set_cached
from core.logging_config import setup_logging, timer
from core.models.ocr_result import DocumentResult, PageResult
from core.preprocessing import PreprocessingPipeline

logger = setup_logging()


class OCRService:
    def __init__(self, backend: OCRBackend | None = None):
        self.backend = backend or PaddleOCRBackend()

    def process_document(self, path: str | Path, preprocessing: str | list = "none") -> DocumentResult:
        path = Path(path)
        ext = path.suffix.lower()

        # Preprocessing currently applies to standalone image files only.
        # PDFs rasterize pages inside ocr_engine.py itself.
        if preprocessing != "none" and ext in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}:
            path = self._preprocess_image_to_temp(path, preprocessing)

        cached = get_cached(path)
        if cached is not None:
            logger.info(f"Cache hit for {path.name}")
            return DocumentResult(
                path=cached["document"], source_type=cached["source_type"],
                total_pages=cached["total_pages"],
                pages=[PageResult(
                    page_num=p["page"], text=p["text"], source=p["source"],
                    confidence=p["confidence"], status=p["status"],
                    error=p["error"], processing_time=p["processing_time"],
                ) for p in cached["pages"]],
                processing_time=cached["processing_time"], cache_hit=True,
            )

        with timer() as total_t:
            pages = (self._process_pdf_page_by_page(path) if ext == ".pdf"
                      else self._process_whole_file(path))

        result = DocumentResult(
            path=str(path), source_type=ext.lstrip("."), pages=pages,
            total_pages=len(pages), processing_time=total_t.elapsed,
        )
        if not result.failed_pages:
            set_cached(path, result.to_dict())
        return result

    def _process_pdf_page_by_page(self, path: Path) -> list:
        doc = fitz.open(str(path))
        total_pages = len(doc)
        doc.close()

        pages = []
        for i in range(1, total_pages + 1):
            with timer() as page_t:
                try:
                    raw_page = self.backend.process(path, page_range=(i, i))["pages"][0]
                    page_result = PageResult(
                        page_num=raw_page["page_num"], text=raw_page["text"],
                        source=raw_page["source"], confidence=raw_page["confidence"],
                    )
                    page_result = self._retry_low_confidence_page(path, page_result, page_num=i)
                    pages.append(page_result)
                except Exception as e:
                    logger.error(f"Page {i} failed: {e}")
                    pages.append(PageResult(
                        page_num=i, text="", source="ocr", confidence=None,
                        status="failed", error=str(e),
                    ))
            pages[-1].processing_time = page_t.elapsed
        return pages

    def _process_whole_file(self, path: Path) -> list:
        try:
            raw = self.backend.process(path)
        except Exception as e:
            logger.error(f"{path.name} failed entirely: {e}")
            return [PageResult(page_num=1, text="", source="ocr", confidence=None,
                                status="failed", error=str(e))]

        return [PageResult(page_num=p["page_num"], text=p["text"],
                            source=p["source"], confidence=p["confidence"])
                for p in raw["pages"]]

    def _preprocess_image_to_temp(self, path: Path, mode: str | list) -> Path:
        img = cv2.imread(str(path))
        if img is None:
            return path  # let the backend raise its own clear error
        processed, _ = PreprocessingPipeline(mode).run(img)
        tmp = Path(tempfile.gettempdir()) / f"preprocessed_{path.stem}.png"
        cv2.imwrite(str(tmp), processed)
        return tmp

    def _retry_low_confidence_page(self, path: Path, page_result: PageResult,
                                     page_num: int, retry_threshold: float = 0.85) -> PageResult:
        """If a page's OCR confidence is below retry_threshold, re-run just
        that page through the 'auto' preprocessing pipeline and keep
        whichever result scored higher. Never makes a page worse."""
        if page_result.confidence is None or page_result.confidence >= retry_threshold:
            return page_result

        doc = fitz.open(str(path))
        page = doc[page_num - 1]
        pix = page.get_pixmap(matrix=fitz.Matrix(300 / 72, 300 / 72))
        img_bytes = pix.tobytes("png")
        doc.close()

        import numpy as np
        arr = np.frombuffer(img_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return page_result

        processed, stages_used = PreprocessingPipeline("auto").run(img)
        tmp = Path(tempfile.gettempdir()) / f"retry_{path.stem}_p{page_num}.png"
        cv2.imwrite(str(tmp), processed)

        retry_raw = self.backend.process(tmp)["pages"][0]
        retry_conf = retry_raw["confidence"] or 0.0

        if retry_conf > page_result.confidence:
            logger.info(f"Preprocessing retry improved page {page_num}: "
                        f"{page_result.confidence:.4f} -> {retry_conf:.4f}")
            return PageResult(
                page_num=page_result.page_num, text=retry_raw["text"],
                source=f"{retry_raw['source']}+preprocessed", confidence=retry_conf,
            )
        return page_result