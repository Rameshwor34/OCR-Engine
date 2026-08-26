"""
ocr_engine.py

OCR Engine for:
- Images (photos, scans, handwriting)
- Scanned PDFs (CamScanner, flatbed, mixed)
- Digital / native-text PDFs
- DOCX (text + embedded images)
- PPTX (text + embedded images per slide)

Extracted text is consumed by ai_detector.py (Naive Bayes AI/human
text classifier) — accuracy of extraction directly affects downstream
classification quality.

Author: Rameshwar Poudel
"""

import gc
import os
import re
import sys
import unicodedata
from pathlib import Path
import io
import logging


def _prepare_paddle_dll_search_path() -> list:
    """Register pip-installed CUDA DLL folders before importing Paddle."""
    if os.name != "nt":
        return []

    # Use the interpreter actually running this module.  The project keeps
    # separate .venv and .venv_paddle environments; hard-coding one of them
    # can make Windows load CUDA DLLs from a different environment.
    site_packages = Path(sys.executable).resolve().parent.parent / "Lib" / "site-packages"
    if not site_packages.is_dir():
        site_packages = Path(os.__file__).resolve().parents[1] / "Lib" / "site-packages"

    dll_dirs = []
    torch_lib = site_packages / "torch" / "lib"
    if torch_lib.is_dir():
        # Torch bundles a matched CUDA 12.x set. It must win over any
        # similarly named DLLs from a different CUDA package or PATH entry.
        dll_dirs.append(torch_lib)

    nvidia_root = site_packages / "nvidia"
    if nvidia_root.is_dir():
        dll_dirs.extend(sorted(path for path in nvidia_root.glob("*/bin") if path.is_dir()))

    paddle_root = site_packages / "paddle"
    if paddle_root.is_dir():
        dll_dirs.extend(sorted(path.parent for path in paddle_root.rglob("*.dll") if path.is_file()))

    registered = []
    for directory in dll_dirs:
        if directory not in registered:
            registered.append(os.add_dll_directory(str(directory)))
    return registered


_PADDLE_DLL_DIRECTORIES = _prepare_paddle_dll_search_path()

try:
    import paddle
except ImportError as error:
    raise RuntimeError(
        "Paddle is not installed in the active Python environment. "
        "Activate .venv and install requirements.txt."
    ) from error

import fitz  # PyMuPDF
import cv2
import numpy as np
from PIL import Image
from docx import Document
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE

from paddleocr import PaddleOCR

# ---------------------------------------------------------------------------
# Module-level logger
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(levelname)s | %(name)s | %(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)


class OCREngine:
    """
    Unified OCR engine supporting images, PDFs, DOCX, and PPTX.

    Digital documents → native text extraction (fast, lossless).
    Scanned / image-based → PaddleOCR (PP-OCRv5).
    Handwritten text   → optional TrOCR fallback for low-confidence lines.

    The public entry point is ``process_file(path)``, which returns a dict
    suitable for consumption by downstream modules (ai_detector.py, etc.).
    """

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def __init__(
        self,
        temp_folder="temp",
        output_folder="output",
        use_handwriting_fallback=False,
        handwriting_conf_threshold=0.60,
    ):
        logger.info("Initializing PaddleOCR...")

        # Use GPU automatically for a CUDA-enabled Paddle build. Set
        # PADDLEOCR_DEVICE=cpu to force CPU, or gpu:0 to select a GPU.
        requested_device = os.environ.get("PADDLEOCR_DEVICE", "auto").strip().lower()
        if requested_device == "auto":
            requested_device = "gpu:0" if paddle.is_compiled_with_cuda() else "cpu"
        if requested_device.startswith("gpu") and not paddle.is_compiled_with_cuda():
            logger.warning("GPU requested but Paddle has no CUDA support; using CPU.")
            requested_device = "cpu"

        self.ocr = None
        if requested_device.startswith("gpu"):
            try:
                logger.info("Attempting PaddleOCR initialization on %s...", requested_device)
                self.ocr = PaddleOCR(
                    lang="en",
                    use_textline_orientation=True,
                    device=requested_device,
                )
                logger.info("PaddleOCR loaded successfully (GPU).")
            except Exception as e:
                logger.warning(f"PaddleOCR GPU init failed ({e}); falling back to CPU...")
                self.ocr = None

        if self.ocr is None:
            try:
                self.ocr = PaddleOCR(
                    lang="en",
                    use_textline_orientation=True,
                    device="cpu",
                )
                logger.info("PaddleOCR loaded successfully (CPU).")
            except Exception as e2:
                logger.error(f"PaddleOCR CPU init failed: {e2}")
                raise

        self.supported_images = {
            ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp",
        }
        self.supported_documents = {".pdf", ".docx", ".pptx"}

        # Anchor paths relative to *this* module file, not the cwd.
        base = Path(__file__).parent
        self.temp_folder = base / temp_folder
        self.output_folder = base / output_folder
        self.temp_folder.mkdir(exist_ok=True)
        self.output_folder.mkdir(exist_ok=True)

        # Below this character count on a PDF page, treat as scanned.
        self.native_text_threshold = 20

        # ---- Handwriting fallback (TrOCR) ----
        # Off by default: transformers + torch are heavy, and most documents
        # are printed text where PP-OCR alone is already excellent.
        # When enabled, any detected line with PP-OCR confidence below
        # handwriting_conf_threshold gets cropped and re-recognized with
        # TrOCR, which is specifically trained on handwritten text.
        self.use_handwriting_fallback = use_handwriting_fallback
        self.handwriting_conf_threshold = handwriting_conf_threshold
        self._trocr_processor = None
        self._trocr_model = None
        # Once a load attempt fails, don't retry the (expensive) load on
        # every subsequent low-confidence line — fail fast instead.
        self._trocr_load_failed = False

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def process_file(self, path: str | Path, page_range: tuple[int, int] | None = None) -> dict:
        """
        page_range: optional (start, end) tuple, 1-indexed, inclusive.
                    e.g. (1, 5) processes only pages 1 through 5.
                    None (default) processes the entire document.
                    Only applies to PDFs — ignored for images/docx/pptx.
        """
        path = Path(path)
        ext = path.suffix.lower()

        if ext in self.supported_images:
            return self._process_image(path)
        elif ext == ".pdf":
            return self._process_pdf(path, page_range=page_range)
        elif ext == ".docx":
            return self._process_docx(path)
        elif ext == ".pptx":
            return self._process_pptx(path)
        else:
            raise ValueError(f"Unsupported file type: {ext}")
    # ------------------------------------------------------------------
    # Text post-processing (cleans output for ai_detector.py)
    # ------------------------------------------------------------------

    @staticmethod
    def _postprocess_text(text: str) -> str:
        """
        Normalises extracted text so downstream Naive Bayes classification
        isn't thrown off by OCR / layout artifacts.

        Steps:
        1. Unicode NFKC normalisation (curly quotes → straight, ﬁ → fi, etc.)
        2. Replace common typographic characters with ASCII equivalents.
        3. Collapse runs of blank lines / whitespace.
        4. Strip isolated bullet characters that aren't part of content.
        5. Normalise line endings.
        """
        if not text:
            return ""

        # 1. Unicode NFKC — canonical decomposition + compatibility compose.
        text = unicodedata.normalize("NFKC", text)

        # 2. Typographic → ASCII.
        replacements = {
            "\u2018": "'", "\u2019": "'",   # curly single quotes
            "\u201c": '"', "\u201d": '"',   # curly double quotes
            "\u2013": "-", "\u2014": "-",   # en-dash, em-dash
            "\u2026": "...",                # ellipsis
            "\u00a0": " ",                  # non-breaking space
            "\u200b": "",                   # zero-width space
            "\ufeff": "",                   # BOM
        }
        for old, new in replacements.items():
            text = text.replace(old, new)

        # 3. Collapse excessive blank lines (3+ → 2).
        text = re.sub(r"\n{3,}", "\n\n", text)

        # 4. Strip lines that are only bullet characters (•, ●, ◦, ▪, ■)
        #    with optional whitespace — these are layout artifacts.
        text = re.sub(r"^[ \t]*[•●◦▪■][ \t]*$", "", text, flags=re.MULTILINE)

        # 5. Collapse runs of spaces on a single line.
        text = re.sub(r"[ \t]{2,}", " ", text)

        # 6. Strip leading/trailing whitespace per line, then globally.
        lines = [line.strip() for line in text.splitlines()]
        text = "\n".join(lines).strip()

        # 7. Re-collapse blank lines that step 4 may have introduced.
        text = re.sub(r"\n{3,}", "\n\n", text)

        return text

    # ------------------------------------------------------------------
    # TrOCR handwriting fallback (lazy-loaded)
    # ------------------------------------------------------------------

    def _get_trocr(self):
        """Lazily loads TrOCR the first time it's actually needed."""
        if self._trocr_processor is not None:
            return self._trocr_processor, self._trocr_model

        if self._trocr_load_failed:
            # Already failed once this run — fail fast instead of retrying
            # the full (expensive) load procedure on every low-confidence line.
            raise RuntimeError(
                "TrOCR already failed to load earlier in this run; skipping retry. "
                "Fix the underlying install issue and restart."
            )

        logger.info("Loading TrOCR handwriting model (first use, may take a moment)...")

        # Captured as a plain string (not the exception object) because
        # Python auto-deletes an `except ... as e:` binding at the end of
        # its block — referencing `e` again in a later except block raises
        # UnboundLocalError, which was masking the real error before.
        primary_error_msg = None

        # ----------------------------------------------------------
        # Preferred: use TrOCRProcessor.from_pretrained() which
        # handles tokenizer internals automatically.
        # ----------------------------------------------------------
        try:
            from transformers import TrOCRProcessor, VisionEncoderDecoderModel

            self._trocr_processor = TrOCRProcessor.from_pretrained(
                "microsoft/trocr-small-handwritten"
            )
            self._trocr_model = VisionEncoderDecoderModel.from_pretrained(
                "microsoft/trocr-small-handwritten"
            )
            logger.info("TrOCR loaded (TrOCRProcessor).")
            return self._trocr_processor, self._trocr_model

        except Exception as e:
            primary_error_msg = str(e)
            logger.warning(f"TrOCRProcessor.from_pretrained() failed: {primary_error_msg}")
            logger.info("Falling back to manual ViTImageProcessor + AutoTokenizer...")

        # ----------------------------------------------------------
        # Fallback: build processor manually.
        # trocr-small-handwritten's auto-detection is occasionally
        # broken; this path handles that gracefully.
        # ----------------------------------------------------------
        try:
            from transformers import (
                ViTImageProcessor,
                AutoTokenizer,
                TrOCRProcessor,
                VisionEncoderDecoderModel,
            )

            image_processor = ViTImageProcessor.from_pretrained(
                "microsoft/trocr-small-handwritten"
            )
            tokenizer = AutoTokenizer.from_pretrained(
                "microsoft/trocr-small-handwritten"
            )
            self._trocr_processor = TrOCRProcessor(
                image_processor=image_processor, tokenizer=tokenizer
            )
            self._trocr_model = VisionEncoderDecoderModel.from_pretrained(
                "microsoft/trocr-small-handwritten"
            )
            logger.info("TrOCR loaded (manual processor build).")
            return self._trocr_processor, self._trocr_model

        except Exception as e2:
            logger.error(f"TrOCR manual load also failed: {e2}")
            self._trocr_load_failed = True
            raise RuntimeError(
                "Could not load TrOCR handwriting model. "
                "Ensure 'transformers', 'torch', and 'sentencepiece' are installed.\n"
                f"Primary error: {primary_error_msg}\nFallback error: {e2}"
            ) from e2

    def _trocr_recognize(self, crop_img: np.ndarray) -> str:
        """
        Runs TrOCR on a cropped handwriting region.

        Before inference we enhance the crop because TrOCR performs much
        better on larger, higher-contrast text.
        """
        processor, model = self._get_trocr()

        # ---- Convert to grayscale (guard against already-gray input) ----
        if crop_img.ndim == 3:
            gray = cv2.cvtColor(crop_img, cv2.COLOR_BGR2GRAY)
        else:
            gray = crop_img.copy()

        # ---- Increase contrast automatically ----
        gray = cv2.equalizeHist(gray)

        # ---- Remove small noise ----
        gray = cv2.GaussianBlur(gray, (3, 3), 0)

        # ---- Enlarge the crop (TrOCR trained on reasonably large text) ----
        scale = 2.0
        gray = cv2.resize(
            gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC
        )

        # ---- Convert back to RGB PIL image ----
        pil_crop = Image.fromarray(gray).convert("RGB")

        pixel_values = processor(
            images=pil_crop, return_tensors="pt"
        ).pixel_values

        generated_ids = model.generate(
            pixel_values,
            max_new_tokens=128,   # allow longer handwritten lines
            num_beams=4,
            early_stopping=True,
        )

        text = processor.batch_decode(
            generated_ids, skip_special_tokens=True
        )[0]

        return text.strip()

    # ------------------------------------------------------------------
    # Core OCR call — handles both PaddleOCR API formats
    # ------------------------------------------------------------------

    def _run_ocr(self, img: np.ndarray) -> tuple[str, float]:
        """
        Runs PaddleOCR on a numpy image array.

        PaddleOCR 3.0 has two API paths with different return formats:

        1. ``predict(img)`` → list of dicts with keys
           ``rec_texts``, ``rec_scores``, ``dt_polys``.
        2. ``ocr(img)``     → nested list
           ``[ [ [box, (text, score)], ... ] ]``.

        This method tries ``predict()`` first (newer, preferred), then
        falls back to ``ocr()``, and parses whichever format it gets.
        """
        if img is None or img.size == 0:
            return "", 0.0

        texts: list[str] = []
        scores: list[float] = []
        boxes: list = []       # polygons for TrOCR crop extraction

        # ----------------------------------------------------------
        # Try predict() first (PaddleOCR 3.0+ preferred API)
        # ----------------------------------------------------------
        try:
            result = self.ocr.predict(img)

            if result:
                for res in result:
                    # predict() returns objects / dicts with these keys.
                    rec_texts = (
                        res.get("rec_texts", [])
                        if isinstance(res, dict)
                        else getattr(res, "rec_texts", [])
                    )
                    rec_scores = (
                        res.get("rec_scores", [])
                        if isinstance(res, dict)
                        else getattr(res, "rec_scores", [])
                    )
                    # NOTE: The box key is "dt_polys", NOT "rec_boxes".
                    dt_polys = (
                        res.get("dt_polys", [])
                        if isinstance(res, dict)
                        else getattr(res, "dt_polys", [])
                    )

                    for idx, text in enumerate(rec_texts):
                        score = float(rec_scores[idx]) if idx < len(rec_scores) else 0.0
                        texts.append(text)
                        scores.append(score)
                        if idx < len(dt_polys):
                            boxes.append(dt_polys[idx])
                        else:
                            boxes.append(None)

        except Exception as predict_err:
            logger.debug(f"predict() failed, falling back to ocr(): {predict_err}")

            # ----------------------------------------------------------
            # Fallback: ocr() — traditional API
            # Returns: [ [ [box_polygon, (text, score)], ... ] ]
            # ----------------------------------------------------------
            try:
                result = self.ocr.ocr(img, cls=True)

                if result:
                    for page_result in result:
                        if not page_result:
                            continue
                        for line in page_result:
                            # line = [ [[x1,y1],[x2,y2],[x3,y3],[x4,y4]], ("text", score) ]
                            if not line or len(line) < 2:
                                continue
                            box_polygon = line[0]
                            text_score = line[1]
                            if isinstance(text_score, (list, tuple)) and len(text_score) >= 2:
                                text = str(text_score[0])
                                score = float(text_score[1])
                            else:
                                continue
                            texts.append(text)
                            scores.append(score)
                            boxes.append(box_polygon)

            except Exception as ocr_err:
                logger.error(f"Both predict() and ocr() failed: {ocr_err}")
                return "", 0.0

        if not texts:
            return "", 0.0

        # ----------------------------------------------------------
        # Optional: TrOCR handwriting fallback on low-confidence lines
        # ----------------------------------------------------------
        if self.use_handwriting_fallback:
            trocr_loaded = False

            for idx in range(len(texts)):
                score = scores[idx]

                # Skip high-confidence results — PaddleOCR already nailed it.
                if score >= self.handwriting_conf_threshold:
                    continue

                # Need a bounding box to crop from.
                if idx >= len(boxes) or boxes[idx] is None:
                    continue

                try:
                    # Convert polygon corners → bounding rectangle.
                    # dt_polys gives [[x1,y1],[x2,y2],[x3,y3],[x4,y4]].
                    poly = np.array(boxes[idx], dtype=np.float32)
                    x1, y1 = poly.min(axis=0).astype(int)
                    x2, y2 = poly.max(axis=0).astype(int)

                    # Clamp to image bounds.
                    h, w = img.shape[:2]
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(w, x2), min(h, y2)

                    width = x2 - x1
                    height = y2 - y1

                    # Ignore tiny detections — TrOCR performs poorly on
                    # isolated small words.
                    if width < 100 or height < 20:
                        continue

                    crop = img[y1:y2, x1:x2]
                    if crop.size == 0:
                        continue

                    # Lazy-load TrOCR only when actually needed.
                    if not trocr_loaded:
                        self._get_trocr()
                        trocr_loaded = True

                    trocr_text = self._trocr_recognize(crop)

                    # Ignore empty predictions.
                    if not trocr_text.strip():
                        continue

                    # Replace PaddleOCR output only if TrOCR gives
                    # a reasonable result (not drastically shorter).
                    if len(trocr_text) >= len(texts[idx]) - 2:
                        texts[idx] = trocr_text
                        scores[idx] = max(score, 0.80)

                except Exception as e:
                    logger.warning(f"TrOCR fallback skipped for line {idx}: {e}")

        final_text = "\n".join(texts)
        avg_conf = float(np.mean(scores)) if scores else 0.0

        return final_text, avg_conf

    # ------------------------------------------------------------------
    # Images (standalone scans / photos / handwriting)
    # ------------------------------------------------------------------

    def _process_image(self, path: Path) -> dict:
        img = cv2.imread(str(path))
        if img is None:
            raise ValueError(f"Could not read image: {path}")

        # PaddleOCR's own pipeline (UVDoc unwarping + doc-orientation
        # classify) already handles skew/orientation correction internally
        # and expects a 3-channel color image — pass the raw image.
        text, conf = self._run_ocr(img)
        text = self._postprocess_text(text)

        return {
            "path": str(path),
            "source_type": "image",
            "pages": [
                {"page_num": 1, "text": text, "source": "ocr", "confidence": conf}
            ],
        }

    # ------------------------------------------------------------------
    # PDF — mixed native + scanned handling (memory-efficient)
    # ------------------------------------------------------------------

    def _process_pdf(self, path: Path, page_range: tuple[int, int] | None = None) -> dict:
        """
        page_range: optional (start, end) tuple, 1-indexed, inclusive.
                    e.g. (1, 5) processes only pages 1 through 5.
                    None (default) processes the entire document.
        """
        doc = fitz.open(str(path))
        pages = []
        total_pages = len(doc)

        if page_range is not None:
            start, end = page_range
            start = max(1, start)
            end = min(total_pages, end)
            if start > end:
                doc.close()
                raise ValueError(
                    f"Invalid page_range {page_range}: start > end "
                    f"(document has {total_pages} pages)."
                )
            page_indices = range(start - 1, end)  # convert to 0-indexed
        else:
            page_indices = range(total_pages)

        for i in page_indices:
            page = doc[i]
            logger.info(f"  Processing page {i + 1}/{total_pages}...")
            native_text = page.get_text().strip()

            if len(native_text) >= self.native_text_threshold:
                # Digital / native-text page — no OCR needed.
                pages.append({
                    "page_num": i + 1,
                    "text": self._postprocess_text(native_text),
                    "source": "native",
                    "confidence": None,
                })
                continue

            # Scanned page — rasterize at 300 DPI for maximum accuracy
            # (200 DPI is too low for handwritten text and CamScanner scans).
            dpi_scale = 300 / 72
            pix = page.get_pixmap(matrix=fitz.Matrix(dpi_scale, dpi_scale))
            img_bytes = pix.tobytes("png")
            pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            np_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

            # Free pixmap memory immediately (matters for 70-80 page docs).
            del pix, img_bytes, pil_img

            # Let PaddleOCR's built-in unwarping/orientation handle
            # preprocessing — pass raw color image.
            text, conf = self._run_ocr(np_img)
            text = self._postprocess_text(text)

            del np_img

            pages.append({
                "page_num": i + 1,
                "text": text,
                "source": "ocr",
                "confidence": conf,
            })

            # Periodic GC for very large documents.
            if (i + 1) % 20 == 0:
                gc.collect()

        doc.close()

        return {
            "path": str(path),
            "source_type": "pdf",
            "pages": pages,
        }
    # ------------------------------------------------------------------
    # DOCX — native text + OCR on embedded images
    # ------------------------------------------------------------------

    def _process_docx(self, path: Path) -> dict:
        document = Document(str(path))

        native_text = "\n".join(
            p.text for p in document.paragraphs if p.text.strip()
        )
        native_text = self._postprocess_text(native_text)

        ocr_texts = []
        for rel in document.part.rels.values():
            if "image" in rel.reltype:
                try:
                    image_bytes = rel.target_part.blob
                    pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
                    np_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
                    text, conf = self._run_ocr(np_img)
                    text = self._postprocess_text(text)
                    if text.strip():
                        ocr_texts.append({"text": text, "confidence": conf})
                except Exception as e:
                    logger.warning(f"DOCX embedded image OCR failed: {e}")

        pages = [{
            "page_num": 1,
            "text": native_text,
            "source": "native",
            "confidence": None,
        }]

        for j, item in enumerate(ocr_texts):
            pages.append({
                "page_num": f"embedded_image_{j + 1}",
                "text": item["text"],
                "source": "ocr",
                "confidence": item["confidence"],
            })

        return {
            "path": str(path),
            "source_type": "docx",
            "pages": pages,
        }

    # ------------------------------------------------------------------
    # PPTX — native text + OCR on embedded images per slide
    # ------------------------------------------------------------------

    def _process_pptx(self, path: Path) -> dict:
        prs = Presentation(str(path))
        pages = []

        for i, slide in enumerate(prs.slides):
            slide_text_parts = []
            for shape in slide.shapes:
                if shape.has_text_frame and shape.text_frame.text.strip():
                    slide_text_parts.append(shape.text_frame.text)

            slide_text = self._postprocess_text("\n".join(slide_text_parts))

            pages.append({
                "page_num": i + 1,
                "text": slide_text,
                "source": "native",
                "confidence": None,
            })

            # OCR any embedded images in the slide.
            for shape in slide.shapes:
                if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
                    try:
                        image_bytes = shape.image.blob
                        pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
                        np_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
                        text, conf = self._run_ocr(np_img)
                        text = self._postprocess_text(text)
                        if text.strip():
                            pages.append({
                                "page_num": f"{i + 1}_embedded_image",
                                "text": text,
                                "source": "ocr",
                                "confidence": conf,
                            })
                    except Exception as e:
                        logger.warning(
                            f"PPTX slide {i + 1} embedded image OCR failed: {e}"
                        )

        return {
            "path": str(path),
            "source_type": "pptx",
            "pages": pages,
        }

# ---------------------------------------------------------------------------
# Command-line entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    import json
    import sys

    parser = argparse.ArgumentParser(
        description="OCR Engine - process images, PDFs, DOCX, and PPTX"
    )
    parser.add_argument(
        "input_file",
        help="Path to the document/image to process"
    )
    parser.add_argument(
        "--start-page",
        type=int,
        default=None,
        help="First PDF page to process (1-indexed)"
    )
    parser.add_argument(
        "--end-page",
        type=int,
        default=None,
        help="Last PDF page to process (1-indexed)"
    )

    args = parser.parse_args()

    input_path = Path(args.input_file)

    if not input_path.exists():
        print(f"ERROR: File not found: {input_path}")
        sys.exit(1)

    if args.start_page is not None and args.end_page is not None:
        page_range = (args.start_page, args.end_page)
    elif args.start_page is None and args.end_page is None:
        page_range = None
    else:
        print("ERROR: --start-page and --end-page must be used together.")
        sys.exit(1)

    print("=" * 70)
    print("OCR ENGINE")
    print("=" * 70)
    print(f"Input: {input_path}")
    print("Initializing OCR engine...")

    try:
        engine = OCREngine(
            use_handwriting_fallback=False
        )

        print("PaddleOCR initialized.")
        print("Processing document...")
        print()

        result = engine.process_file(
            input_path,
            page_range=page_range
        )

        output_dir = Path(__file__).parent / "output"
        output_dir.mkdir(exist_ok=True)

        output_json = output_dir / f"{input_path.stem}_ocr.json"
        output_txt = output_dir / f"{input_path.stem}_ocr.txt"

        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

        with open(output_txt, "w", encoding="utf-8") as f:
            for page in result["pages"]:
                f.write(f"===== PAGE {page['page_num']} =====\n")
                f.write(f"Source: {page['source']}\n")
                if page.get("confidence") is not None:
                    f.write(f"Confidence: {page['confidence']:.4f}\n")
                f.write("\n")
                f.write(page["text"])
                f.write("\n\n")

        print("=" * 70)
        print("OCR COMPLETE")
        print("=" * 70)
        print(f"Pages processed: {len(result['pages'])}")
        print(f"JSON output: {output_json}")
        print(f"Text output: {output_txt}")
        print("=" * 70)

    except Exception as e:
        logger.exception("OCR processing failed.")
        sys.exit(1)
