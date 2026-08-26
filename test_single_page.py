"""
test_single_page.py — fast isolation test: render just page 1 and run OCR on it.
"""
import fitz
from PIL import Image
import cv2
import numpy as np
import io
from ocr_engine import OCREngine

doc = fitz.open("sample_documents/pdfs/camscanner_notes.pdf")
page = doc[0]
pix = page.get_pixmap(matrix=fitz.Matrix(200 / 72, 200 / 72))  # lower DPI
img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
np_img = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
doc.close()

print(f"Rendered page 1: {np_img.shape}")

ocr = OCREngine()
text, conf = ocr._run_ocr(np_img)
print(f"Confidence: {conf:.3f}")
print(f"Text:\n{text}")