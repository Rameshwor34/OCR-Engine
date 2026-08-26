"""
scripts/benchmark_preprocessing.py
Rasterizes every page of a PDF, runs OCR with no preprocessing vs.
adaptive preprocessing (blur-aware), and reports confidence deltas.
"""
import sys
import tempfile
from pathlib import Path

import cv2
import fitz

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.backends.paddle_backend import PaddleOCRBackend
from core.preprocessing import PreprocessingPipeline, blur_score, to_grayscale


def rasterize_page(doc, page_num: int, dpi: int = 300):
    page = doc[page_num]
    pix = page.get_pixmap(matrix=fitz.Matrix(dpi / 72, dpi / 72))
    img_bytes = pix.tobytes("png")
    import numpy as np
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def main(pdf_path: str):
    doc = fitz.open(pdf_path)
    total_pages = len(doc)
    backend = PaddleOCRBackend()
    tmp_dir = Path(tempfile.gettempdir())

    print(f"{'Page':>5} | {'Blur':>8} | {'No-preproc':>10} | {'Adaptive':>10} | {'Delta':>8} | Stages")
    print("-" * 90)

    results = []
    for i in range(total_pages):
        img = rasterize_page(doc, i)
        gray = to_grayscale(img)
        b_score = blur_score(gray)

        raw_path = tmp_dir / f"bench_raw_{i}.png"
        cv2.imwrite(str(raw_path), img)
        raw_conf = backend.process(raw_path)["pages"][0]["confidence"] or 0.0

        processed_img, stages_used = PreprocessingPipeline("adaptive").run(img)
        proc_path = tmp_dir / f"bench_proc_{i}.png"
        cv2.imwrite(str(proc_path), processed_img)
        proc_conf = backend.process(proc_path)["pages"][0]["confidence"] or 0.0

        delta = proc_conf - raw_conf
        results.append((i + 1, b_score, raw_conf, proc_conf, delta))
        print(f"{i+1:>5} | {b_score:>8.1f} | {raw_conf:>10.4f} | {proc_conf:>10.4f} | {delta:>+8.4f} | {','.join(stages_used)}")

    doc.close()

    avg_raw = sum(r[2] for r in results) / len(results)
    avg_proc = sum(r[3] for r in results) / len(results)
    improved = sum(1 for r in results if r[4] > 0.001)
    worsened = sum(1 for r in results if r[4] < -0.001)

    print("-" * 90)
    print(f"Average confidence  — no preprocessing: {avg_raw:.4f}  |  adaptive: {avg_proc:.4f}  |  delta: {avg_proc - avg_raw:+.4f}")
    print(f"Pages improved: {improved}  |  Pages worsened: {worsened}  |  Unchanged: {len(results) - improved - worsened}")


if __name__ == "__main__":
    pdf_file = sys.argv[1] if len(sys.argv) > 1 else "SM handwritten.pdf"
    main(pdf_file)