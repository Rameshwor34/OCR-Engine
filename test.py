"""
test.py

Quick manual test harness for OCREngine — verifies that documents
(digital PDFs, scanned PDFs, CamScanner scans, handwritten images,
DOCX, PPTX) are being processed correctly.

Usage:
    python test.py <path_to_file>
    python test.py <path_to_file> --handwriting
"""

import sys
import time
from pathlib import Path
from ocr_engine import OCREngine


def run_test(file_path: str, use_handwriting: bool = False):
    t_start = time.time()

    ocr = OCREngine(
        use_handwriting_fallback=use_handwriting,
        handwriting_conf_threshold=0.60,
    )
    print(f"Engine initialized successfully ({time.time() - t_start:.1f}s).\n")

    path = Path(file_path)
    if not path.exists():
        print(f"File not found: {path.resolve()}")
        return

    print(f"Processing: {path.name}")
    if use_handwriting:
        print("(Handwriting fallback: ENABLED)")
    print("-" * 60)

    t_process = time.time()
    result = ocr.process_file(path)
    total_time = time.time() - t_process

    print(f"\nSource type : {result['source_type']}")
    print(f"Total pages : {len(result['pages'])}")
    print(f"Total time  : {total_time:.1f}s\n")

    all_text = []

    for page in result["pages"]:
        print(f"--- Page {page['page_num']} ---")
        print(f"Source     : {page['source']}")
        if page["confidence"] is not None:
            print(f"Confidence : {page['confidence']:.3f}")
            if page["confidence"] < 0.6:
                print("WARNING: low confidence — check this page manually")

        text = page["text"].strip()
        preview = text[:300] + ("..." if len(text) > 300 else "")
        print(f"Text preview:\n{preview}\n")

        all_text.append(
            f"=== Page {page['page_num']} ({page['source']}) ===\n{text}\n"
        )

    # Sanity check: did we actually extract anything?
    total_chars = sum(len(p["text"].strip()) for p in result["pages"])
    if total_chars == 0:
        print(
            "!! No text extracted at all — "
            "check PaddleOCR init / GPU setup / image quality."
        )
    else:
        print(
            f"Extracted {total_chars} total characters "
            f"across {len(result['pages'])} page(s)."
        )

    # Save full output for manual comparison against the original scan.
    out_file = ocr.output_folder / f"{path.stem}_ocr_output.txt"
    out_file.write_text("\n".join(all_text), encoding="utf-8")
    print(f"\nFull text saved to: {out_file.resolve()}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python test.py <path_to_file> [--handwriting]")
        print("Examples:")
        print("  python test.py srs.pdf")
        print("  python test.py scan.pdf --handwriting")
        print("  python test.py handwritten_notes.jpg --handwriting")
        sys.exit(1)

    file_arg = sys.argv[1]
    handwriting_flag = "--handwriting" in sys.argv

    run_test(file_arg, use_handwriting=handwriting_flag)