import argparse
import sys
import time
import logging
from pathlib import Path
from ocr_engine import OCREngine

logging.getLogger("ocr_engine").setLevel(logging.INFO)

LOW_CONF_THRESHOLD = 0.75  # matches handwriting_conf_threshold below


def parse_args():
    parser = argparse.ArgumentParser(description="Run OCREngine on a file.")
    parser.add_argument("file", help="Path to the file to process")
    parser.add_argument(
        "--pages", type=str, default=None,
        help="Page range as start-end, e.g. --pages 1-5. Omit to scan the entire document."
    )
    return parser.parse_args()


def parse_page_range(pages_str: str) -> tuple[int, int]:
    """Parses '1-5' into (1, 5), with clear errors on malformed input."""
    parts = pages_str.split("-")
    if len(parts) != 2:
        raise ValueError(
            f"--pages must be in the form start-end (e.g. 1-5), got: '{pages_str}'"
        )
    try:
        start, end = int(parts[0]), int(parts[1])
    except ValueError:
        raise ValueError(
            f"--pages values must be integers (e.g. 1-5), got: '{pages_str}'"
        )
    return start, end


def main():
    args = parse_args()

    file_path = Path(args.file)
    if not file_path.exists():
        print(f"ERROR: File not found: {file_path.resolve()}")
        print("Check the path — if it's outside this folder, use a full path "
              "or ../ to go up a directory.")
        sys.exit(1)

    page_range = None
    if args.pages:
        try:
            page_range = parse_page_range(args.pages)
        except ValueError as e:
            print(f"ERROR: {e}")
            sys.exit(1)

    ocr = OCREngine(use_handwriting_fallback=True, handwriting_conf_threshold=0.75)

    print(f"\nStarting OCR on: {file_path}")
    print(f"Scanning pages {page_range[0]}-{page_range[1]} only." if page_range else "Scanning entire document.")
    print("(Watch below for 'Processing page X/Y...' — that's per-page progress)\n")

    start = time.time()
    try:
        result = ocr.process_file(file_path, page_range=page_range)
    except Exception as e:
        print(f"\nERROR during OCR processing: {e}")
        sys.exit(1)
    elapsed = time.time() - start

    output_path = ocr.output_folder / f"{file_path.stem}_extracted.txt"
    flagged = []  # (page_num, reason) for low-confidence or empty pages

    with open(output_path, "w", encoding="utf-8") as f:
        header = (
            f"File: {result['path']}\n"
            f"Type: {result['source_type']}\n"
            f"Total pages/items: {len(result['pages'])}\n"
            f"Total time: {elapsed:.1f}s\n" + "=" * 60
        )
        print(header)
        f.write(header + "\n")

        for page in result["pages"]:
            conf = page["confidence"]
            conf_str = f"{conf:.4f}" if conf is not None else "N/A (native text)"
            block_header = f"\n--- Page {page['page_num']} | source={page['source']} | confidence={conf_str} ---"
            print(block_header)
            print(page["text"])
            f.write(block_header + "\n")
            f.write(page["text"] + "\n")

            # Flag anything worth a manual look: low-confidence OCR or empty
            # extraction (which usually means OCR silently failed on that page).
            if page["source"] == "ocr" and conf is not None and conf < LOW_CONF_THRESHOLD:
                flagged.append((page["page_num"], f"low confidence ({conf:.4f})"))
            if not page["text"].strip():
                flagged.append((page["page_num"], "empty text"))

    print(f"\nFull text also written to: {output_path}")
    print(f"Done in {elapsed:.1f}s across {len(result['pages'])} page(s)/item(s).")

    print("\n" + "=" * 60)
    if flagged:
        print(f"FLAGGED FOR REVIEW ({len(flagged)} page(s)/item(s)):")
        for page_num, reason in flagged:
            print(f"  - page {page_num}: {reason}")
    else:
        print("No pages flagged — all OCR pages met the confidence threshold "
              f"({LOW_CONF_THRESHOLD}) and no page came back empty.")


if __name__ == "__main__":
    main()