import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core.ocr_service import OCRService

TESTS_DIR = Path(__file__).resolve().parent.parent / "ocr_tests"
EXT = {".pdf",".docx",".pptx",".jpg",".jpeg",".png",".bmp",".tif",".tiff"}

def run_file(service, path):
    start = time.perf_counter()
    try:
        result = service.process_document(path)
    except Exception as e:
        return {"file": path.name, "error": str(e), "pages": 0}
    conf = [p.confidence for p in result.pages if p.confidence is not None]
    empty = [p.page_num for p in result.pages if not p.text.strip()]
    return {"file": path.name, "pages": result.total_pages,
            "time_s": round(time.perf_counter()-start,2),
            "avg_confidence": round(sum(conf)/len(conf),4) if conf else None,
            "min_confidence": round(min(conf),4) if conf else None,
            "empty_pages": empty, "failed_pages": result.failed_pages}

def main():
    service = OCRService()
    report = {}
    for cat_dir in sorted(d for d in TESTS_DIR.iterdir() if d.is_dir()):
        files = [f for f in cat_dir.iterdir() if f.suffix.lower() in EXT]
        if not files:
            report[cat_dir.name] = {"status": "empty", "files": []}
            continue
        print(f"\n=== {cat_dir.name} ===")
        results = []
        for f in sorted(files):
            print(f"  {f.name}...")
            r = run_file(service, f)
            results.append(r)
            print(f"    {r}")
        valid = [r for r in results if "error" not in r and r["avg_confidence"] is not None]
        report[cat_dir.name] = {"files": results,
            "category_avg_confidence": round(sum(r["avg_confidence"] for r in valid)/len(valid),4) if valid else None}
    out = TESTS_DIR / "benchmark_report.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nReport: {out}")
    print("\n=== Summary ===")
    for cat, d in report.items():
        print(f"{cat:22s} | files={len(d.get('files',[]))} | avg={d.get('category_avg_confidence')}")

if __name__ == "__main__":
    main()
