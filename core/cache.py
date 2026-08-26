"""core/cache.py — hash-based OCR result caching."""
import hashlib
import json
from pathlib import Path
from core.config import CACHE_DIR, CACHE_ENABLED

CACHE_DIR.mkdir(parents=True, exist_ok=True)


def file_hash(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_cached(path: str | Path) -> dict | None:
    if not CACHE_ENABLED:
        return None
    cache_file = CACHE_DIR / f"{file_hash(path)}.json"
    if cache_file.exists():
        with open(cache_file, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def set_cached(path: str | Path, result: dict) -> None:
    if not CACHE_ENABLED:
        return
    cache_file = CACHE_DIR / f"{file_hash(path)}.json"
    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)