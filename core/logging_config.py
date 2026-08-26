"""core/logging_config.py — project-wide logging + timing helper."""
import logging
import time
from contextlib import contextmanager


def setup_logging(level=logging.INFO):
    logger = logging.getLogger("analysis_engine")
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(levelname)s | %(name)s | %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(level)
    return logger


@contextmanager
def timer():
    class _T:
        elapsed = None
    t = _T()
    start = time.perf_counter()
    try:
        yield t
    finally:
        t.elapsed = time.perf_counter() - start