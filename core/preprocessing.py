"""
core/preprocessing.py
Optional, configurable preprocessing stages applied BEFORE PaddleOCR.
"""
import cv2
import numpy as np


def normalize_resolution(img: np.ndarray, target_long_edge: int = 2000) -> np.ndarray:
    h, w = img.shape[:2]
    long_edge = max(h, w)
    if long_edge == target_long_edge:
        return img
    scale = target_long_edge / long_edge
    interp = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=interp)


def to_grayscale(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def enhance_contrast(gray: np.ndarray) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


def denoise(gray: np.ndarray) -> np.ndarray:
    return cv2.fastNlMeansDenoising(gray, h=10, templateWindowSize=7, searchWindowSize=21)


def deskew(gray: np.ndarray) -> np.ndarray:
    coords = np.column_stack(np.where(gray < 200))
    if coords.shape[0] < 50:
        return gray
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
    if abs(angle) < 0.3:
        return gray
    h, w = gray.shape[:2]
    M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    return cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_CUBIC,
                            borderMode=cv2.BORDER_REPLICATE)


def blur_score(gray: np.ndarray) -> float:
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def is_blurry(gray: np.ndarray, threshold: float = 100.0) -> bool:
    return blur_score(gray) < threshold


STAGE_FUNCS = {
    "resolution": normalize_resolution,
    "grayscale": to_grayscale,
    "contrast": enhance_contrast,
    "denoise": denoise,
    "deskew": deskew,
}

AUTO_STAGES = ["resolution", "grayscale", "contrast"]


def choose_adaptive_stages(img: np.ndarray) -> list[str]:
    """Blur-gated selection — kept for reference. Benchmark showed blur
    score didn't vary meaningfully on this document type; confidence-gated
    retry (see core/ocr_service.py) is the mode actually in use."""
    gray = to_grayscale(img)
    if is_blurry(gray):
        return ["resolution", "grayscale", "denoise", "contrast", "deskew"]
    return AUTO_STAGES


class PreprocessingPipeline:
    def __init__(self, stages: list[str] | str = "auto"):
        self._adaptive = (stages == "adaptive")
        if stages == "none":
            self.stages = []
        elif stages == "auto":
            self.stages = AUTO_STAGES
        elif stages == "adaptive":
            self.stages = None
        else:
            unknown = set(stages) - set(STAGE_FUNCS)
            if unknown:
                raise ValueError(f"Unknown preprocessing stage(s): {unknown}")
            self.stages = stages

    def run(self, img: np.ndarray):
        stages = choose_adaptive_stages(img) if self._adaptive else self.stages
        result = img
        for stage_name in stages:
            result = STAGE_FUNCS[stage_name](result)
        if result.ndim == 2:
            result = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)
        return result, stages