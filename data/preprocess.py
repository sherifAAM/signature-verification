"""Deterministic signature preprocessing, shared by training and the app.

The Android app (Phase 4) re-implements exactly these steps with the OpenCV
Android SDK, same version (4.10.0) and same parameters. To keep that possible:

  * only OpenCV calls that exist on Android are used, with explicit flags;
  * there is no randomness anywhere in this module;
  * every number is a field of `PreprocessConfig`, nothing is hard-coded;
  * integer rounding is done with `_round_half_up`, which is easy to copy
    exactly in Kotlin (Python's round() uses banker's rounding).

Pipeline (see docs/phase2_plan.md, section 2):
  1. grayscale
  2. limit size (longest side <= max_side), so all parameters work at one scale
  3. flatten lighting: divide by a background estimate (morphological closing)
  4. ink mask with Otsu
  5. drop tiny connected components (specks), keep everything else
     (Arabic dots are small but larger than min_component_area)
  6. crop to the ink bounding box plus a margin
  7. inverted grayscale inside the mask, 0 outside (ink bright, background 0)
  8. aspect-preserving resize to fit out_h x out_w, centred zero padding
  9. float32 in [0, 1]
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class PreprocessConfig:
    out_h: int = 128
    out_w: int = 256
    max_side: int = 1024  # step 2: images are downscaled so the longest side is at most this
    background_kernel: int = 31  # step 3: closing kernel (odd); wider than any pen stroke at max_side
    min_component_area: int = 6  # step 5: components smaller than this (pixels at max_side) are specks
    margin_frac: float = 0.02  # step 6: crop margin as a fraction of the box size


DEFAULT_CONFIG = PreprocessConfig()


class EmptySignatureError(ValueError):
    """Raised when no ink is found (blank or nearly blank image)."""


@dataclass
class PreprocessResult:
    image: np.ndarray  # float32, shape (out_h, out_w), values in [0, 1]
    quality: dict  # signals for the app's input checks (see quality_signals)


def _round_half_up(x: float) -> int:
    return int(np.floor(x + 0.5))


def read_image(path: str) -> np.ndarray:
    """Read an image file as 8-bit BGR (colour) or grayscale, failing loudly."""
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    if img.dtype != np.uint8:  # e.g. 16-bit TIFF
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return img


def to_gray(img: np.ndarray) -> np.ndarray:
    """Step 1. Accepts grayscale, BGR or BGRA uint8."""
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
    if img.shape[2] == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.shape[2] == 1:
        return img[:, :, 0]
    raise ValueError(f"Unsupported image shape {img.shape}")


def limit_size(gray: np.ndarray, max_side: int) -> np.ndarray:
    """Step 2. Downscale (never upscale) so the longest side is <= max_side."""
    h, w = gray.shape
    longest = max(h, w)
    if longest <= max_side:
        return gray
    scale = max_side / longest
    new_w = max(1, _round_half_up(w * scale))
    new_h = max(1, _round_half_up(h * scale))
    return cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_AREA)


def flatten_lighting(gray: np.ndarray, kernel: int) -> np.ndarray:
    """Step 3. Paper becomes ~255 everywhere; shadows and gradients are removed.

    Closing (dilate then erode) with a kernel wider than the strokes removes the
    dark ink and leaves an estimate of the paper brightness at each pixel.
    """
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel, kernel))
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, k, borderType=cv2.BORDER_REPLICATE)
    background = np.maximum(background, 1)  # avoid division by zero on black areas
    return cv2.divide(gray, background, scale=255)


def ink_mask(flat: np.ndarray, min_component_area: int) -> np.ndarray:
    """Steps 4-5. 255 where there is ink, 0 elsewhere."""
    _, mask = cv2.threshold(flat, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros(n, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_component_area  # label 0 is background
    return np.where(keep[labels], 255, 0).astype(np.uint8)


def _bounding_box(mask: np.ndarray, margin_frac: float):
    pts = cv2.findNonZero(mask)
    if pts is None:
        raise EmptySignatureError("No ink found in the image.")
    x, y, w, h = cv2.boundingRect(pts)
    mx = _round_half_up(w * margin_frac)
    my = _round_half_up(h * margin_frac)
    H, W = mask.shape
    x0, y0 = max(0, x - mx), max(0, y - my)
    x1, y1 = min(W, x + w + mx), min(H, y + h + my)
    return x0, y0, x1, y1


def crop_signature(img: np.ndarray, cfg: PreprocessConfig = DEFAULT_CONFIG) -> np.ndarray:
    """Steps 1-7: uint8 image of the signature, ink bright on a 0 background."""
    gray = limit_size(to_gray(img), cfg.max_side)
    flat = flatten_lighting(gray, cfg.background_kernel)
    mask = ink_mask(flat, cfg.min_component_area)
    x0, y0, x1, y1 = _bounding_box(mask, cfg.margin_frac)
    ink = cv2.bitwise_and(cv2.bitwise_not(flat), mask)  # step 7
    return ink[y0:y1, x0:x1]


def fit_to_canvas(crop: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Step 8. Aspect-preserving resize, then centre on a zero canvas."""
    h, w = crop.shape
    scale = min(out_h / h, out_w / w)
    new_w = min(out_w, max(1, _round_half_up(w * scale)))
    new_h = min(out_h, max(1, _round_half_up(h * scale)))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(crop, (new_w, new_h), interpolation=interp)
    top = (out_h - new_h) // 2
    left = (out_w - new_w) // 2
    return cv2.copyMakeBorder(
        resized, top, out_h - new_h - top, left, out_w - new_w - left,
        cv2.BORDER_CONSTANT, value=0,
    )


def quality_signals(img: np.ndarray, cfg: PreprocessConfig = DEFAULT_CONFIG) -> dict:
    """Numbers the app uses to reject bad input (thresholds are set in Phase 4).

    blur:       variance of the Laplacian of the size-limited grayscale (low = blurry)
    brightness: mean gray level before lighting correction (low = too dark)
    ink_ratio:  fraction of pixels that are ink after speck removal (~0 = empty)
    """
    gray = limit_size(to_gray(img), cfg.max_side)
    flat = flatten_lighting(gray, cfg.background_kernel)
    mask = ink_mask(flat, cfg.min_component_area)
    return {
        "blur": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "brightness": float(gray.mean()),
        "ink_ratio": float(np.count_nonzero(mask)) / mask.size,
    }


def preprocess(img: np.ndarray, cfg: PreprocessConfig = DEFAULT_CONFIG) -> PreprocessResult:
    """Full pipeline: raw image -> model input. Raises EmptySignatureError."""
    crop = crop_signature(img, cfg)
    canvas = fit_to_canvas(crop, cfg.out_h, cfg.out_w)
    return PreprocessResult(
        image=canvas.astype(np.float32) / 255.0,
        quality=quality_signals(img, cfg),
    )


def preprocess_path(path: str, cfg: PreprocessConfig = DEFAULT_CONFIG) -> np.ndarray:
    """Convenience for datasets: path -> float32 model input."""
    return preprocess(read_image(path), cfg).image


def config_dict(cfg: PreprocessConfig = DEFAULT_CONFIG) -> dict:
    """Exported with the model so the app uses the same numbers."""
    return asdict(cfg)
