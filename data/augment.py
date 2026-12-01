"""Phone-photo simulation for TRAINING only.

Applied to the raw image BEFORE preprocessing, so the model learns from what
the (fixed) preprocessing outputs on photo-like inputs, which is exactly what
happens in the app. Not used at evaluation time, so it does not need to match
the app.

Implemented with OpenCV + NumPy instead of an augmentation library, so every
transform is visible here and controlled by one seeded numpy Generator.

Simulated effects:
  * paper texture and tint      * uneven lighting / soft shadow
  * brightness, contrast, gamma * small rotation and perspective (phone angle)
  * Gaussian or motion blur     * sensor noise and JPEG compression
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from data.preprocess import limit_size, to_gray


@dataclass(frozen=True)
class AugmentConfig:
    max_side: int = 1024
    p_texture: float = 0.6
    texture_strength: tuple = (0.03, 0.12)
    p_shadow: float = 0.5
    shadow_depth: tuple = (0.15, 0.55)  # max darkening at the shadowed side
    p_tone: float = 0.8
    brightness: tuple = (-40, 25)
    contrast: tuple = (0.6, 1.15)
    gamma: tuple = (0.7, 1.5)
    p_geometry: float = 0.8
    rotation_deg: float = 8.0
    perspective: float = 0.06  # max corner shift as a fraction of the image size
    p_blur: float = 0.5
    gauss_sigma: tuple = (0.3, 1.8)
    motion_len: tuple = (3, 11)
    p_noise: float = 0.5
    noise_std: tuple = (2.0, 10.0)
    p_jpeg: float = 0.5
    jpeg_quality: tuple = (35, 90)


def _paper_texture(img, rng, strength):
    h, w = img.shape
    # smooth random field: small noise grid upsampled -> blotchy paper fibres/tint
    small = rng.normal(0, 1, (max(2, h // 32), max(2, w // 32))).astype(np.float32)
    field = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    fine = rng.normal(0, 0.5, (h, w)).astype(np.float32)
    s = rng.uniform(*strength)
    return img * (1.0 + s * (0.7 * field + 0.3 * fine)) - rng.uniform(0, 20)  # slight grey tint


def _shadow(img, rng, depth):
    h, w = img.shape
    angle = rng.uniform(0, 2 * np.pi)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    proj = (xx / w - 0.5) * np.cos(angle) + (yy / h - 0.5) * np.sin(angle)
    ramp = (proj - proj.min()) / max(np.ptp(proj), 1e-6)  # 0..1 across the image
    ramp = ramp ** rng.uniform(0.5, 2.0)
    return img * (1.0 - rng.uniform(*depth) * ramp)


def _tone(img, rng, cfg):
    img = (img - 128.0) * rng.uniform(*cfg.contrast) + 128.0 + rng.uniform(*cfg.brightness)
    img = np.clip(img, 0, 255) / 255.0
    return 255.0 * img ** rng.uniform(*cfg.gamma)


def _geometry(img, rng, cfg):
    h, w = img.shape
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    jitter = rng.uniform(-cfg.perspective, cfg.perspective, (4, 2)) * np.float32([w, h])
    dst = src + jitter.astype(np.float32)
    # rotation around the centre, combined with the perspective warp
    c = np.float32([w / 2, h / 2])
    a = np.deg2rad(rng.uniform(-cfg.rotation_deg, cfg.rotation_deg))
    R = np.float32([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    dst = (dst - c) @ R.T + c
    M = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
    return cv2.warpPerspective(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _blur(img, rng, cfg):
    if rng.random() < 0.5:
        return cv2.GaussianBlur(img, (0, 0), rng.uniform(*cfg.gauss_sigma))
    length = int(rng.integers(cfg.motion_len[0], cfg.motion_len[1] + 1))
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1.0 / length
    M = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), rng.uniform(0, 180), 1.0)
    k = cv2.warpAffine(k, M, (length, length))
    return cv2.filter2D(img, -1, k / max(k.sum(), 1e-6))


def _jpeg(img8, rng, cfg):
    q = int(rng.integers(cfg.jpeg_quality[0], cfg.jpeg_quality[1] + 1))
    ok, buf = cv2.imencode(".jpg", img8, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE) if ok else img8


def augment(img: np.ndarray, rng: np.random.Generator, cfg: AugmentConfig = AugmentConfig()) -> np.ndarray:
    """Raw image (gray/BGR uint8) -> photo-like grayscale uint8 image of similar size."""
    x = limit_size(to_gray(img), cfg.max_side).astype(np.float32)
    if rng.random() < cfg.p_texture:
        x = _paper_texture(x, rng, cfg.texture_strength)
    if rng.random() < cfg.p_shadow:
        x = _shadow(x, rng, cfg.shadow_depth)
    if rng.random() < cfg.p_tone:
        x = _tone(np.clip(x, 0, 255), rng, cfg)
    if rng.random() < cfg.p_geometry:
        x = _geometry(x, rng, cfg)
    if rng.random() < cfg.p_blur:
        x = _blur(x, rng, cfg)
    if rng.random() < cfg.p_noise:
        x = x + rng.normal(0, rng.uniform(*cfg.noise_std), x.shape).astype(np.float32)
    x8 = np.clip(np.round(x), 0, 255).astype(np.uint8)
    if rng.random() < cfg.p_jpeg:
        x8 = _jpeg(x8, rng, cfg)
    return x8
