"""Tiny synthetic stand-ins for the real datasets, for tests and smoke runs.

Each fake person has a random base stroke path. Their genuine signatures are
that path with small jitter; skilled forgeries use larger jitter. File names
follow the real naming schemes so the real adapters are exercised.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def draw_signature(base: np.ndarray, rng: np.random.Generator, jitter: float, size=(300, 700)) -> np.ndarray:
    h, w = size
    img = np.full((h, w), 245, np.uint8)
    pts = base + rng.normal(0, jitter, base.shape)
    pts = (pts * [w * 0.8, h * 0.6] + [w * 0.1, h * 0.2]).astype(np.int32)
    cv2.polylines(img, [pts.reshape(-1, 1, 2)], False, 30, thickness=int(rng.integers(2, 5)), lineType=cv2.LINE_AA)
    cv2.circle(img, tuple(int(v) for v in pts[len(pts) // 2] + [0, -25]), 3, 30, -1)  # a "dot", like Arabic script
    return img


def person_base(rng: np.random.Generator, n_points: int = 40) -> np.ndarray:
    t = np.linspace(0, 1, n_points)
    y = 0.5 + 0.35 * np.sin(2 * np.pi * (t * rng.uniform(1, 4) + rng.uniform(0, 1)))
    return np.stack([t, np.clip(y + rng.normal(0, 0.05, n_points), 0, 1)], axis=1)


def make_fake_datasets(root: Path, n_persons: int = 6, n_genuine: int = 6, n_forged: int = 4, seed: int = 0) -> Path:
    """Write fake CEDAR, BHSig (Bengali + Hindi) and UTSig folders under root."""
    rng = np.random.default_rng(seed)
    root = Path(root)

    def write(path: Path, img):
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), img)

    for p in range(1, n_persons + 1):
        base = person_base(rng)
        for i in range(1, n_genuine + 1):
            write(root / "cedar" / "full_org" / f"original_{p}_{i}.png", draw_signature(base, rng, 0.01))
            write(root / "bhsig" / "Hindi" / f"{p:03d}" / f"H-S-{p}-G-{i:02d}.tif", draw_signature(base, rng, 0.01))
            write(root / "bhsig" / "Bengali" / f"{p:03d}" / f"B-S-{p}-G-{i:02d}.tif", draw_signature(base, rng, 0.01))
            write(root / "UTSig" / "Genuine" / str(p) / f"{i}.tif", draw_signature(base, rng, 0.01))
        for i in range(1, n_forged + 1):
            write(root / "cedar" / "full_forg" / f"forgeries_{p}_{i}.png", draw_signature(base, rng, 0.05))
            write(root / "bhsig" / "Hindi" / f"{p:03d}" / f"H-S-{p}-F-{i:02d}.tif", draw_signature(base, rng, 0.05))
            write(root / "bhsig" / "Bengali" / f"{p:03d}" / f"B-S-{p}-F-{i:02d}.tif", draw_signature(base, rng, 0.05))
            write(root / "UTSig" / "Forgery" / "Skilled" / str(p) / f"{i}.tif", draw_signature(base, rng, 0.05))
        write(root / "UTSig" / "Forgery" / "Simple" / str(p) / "1.tif", draw_signature(base, rng, 0.07))
        write(root / "UTSig" / "Forgery" / "Opposite Hand" / str(p) / "1.tif", draw_signature(base, rng, 0.08))
    (root / "README.txt").write_text("not an image\n")
    return root
