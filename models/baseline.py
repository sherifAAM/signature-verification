"""Classical baseline: HOG + LBP features, standardised, compared by cosine distance.

No learning beyond the standardisation statistics, which are fitted on the
TRAIN split only. This is the "what do you get without deep learning"
reference point required by the brief (docs/phase2_plan.md, section 5).

  HOG: gradient-orientation histograms -> stroke direction and shape layout
  LBP: local binary pattern histograms on a coarse grid -> stroke texture
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from skimage.feature import hog, local_binary_pattern


@dataclass(frozen=True)
class BaselineConfig:
    hog_orientations: int = 9
    hog_cell: int = 16  # pixels per cell (square)
    hog_block: int = 2  # cells per block (square)
    lbp_points: int = 8
    lbp_radius: int = 1
    lbp_grid: tuple = (4, 8)  # (rows, cols) of LBP histogram cells over the 128x256 image
    lbp_weight: float = 1.0  # relative weight of the LBP part after standardisation


def extract(image: np.ndarray, cfg: BaselineConfig = BaselineConfig()) -> tuple[np.ndarray, int]:
    """image: float32 (H, W) in [0, 1] from data.preprocess.

    Returns (feature vector, number of HOG dimensions at its start).
    """
    hog_vec = hog(
        image,
        orientations=cfg.hog_orientations,
        pixels_per_cell=(cfg.hog_cell, cfg.hog_cell),
        cells_per_block=(cfg.hog_block, cfg.hog_block),
        block_norm="L2-Hys",
        feature_vector=True,
    )

    img8 = np.round(image * 255).astype(np.uint8)
    lbp = local_binary_pattern(img8, cfg.lbp_points, cfg.lbp_radius, method="uniform")
    n_bins = cfg.lbp_points + 2  # 'uniform' gives P+2 distinct codes
    rows, cols = cfg.lbp_grid
    H, W = lbp.shape
    hists = []
    for i in range(rows):
        for j in range(cols):
            cell = lbp[i * H // rows:(i + 1) * H // rows, j * W // cols:(j + 1) * W // cols]
            h, _ = np.histogram(cell, bins=n_bins, range=(0, n_bins))
            hists.append(h / max(cell.size, 1))
    lbp_vec = np.concatenate(hists)
    return np.concatenate([hog_vec, lbp_vec]).astype(np.float32), len(hog_vec)


class Standardiser:
    """Per-dimension z-score with statistics from the training split."""

    def __init__(self, lbp_weight: float = 1.0):
        self.mean = None
        self.std = None
        self.n_hog = None
        self.lbp_weight = lbp_weight

    def fit(self, X: np.ndarray, n_hog: int) -> "Standardiser":
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0) + 1e-6
        self.n_hog = n_hog
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        Z = (X - self.mean) / self.std
        # Give HOG and LBP equal total influence (they have very different sizes),
        # then apply the configured relative weight to LBP.
        n_lbp = Z.shape[1] - self.n_hog
        Z[:, : self.n_hog] /= np.sqrt(self.n_hog)
        Z[:, self.n_hog:] *= self.lbp_weight / np.sqrt(max(n_lbp, 1))
        return Z


def config_dict(cfg: BaselineConfig) -> dict:
    return asdict(cfg)
