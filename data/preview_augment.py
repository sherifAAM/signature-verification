"""Save a grid to check by eye that augmented scans look like phone photos.

Usage:
    python -m data.preview_augment --data_root /kaggle/input --out docs/figures/augment_grid.png

Each row: original scan | 3 augmented versions | preprocessed output of each.
Only TRAIN persons are sampled.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np

from data.augment import augment
from data.datasets import GENUINE, data_roots_from_env, discover
from data.preprocess import EmptySignatureError, preprocess, read_image
from data.splits import load_splits, records_by_split


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_root", default=None)
    ap.add_argument("--out", default="docs/figures/augment_grid.png")
    ap.add_argument("--rows", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    roots = args.data_root.split(":") if args.data_root else data_roots_from_env()
    records, _ = discover(roots)
    grouped, _ = records_by_split(records, load_splits())
    train = [r for r in grouped["train"] if r.kind == GENUINE]
    # one sample per dataset in turn, so every script is shown
    by_ds = {}
    for r in train:
        by_ds.setdefault(r.dataset, []).append(r)
    pyrng = random.Random(args.seed)
    picks = [pyrng.choice(by_ds[ds]) for i, ds in zip(range(args.rows), sorted(by_ds) * args.rows)]

    rng = np.random.default_rng(args.seed)
    n_aug = 3
    fig, axes = plt.subplots(args.rows, 1 + 2 * n_aug, figsize=(3 * (1 + 2 * n_aug), 1.6 * args.rows))
    for i, rec in enumerate(picks):
        raw = read_image(rec.path)
        axes[i, 0].imshow(raw if raw.ndim == 2 else raw[..., ::-1], cmap="gray")
        axes[i, 0].set_title(rec.dataset, fontsize=8)
        for j in range(n_aug):
            aug = augment(raw, rng)
            axes[i, 1 + j].imshow(aug, cmap="gray", vmin=0, vmax=255)
            try:
                out = preprocess(aug).image
            except EmptySignatureError:
                out = np.zeros((128, 256))
            axes[i, 1 + n_aug + j].imshow(out, cmap="gray", vmin=0, vmax=1)
    for ax in axes.ravel():
        ax.axis("off")
    axes[0, 1].set_title("augmented (photo-like)", fontsize=8)
    axes[0, 1 + n_aug].set_title("after preprocessing", fontsize=8)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=110)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
