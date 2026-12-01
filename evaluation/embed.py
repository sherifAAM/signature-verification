"""Shared helpers: embed preprocessed images with a trained model, load checkpoints."""

from __future__ import annotations

import numpy as np
import torch

from data.preprocess import PreprocessConfig
from models.embedding import build_model


@torch.no_grad()
def embed_images(model, images, device, batch_size: int = 256) -> np.ndarray:
    """images: list of uint8 (H, W) preprocessed canvases -> (N, D) float32 embeddings."""
    model.eval()
    out = []
    for i in range(0, len(images), batch_size):
        x = torch.from_numpy(np.stack(images[i:i + batch_size]).astype(np.float32) / 255.0)[:, None]
        out.append(model(x.to(device)).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, model.emb_dim), np.float32)


def preprocess_config_from(cfg: dict) -> PreprocessConfig:
    """Training config -> preprocessing config (only the output size may change)."""
    size = cfg.get("input", {})
    return PreprocessConfig(out_h=size.get("height", 128), out_w=size.get("width", 256))


def load_checkpoint(path, device="cpu"):
    """Returns (model in eval mode, checkpoint dict). No pretrained download needed."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["config"]["model"], pretrained=False)
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), ckpt
