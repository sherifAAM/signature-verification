"""Losses for the writer-independent embedding.

Batch-hard triplet loss with forgery negatives
----------------------------------------------
Every sample in a batch has
    writer      int, the person the signature belongs to (a forgery belongs
                to the person it imitates)
    is_forgery  bool

For each GENUINE anchor:
    positives  = other genuine samples of the same writer
    negatives  = everything of another writer
                 + the anchor writer's OWN forgeries   <- the important part
    loss       = max(0, hardest positive distance - hardest negative distance + margin)

With `forgery_negatives=False` (ablation E2) the writer's own forgeries are
ignored, so only other writers act as negatives.

CosFace (additive cosine margin) auxiliary loss
-----------------------------------------------
Classifies GENUINE samples into the training writers (ablation E4). Forgeries
are skipped: they must not be pulled towards the writer they imitate.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def cosine_distance_matrix(z: torch.Tensor) -> torch.Tensor:
    """z: (N, D) unit vectors -> (N, N) cosine distances in [0, 2]."""
    return (1.0 - z @ z.t()).clamp(min=0.0)


def batch_hard_triplet(z: torch.Tensor, writer: torch.Tensor, is_forgery: torch.Tensor,
                       margin: float = 0.3, forgery_negatives: bool = True) -> tuple[torch.Tensor, dict]:
    """Returns (loss, stats). Anchors without a positive or a negative are skipped."""
    d = cosine_distance_matrix(z)
    n = z.shape[0]
    same = writer[:, None] == writer[None, :]
    genuine = ~is_forgery
    eye = torch.eye(n, dtype=torch.bool, device=z.device)

    pos_mask = same & genuine[None, :] & ~eye
    neg_mask = ~same
    if forgery_negatives:
        neg_mask = neg_mask | (same & is_forgery[None, :])
    else:
        # ablation: forgeries of the same writer are neither positive nor negative
        neg_mask = neg_mask & ~(same & is_forgery[None, :])

    anchors = genuine & pos_mask.any(1) & neg_mask.any(1)
    if not anchors.any():
        zero = z.sum() * 0.0
        return zero, {"active": 0.0, "d_pos": float("nan"), "d_neg": float("nan")}

    big = torch.finfo(d.dtype).max
    hardest_pos = torch.where(pos_mask, d, torch.zeros_like(d)).max(1).values
    hardest_neg = torch.where(neg_mask, d, torch.full_like(d, big)).min(1).values
    per_anchor = F.relu(hardest_pos - hardest_neg + margin)[anchors]

    # How hard are the forgery negatives compared with other writers? (logged only)
    stats = {
        "active": float((per_anchor > 0).float().mean()),
        "d_pos": float(hardest_pos[anchors].mean()),
        "d_neg": float(hardest_neg[anchors].mean()),
    }
    own_forg = same & is_forgery[None, :]
    if own_forg.any():
        stats["d_forgery"] = float(d[own_forg & genuine[:, None]].mean())
    return per_anchor.mean(), stats


class CosFace(nn.Module):
    """Additive cosine margin softmax over the training writers."""

    def __init__(self, emb_dim: int, n_classes: int, s: float = 30.0, m: float = 0.35):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(n_classes, emb_dim) * 0.01)
        self.s, self.m = s, m

    def forward(self, z: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if not mask.any():
            return z.sum() * 0.0
        z, labels = z[mask], labels[mask]
        cos = z @ F.normalize(self.weight, dim=1).t()
        logits = self.s * (cos - self.m * F.one_hot(labels, cos.shape[1]).to(cos.dtype))
        return F.cross_entropy(logits, labels)
