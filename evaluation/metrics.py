"""Verification metrics.

Convention used everywhere: a LOWER score means MORE similar.
A query is ACCEPTED (judged "same person") when score <= threshold.

  FRR(t) = fraction of genuine queries rejected  = P(score_genuine  > t)
  FAR(t) = fraction of impostor queries accepted = P(score_impostor <= t)
"""

from __future__ import annotations

import numpy as np


def far_frr(genuine: np.ndarray, impostor: np.ndarray, threshold: float) -> tuple[float, float]:
    genuine, impostor = np.asarray(genuine), np.asarray(impostor)
    far = float(np.mean(impostor <= threshold)) if impostor.size else float("nan")
    frr = float(np.mean(genuine > threshold)) if genuine.size else float("nan")
    return far, frr


def roc_curve(genuine: np.ndarray, impostor: np.ndarray):
    """FAR and FRR at every distinct score used as a threshold (sorted ascending)."""
    genuine = np.sort(np.asarray(genuine, dtype=np.float64))
    impostor = np.sort(np.asarray(impostor, dtype=np.float64))
    thresholds = np.unique(np.concatenate([genuine, impostor]))
    # number of scores <= t, via binary search (fast for large arrays)
    far = np.searchsorted(impostor, thresholds, side="right") / impostor.size
    frr = 1.0 - np.searchsorted(genuine, thresholds, side="right") / genuine.size
    return thresholds, far, frr


def eer(genuine: np.ndarray, impostor: np.ndarray) -> tuple[float, float]:
    """Equal error rate and the threshold where FAR and FRR are closest.

    Returns (eer, threshold). EER is the mean of FAR and FRR at that point,
    which is the usual approximation when the curves do not cross exactly.
    """
    if len(genuine) == 0 or len(impostor) == 0:
        return float("nan"), float("nan")
    thresholds, far, frr = roc_curve(genuine, impostor)
    i = int(np.argmin(np.abs(far - frr)))
    return float((far[i] + frr[i]) / 2), float(thresholds[i])


def sensitivity_table(genuine, impostors: dict[str, np.ndarray], frr_targets=(0.01, 0.02, 0.05, 0.10, 0.20, 0.30)):
    """What happens when the threshold is made stricter or more lenient.

    Thresholds are picked as quantiles of the genuine scores so that each row
    has a given FRR; the table then shows the FAR for each impostor type.
    Low FRR target = lenient threshold, high FRR target = strict threshold.
    """
    genuine = np.asarray(genuine)
    rows = []
    for target in frr_targets:
        thr = float(np.quantile(genuine, 1.0 - target))
        row = {"frr_target": target, "threshold": thr}
        _, row["frr"] = far_frr(genuine, np.array([]), thr)
        for name, imp in impostors.items():
            row[f"far_{name}"], _ = far_frr(genuine, imp, thr)
        rows.append(row)
    return rows
