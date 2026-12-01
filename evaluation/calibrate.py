"""Confidence score: map the distance score D to P(same writer), fitted on VALIDATION.

    python -m evaluation.calibrate --val_dir /kaggle/working/e1/eval

Reads decision.json and val_scores_<agg>.npz written by evaluate_model, fits
a logistic (Platt) model

    p(D) = 1 / (1 + exp(-(a * D + b)))        (a < 0: larger distance, lower p)

and writes calibration.json and a reliability plot.

Class balance: genuine queries are weighted as much as impostors in total, and
skilled and random impostors count equally, so p reads as "probability of the
same writer when a genuine attempt and a forgery are equally likely". The true
mix in practice is unknown; the report states this assumption.

The app DECIDES with the threshold from decision.json and SHOWS p as the
confidence. calibration.json also stores p at that threshold, so the report
can say how they relate.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from evaluation.report import save_json

IMPOSTORS = ("skilled", "random")


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def balanced_weights(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """y (1 = genuine) and per-sample weights: genuine 0.5 in total, each impostor type 0.25."""
    keep = np.isin(labels, ("genuine",) + IMPOSTORS)
    labels = labels[keep]
    y = (labels == "genuine").astype(np.float64)
    w = np.zeros(len(labels))
    w[y == 1] = 0.5 / max(1, (y == 1).sum())
    present = [k for k in IMPOSTORS if (labels == k).any()]
    for k in present:
        w[labels == k] = 0.5 / len(present) / (labels == k).sum()
    return keep, y, w


def fit_platt(D: np.ndarray, y: np.ndarray, w: np.ndarray, iters: int = 100, l2: float = 1e-3) -> tuple[float, float]:
    """Weighted logistic regression on one feature (no extra dependency).

    D is standardised first (distances can be tiny), the fit uses damped Newton
    steps, and a small L2 penalty on the slope keeps it finite if the classes are
    perfectly separable (tiny test data). Returns (a, b) for the ORIGINAL D.
    """
    mu, sd = float(np.average(D, weights=w)), float(np.sqrt(np.average((D - np.average(D, weights=w)) ** 2, weights=w)))
    sd = sd if sd > 0 else 1.0
    X = np.stack([(D - mu) / sd, np.ones_like(D)], axis=1)
    R = np.diag([l2, 0.0])

    def loss(t):
        z = X @ t
        return float(np.sum(w * (np.logaddexp(0, z) - y * z)) + 0.5 * t @ R @ t)

    theta = np.zeros(2)
    for _ in range(iters):
        p = sigmoid(X @ theta)
        g = X.T @ (w * (p - y)) + R @ theta
        H = (X * (w * p * (1 - p))[:, None]).T @ X + R + 1e-12 * np.eye(2)
        step, f0 = np.linalg.solve(H, g), loss(theta)
        t = 1.0
        while loss(theta - t * step) > f0 and t > 1e-6:
            t /= 2
        theta = theta - t * step
        if np.abs(t * step).max() < 1e-10:
            break
    a = theta[0] / sd
    return float(a), float(theta[1] - a * mu)


def reliability(p, y, w, n_bins: int = 10):
    """Per-bin mean prediction vs. (weighted) observed genuine rate, and the ECE."""
    bins = np.linspace(0, 1, n_bins + 1)
    rows, ece = [], 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (p >= lo) & ((p < hi) if hi < 1 else (p <= hi))
        if not m.any():
            continue
        wb = w[m].sum()
        pred, obs = float(np.average(p[m], weights=w[m])), float(np.average(y[m], weights=w[m]))
        rows.append({"bin": [float(lo), float(hi)], "mean_predicted": pred, "observed": obs,
                     "weight": float(wb), "n": int(m.sum())})
        ece += wb / w.sum() * abs(pred - obs)
    return rows, float(ece)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--val_dir", required=True)
    args = ap.parse_args()
    val_dir = Path(args.val_dir)

    decision = json.loads((val_dir / "decision.json").read_text())
    data = np.load(val_dir / f"val_scores_{decision['aggregation']}.npz")
    keep, y, w = balanced_weights(data["labels"])
    D = data["scores"][keep].astype(np.float64)

    a, b = fit_platt(D, y, w)
    p = sigmoid(a * D + b)
    rows, ece = reliability(p, y, w)
    thr = decision["threshold"]
    result = {
        "model": "p_same_writer = 1 / (1 + exp(-(a * D + b)))",
        "a": a, "b": b,
        "aggregation": decision["aggregation"],
        "fitted_on": "val; genuine vs. skilled + random, classes balanced (see module docstring)",
        "p_at_threshold": float(sigmoid(a * thr + b)),
        "distance_at_p_0.5": float(-b / a),
        "threshold": thr,
        "ece": ece,
        "reliability": rows,
    }
    save_json(result, val_dir / "calibration.json")
    _plot(rows, val_dir / "calibration.png", ece)
    print(f"Platt: a={a:.3f} b={b:.3f}  ECE {ece:.3f}  p at threshold {thr:.4f} = {result['p_at_threshold']:.2f}  "
          f"(p=0.5 at D={result['distance_at_p_0.5']:.4f})")


def _plot(rows, path, ece):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([0, 1], [0, 1], "k:", lw=0.8)
    ax.plot([r["mean_predicted"] for r in rows], [r["observed"] for r in rows], "o-")
    ax.set_xlabel("predicted P(same writer)")
    ax.set_ylabel("observed share of genuine (balanced)")
    ax.set_title(f"Calibration on val (ECE {ece:.3f})")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
