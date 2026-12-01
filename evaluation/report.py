"""Turn protocol scores into the numbers and plots the brief asks for."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from evaluation.metrics import eer, far_frr, roc_curve, sensitivity_table
from evaluation.protocol import dataset_of, scores_by_label


def summarise(trials, scores, threshold: float | None = None) -> dict:
    """EER for skilled and random forgeries separately, plus a sensitivity table.

    `threshold` is the operating threshold chosen on VALIDATION. When it is
    given, FAR/FRR at that threshold are reported too (used for val->test).
    """
    by = scores_by_label(trials, scores)
    gen = by.get("genuine", np.array([]))
    impostors = {k: by[k] for k in ("skilled", "random", "simple", "opposite_hand") if k in by}

    out = {"n_trials": {k: int(len(v)) for k, v in by.items()},
           "n_persons": len({t.person_id for t in trials})}
    for name, imp in impostors.items():
        e, thr = eer(gen, imp)
        out[f"eer_{name}"] = e
        out[f"eer_threshold_{name}"] = thr
    out["sensitivity"] = sensitivity_table(gen, impostors)
    out["by_dataset"] = per_dataset(trials, scores)
    if threshold is not None:
        out["threshold"] = threshold
        for name, imp in impostors.items():
            far, frr = far_frr(gen, imp, threshold)
            out[f"far_{name}"] = far
            out["frr"] = frr
    return out


def per_dataset(trials, scores) -> dict:
    """EER per source dataset, so one easy dataset cannot hide a hard one."""
    scores = np.asarray(scores)
    groups = {}
    for i, t in enumerate(trials):
        groups.setdefault(dataset_of(t.person_id), []).append(i)
    out = {}
    for ds, idx in sorted(groups.items()):
        sub = [trials[i] for i in idx]
        by = scores_by_label(sub, scores[idx])
        gen = by.get("genuine", np.array([]))
        out[ds] = {"n_persons": len({t.person_id for t in sub})}
        for name in ("skilled", "random", "simple"):
            if name in by:
                out[ds][f"eer_{name}"] = eer(gen, by[name])[0]
    return out


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n")


def plot_curves(trials, scores, path: Path, title: str) -> None:
    """Score histograms and DET-style FAR/FRR curves for skilled and random."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by = scores_by_label(trials, scores)
    gen = by["genuine"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    bins = np.linspace(min(map(np.min, by.values())), max(map(np.max, by.values())), 60)
    for name in ("genuine", "skilled", "random"):
        if name in by:
            axes[0].hist(by[name], bins=bins, alpha=0.5, density=True, label=name)
    axes[0].set_xlabel("distance D (lower = more similar)")
    axes[0].set_ylabel("density")
    axes[0].legend()

    for name in ("skilled", "random"):
        if name in by:
            _, far, frr = roc_curve(gen, by[name])
            e, _ = eer(gen, by[name])
            axes[1].plot(far, frr, label=f"{name} (EER {e:.1%})")
    axes[1].plot([0, 1], [0, 1], "k:", lw=0.8)
    axes[1].set_xlabel("FAR")
    axes[1].set_ylabel("FRR")
    axes[1].set_xlim(0, 1)
    axes[1].set_ylim(0, 1)
    axes[1].legend()
    fig.suptitle(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
