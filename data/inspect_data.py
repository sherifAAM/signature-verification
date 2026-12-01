"""Check what was found under the data roots and compare with published sizes.

Usage:
    python -m data.inspect_data --data_root /kaggle/input --output_dir outputs/inspect

Writes a JSON summary and an aspect-ratio histogram of the cropped signatures
(used to confirm the 128x256 model input size). Exit code 1 if any count
differs from EXPECTED_COUNTS, so a broken adapter is noticed immediately.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from data.datasets import EXPECTED_COUNTS, KINDS, KNOWN_GAPS, data_roots_from_env, discover_with_report
from data.preprocess import EmptySignatureError, crop_signature, read_image


def summarise(records):
    persons = defaultdict(set)
    per_person_kind = defaultdict(Counter)
    for r in records:
        persons[r.dataset].add(r.person_id)
        per_person_kind[(r.dataset, r.person_id)][r.kind] += 1

    summary, problems = {}, []
    for dataset in sorted(persons):
        counts = {k: Counter() for k in KINDS}
        for (ds, _), c in per_person_kind.items():
            if ds == dataset:
                for k in KINDS:
                    counts[k][c.get(k, 0)] += 1
        summary[dataset] = {
            "persons": len(persons[dataset]),
            "images": sum(1 for r in records if r.dataset == dataset),
            # e.g. {"genuine": {"24": 55}} = 55 persons have 24 genuine images
            "per_person": {k: {str(n): m for n, m in sorted(v.items())} for k, v in counts.items() if v},
        }
        expected = EXPECTED_COUNTS.get(dataset)
        if expected:
            if summary[dataset]["persons"] != expected["persons"]:
                problems.append(f"{dataset}: {summary[dataset]['persons']} persons, expected {expected['persons']}")
            for kind in KINDS:
                want = expected.get(kind, 0)
                for (ds, person), c in sorted(per_person_kind.items()):
                    if ds != dataset:
                        continue
                    allowed = KNOWN_GAPS.get((dataset, person, kind), want)
                    if c.get(kind, 0) != allowed:
                        problems.append(f"{person}/{kind}: {c.get(kind, 0)} images, expected {allowed}")
    return summary, problems


def aspect_ratios(records, n_per_dataset: int, seed: int):
    """Width/height of the cropped signature for a sample of images per dataset."""
    rng = random.Random(seed)
    by_ds = defaultdict(list)
    for r in records:
        by_ds[r.dataset].append(r)
    out = {}
    for ds, recs in sorted(by_ds.items()):
        sample = rng.sample(recs, min(n_per_dataset, len(recs)))
        ratios = []
        for r in sample:
            try:
                crop = crop_signature(read_image(r.path))
            except EmptySignatureError:
                continue
            h, w = crop.shape[:2]
            ratios.append(w / h)
        out[ds] = ratios
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_root", default=None, help="Folder(s) with datasets, ':'-separated. Defaults to $DATA_ROOT.")
    ap.add_argument("--output_dir", default="outputs/inspect")
    ap.add_argument("--aspect_samples", type=int, default=200, help="Images per dataset for the aspect-ratio histogram.")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    roots = args.data_root.split(":") if args.data_root else data_roots_from_env()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    records, unrecognised, report = discover_with_report(roots)
    summary, problems = summarise(records)
    print(json.dumps(summary, indent=2))
    print(f"\nRelabelled from folder number: {len(report['relabelled'])}")
    for p in report["relabelled"][:30]:
        print("  ", p)
    print(f"Conflicting files (same key, different file; second one dropped): {len(report['conflicts'])}")
    for a, b in report["conflicts"][:30]:
        print("   kept:", a, "\n   drop:", b)
    if report["conflicts"]:
        problems.append(f"{len(report['conflicts'])} conflicting files")
    print(f"\nUnrecognised image files: {len(unrecognised)}")
    for p in unrecognised[:20]:
        print("  ", p)

    ratios = aspect_ratios(records, args.aspect_samples, args.seed)
    all_r = np.array([x for v in ratios.values() for x in v])
    if len(all_r):
        q = np.percentile(all_r, [5, 25, 50, 75, 95]).round(2).tolist()
        print(f"\nCropped aspect ratio (w/h) percentiles 5/25/50/75/95: {q}")
        _plot_ratios(ratios, out / "aspect_ratios.png")

    (out / "summary.json").write_text(json.dumps(
        {"summary": summary, "problems": problems, "unrecognised_count": len(unrecognised),
         "relabelled": report["relabelled"], "conflicts": report["conflicts"],
         "unrecognised_examples": unrecognised[:50],
         "aspect_ratio_percentiles": {ds: np.percentile(v, [5, 25, 50, 75, 95]).round(3).tolist()
                                      for ds, v in ratios.items() if v}},
        indent=2))

    if problems:
        print("\nPROBLEMS (counts differ from the published dataset sizes):")
        for p in problems:
            print("  -", p)
        raise SystemExit(1)
    print("\nAll counts match the published dataset sizes.")


def _plot_ratios(ratios, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(0.5, 6, 45)
    for ds, v in ratios.items():
        ax.hist(v, bins=bins, alpha=0.5, label=ds)
    ax.axvline(2.0, color="k", linestyle="--", label="model input 256/128 = 2.0")
    ax.set_xlabel("cropped signature width / height")
    ax.set_ylabel("images")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
