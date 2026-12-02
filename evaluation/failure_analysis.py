"""Failure analysis of the final run: the worst errors of the frozen model as images.

    python -m evaluation.failure_analysis --data_root /kaggle/input \
        --trials results/final/test_run/model/test_trials_norm.csv.gz \
                 results/final/test_run/model/cross_trials_norm.csv.gz \
        --app_config results/final/app_config.json --output_dir /kaggle/working/failures

Uses only the per-trial scores the final run already saved; nothing is re-scored
and nothing here can change the frozen model, rule or threshold.

Writes to --output_dir:
    <split>_<error>.png   contact sheets of the worst errors. One row per trial:
                          the 3 references and the query as the model sees them
                          (preprocessed), then the raw query photo, and the score.
                          error = fa_skilled, fa_random, fa_simple,
                          fa_opposite_hand (false accepts) or fr (false rejects)
    worst_trials.csv      the trials shown on the sheets
    failure_stats.json    error rates by query shape (aspect ratio) and ink amount,
                          and how concentrated the errors are per person

Only public dataset images are used (never the own phone photos).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from data.datasets import discover
from data.preprocess import PreprocessConfig, crop_signature, preprocess, quality_signals, read_image, to_gray

ERRORS = {"fa_skilled": "skilled", "fa_random": "random", "fa_simple": "simple",
          "fa_opposite_hand": "opposite_hand", "fr": "genuine"}


def read_trials(path: Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["score"] = float(r["score"])
    return rows


def worst(rows: list[dict], error: str, thr: float, n: int, per_person: int = 2) -> list[dict]:
    """The n most confident errors of one kind, one row per (person, query), at most
    `per_person` rows per person so the sheet shows many different people."""
    label = ERRORS[error]
    if error == "fr":
        cand = sorted((r for r in rows if r["label"] == label and r["score"] > thr), key=lambda r: -r["score"])
    else:
        cand = sorted((r for r in rows if r["label"] == label and r["score"] <= thr), key=lambda r: r["score"])
    seen, count, out = set(), defaultdict(int), []
    for r in cand:
        q = (r["person_id"], r["query"])
        if q in seen or count[r["person_id"]] >= per_person:
            continue
        seen.add(q)
        count[r["person_id"]] += 1
        out.append(r)
        if len(out) == n:
            break
    return out


def _tile(img: np.ndarray, h: int, w: int) -> np.ndarray:
    """Fit a grayscale image into an h x w white tile, keeping its aspect ratio."""
    s = min(h / img.shape[0], w / img.shape[1])
    small = cv2.resize(img, (max(1, int(img.shape[1] * s)), max(1, int(img.shape[0] * s))),
                       interpolation=cv2.INTER_AREA)
    tile = np.full((h, w), 255, np.uint8)
    y, x = (h - small.shape[0]) // 2, (w - small.shape[1]) // 2
    tile[y:y + small.shape[0], x:x + small.shape[1]] = small
    return tile


def contact_sheet(rows: list[dict], paths: dict, pcfg: PreprocessConfig, title: str, out: Path):
    """Rows: ref1 ref2 ref3 | query (preprocessed, ink shown dark on white) | raw query."""
    th, tw, gap, label_h = 90, 270, 6, 22
    cols = 5
    width = cols * tw + (cols + 1) * gap
    lines = []
    for r in rows:
        tiles = []
        for key in (r["ref1"], r["ref2"], r["ref3"], r["query"]):
            pre = preprocess(read_image(paths[key]), pcfg).image
            tiles.append(_tile((255 - pre * 255).astype(np.uint8), th, tw))
        tiles.append(_tile(to_gray(read_image(paths[r["query"]])), th, tw))
        line = np.full((th + label_h, width), 255, np.uint8)
        for i, t in enumerate(tiles):
            x = gap + i * (tw + gap)
            line[label_h:, x:x + tw] = t
            cv2.rectangle(line, (x, label_h), (x + tw - 1, label_h + th - 1), 200, 1)
        text = f"{r['person_id']}  query {r['query'].split('/', 1)[1]}  {r['label']}  D={r['score']:.3f}"
        cv2.putText(line, text, (gap, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 0, 1, cv2.LINE_AA)
        lines.append(line)
    header = np.full((40, width), 255, np.uint8)
    cv2.putText(header, title, (gap, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 0, 1, cv2.LINE_AA)
    cv2.putText(header, "ref 1 | ref 2 | ref 3 | query (model input) | query (raw image)", (gap, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, 80, 1, cv2.LINE_AA)
    cv2.imwrite(str(out), np.vstack([header] + lines))


def shape_stats(rows: list[dict], paths: dict, pcfg: PreprocessConfig, thr: float) -> dict:
    """Error rates by the query's crop aspect ratio (width / height) and ink ratio, in terciles."""
    feats = {}
    for key in {r["query"] for r in rows}:
        img = read_image(paths[key])
        crop = crop_signature(img, pcfg)
        feats[key] = {"aspect": crop.shape[1] / crop.shape[0], "ink": quality_signals(img, pcfg)["ink_ratio"]}
    out = {}
    for feat in ("aspect", "ink"):
        vals = np.array([feats[k][feat] for k in feats])
        edges = np.quantile(vals, [0, 1 / 3, 2 / 3, 1])
        table = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            sel = [r for r in rows if lo <= feats[r["query"]][feat] <= hi]
            g = [r for r in sel if r["label"] == "genuine"]
            s = [r for r in sel if r["label"] == "skilled"]
            table.append({"range": [float(lo), float(hi)],
                          "frr": float(np.mean([r["score"] > thr for r in g])) if g else None,
                          "far_skilled": float(np.mean([r["score"] <= thr for r in s])) if s else None,
                          "n_genuine": len(g), "n_skilled": len(s)})
        out[f"by_query_{feat}_tercile"] = table
    return out


def concentration(rows: list[dict], thr: float) -> dict:
    """Share of the errors caused by the worst 20% of persons, and persons without errors."""
    res = {}
    for name, label, wrong in (("fr", "genuine", lambda s: s > thr), ("fa_skilled", "skilled", lambda s: s <= thr)):
        per = defaultdict(int)
        persons = {r["person_id"] for r in rows}
        for r in rows:
            if r["label"] == label and wrong(r["score"]):
                per[r["person_id"]] += 1
        counts = sorted((per.get(p, 0) for p in persons), reverse=True)
        k = max(1, len(counts) // 5)
        res[name] = {"persons": len(counts), "persons_without_error": sum(c == 0 for c in counts),
                     "share_of_errors_worst_20pct_persons": sum(counts[:k]) / max(1, sum(counts))}
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--trials", nargs="+", required=True, help="<split>_trials_<agg>.csv[.gz] from the final run")
    ap.add_argument("--app_config", required=True, help="frozen app_config.json (preprocessing + threshold)")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--n", type=int, default=12, help="trials per contact sheet")
    args = ap.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    app = json.loads(Path(args.app_config).read_text())
    pcfg = PreprocessConfig(**app["preprocessing"])
    thr = app["decision"]["threshold"]
    records, _ = discover(args.data_root.split(":"))
    paths = {r.key: r.path for r in records}

    stats, shown = {}, []
    for tpath in map(Path, args.trials):
        split = tpath.name.split("_trials")[0]
        rows = read_trials(tpath)
        stats[split] = {"concentration": concentration(rows, thr), **shape_stats(rows, paths, pcfg, thr)}
        for error in ERRORS:
            sel = worst(rows, error, thr, args.n)
            if not sel:
                continue
            kind = "false rejects (genuine scored as different)" if error == "fr" else \
                f"false accepts ({ERRORS[error]} forgery scored as same writer)"
            contact_sheet(sel, paths, pcfg, f"{split}: worst {len(sel)} {kind}, threshold {thr:.4f}",
                          out / f"{split}_{error}.png")
            shown += [{"split": split, "error": error, **r} for r in sel]
            print(f"{split} {error}: {len(sel)} shown")

    with open(out / "worst_trials.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(shown[0]))
        w.writeheader()
        w.writerows(shown)
    (out / "failure_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
