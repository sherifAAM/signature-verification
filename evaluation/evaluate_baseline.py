"""Evaluate the HOG+LBP baseline with the 3-reference protocol.

Usage (Phase 2, validation only):
    python -m evaluation.evaluate_baseline --config configs/baseline.yaml \
        --data_root /kaggle/input --output_dir /kaggle/working/baseline --splits val

The test and cross (held-out Bengali) splits are refused unless
--final_test_run is passed. They are evaluated exactly once, at the end of
Phase 3, together with the final model, so no decision can leak from them.
"""

from __future__ import annotations

import argparse
import random
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml
from tqdm import tqdm

from data.datasets import data_roots_from_env, discover
from data.preprocess import EmptySignatureError, preprocess_path
from data.splits import load_splits, records_by_split
from evaluation.protocol import build_trials, score_trials
from evaluation.report import plot_curves, save_json, summarise
from models.baseline import BaselineConfig, Standardiser, extract

_CFG: BaselineConfig | None = None


def _init(cfg):
    global _CFG
    _CFG = cfg


def _features_one(path):
    try:
        vec, n_hog = extract(preprocess_path(path), _CFG)
        return vec, n_hog
    except EmptySignatureError:
        return None, None


def compute_features(records, cfg: BaselineConfig, workers: int, desc: str):
    """record key -> raw feature vector. Images with no ink are skipped and counted."""
    paths = [r.path for r in records]
    with Pool(workers, initializer=_init, initargs=(cfg,)) as pool:
        results = list(tqdm(pool.imap(_features_one, paths, chunksize=16), total=len(paths), desc=desc))
    feats, n_hog, skipped = {}, None, []
    for r, (vec, nh) in zip(records, results):
        if vec is None:
            skipped.append(r.key)
            continue
        feats[r.key] = vec
        n_hog = nh
    return feats, n_hog, skipped


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/baseline.yaml")
    ap.add_argument("--data_root", default=None)
    ap.add_argument("--output_dir", default="outputs/baseline")
    ap.add_argument("--splits", nargs="+", default=["val"], choices=["val", "cross", "test"])
    ap.add_argument("--final_test_run", action="store_true",
                    help="Required to evaluate on test. Use once, for the final report.")
    ap.add_argument("--threshold_file", default=None,
                    help="JSON from a val run; its EER threshold is applied to the other splits.")
    ap.add_argument("--split_file", default=None, help="Defaults to splits/splits.json.")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    if {"test", "cross"} & set(args.splits) and not args.final_test_run:
        raise SystemExit("Refusing to touch test/cross without --final_test_run (see CLAUDE.md).")

    cfg_all = yaml.safe_load(Path(args.config).read_text())
    fcfg = BaselineConfig(**{**cfg_all["features"], "lbp_grid": tuple(cfg_all["features"]["lbp_grid"])})
    pcfg = cfg_all["protocol"]
    seed = cfg_all["seed"]
    out = Path(args.output_dir)

    roots = args.data_root.split(":") if args.data_root else data_roots_from_env()
    records, _ = discover(roots)
    grouped, missing = records_by_split(
        records, load_splits(Path(args.split_file)) if args.split_file else load_splits())
    if missing:
        raise SystemExit(f"{len(missing)} records belong to persons that are in no split. Regenerate splits?")

    # 1. Standardisation statistics from TRAIN only.
    train = grouped["train"]
    rng = random.Random(seed)
    fit_recs = rng.sample(train, min(cfg_all["fit"]["max_train_images"], len(train)))
    train_feats, n_hog, _ = compute_features(fit_recs, fcfg, args.workers, "train (fit)")
    scaler = Standardiser(fcfg.lbp_weight).fit(np.stack(list(train_feats.values())), n_hog)

    # Frozen operating point from val: {"aggregation", "threshold"}. Old Phase 2 files
    # only hold "chosen_threshold" (mean aggregation). The threshold is applied ONLY
    # to its own aggregation; a threshold of one aggregation means nothing for another.
    threshold, thr_agg = None, None
    if args.threshold_file:
        import json
        tf = json.loads(Path(args.threshold_file).read_text())
        threshold = tf.get("threshold", tf.get("chosen_threshold"))
        thr_agg = tf.get("aggregation", "mean")

    for split in args.splits:
        recs = grouped.get(split, [])
        feats, _, skipped = compute_features(recs, fcfg, args.workers, split)
        keys = sorted(feats)
        Z = scaler.transform(np.stack([feats[k] for k in keys]))
        emb = dict(zip(keys, Z))
        usable = [r for r in recs if r.key in emb]
        trials = build_trials(usable, pcfg["n_refs"], pcfg["n_draws"], pcfg["n_random"], seed)

        result = {"split": split, "skipped_empty_images": skipped, "config": cfg_all, "by_aggregation": {}}
        for agg in pcfg["aggregations"]:
            scores = score_trials(trials, emb, pcfg["distance"], agg)
            result["by_aggregation"][agg] = summarise(trials, scores, threshold if agg == thr_agg else None)
            plot_curves(trials, scores, out / f"{split}_{agg}.png", f"HOG+LBP baseline, {split}, agg={agg}")

        if split == "val":
            # Operating point for later splits, same rule as the CNN: the aggregation with the
            # lowest val skilled EER, and its skilled-EER threshold.
            best = min(result["by_aggregation"], key=lambda a: result["by_aggregation"][a]["eer_skilled"])
            result["aggregation"] = best
            result["threshold"] = result["chosen_threshold"] = result["by_aggregation"][best]["eer_threshold_skilled"]
        if thr_agg:
            result["decision"] = {"aggregation": thr_agg, "threshold": threshold}
        save_json(result, out / f"{split}_metrics.json")

        print(f"\n== {split}: {len({r.person_id for r in usable})} persons, {len(trials)} trials, "
              f"{len(skipped)} empty images skipped")
        for agg, m in result["by_aggregation"].items():
            print(f"  agg={agg:4s}  EER skilled {m.get('eer_skilled', float('nan')):.2%}   "
                  f"EER random {m.get('eer_random', float('nan')):.2%}")
            for ds, d in m["by_dataset"].items():
                print(f"      {ds:8s} ({d['n_persons']:3d} persons)  skilled {d.get('eer_skilled', float('nan')):.2%}"
                      f"   random {d.get('eer_random', float('nan')):.2%}"
                      + (f"   simple {d['eer_simple']:.2%}" if "eer_simple" in d else ""))


if __name__ == "__main__":
    main()
