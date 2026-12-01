"""Evaluate a trained embedding model with the full 3-reference protocol.

Validation (choose the decision rule and threshold):
    python -m evaluation.evaluate_model --checkpoint /kaggle/working/e1/best.pt \
        --data_root /kaggle/input --output_dir /kaggle/working/e1/eval --splits val

  writes  val_metrics.json      EER per aggregation, per dataset, sensitivity tables
          decision.json         chosen aggregation (lowest val skilled EER) and its
                                skilled-EER threshold = the app's operating point
          val_scores_<agg>.npz  scores + labels, input for evaluation.calibrate
          val_<agg>.png         histograms and FAR/FRR curves

Final run (ONCE, after everything is frozen):
    ... --splits test cross --final_test_run --decision_file <val dir>/decision.json

  The frozen rule and threshold are applied, and FAR/FRR at that threshold are
  reported next to the EERs. Per-trial scores are saved for failure analysis.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from data.datasets import data_roots_from_env, discover
from data.splits import load_splits, records_by_split
from evaluation.embed import embed_images, load_checkpoint, preprocess_config_from
from evaluation.protocol import build_trials, score_trials
from evaluation.report import plot_curves, save_json, summarise
from training.batches import preprocess_all

AGGREGATIONS = ("mean", "min", "max", "norm")


def embed_split(model, records, pcfg, device, workers):
    """record key -> embedding; also the keys of images where no ink was found."""
    images = preprocess_all([r.path for r in records], pcfg, workers, "preprocess")
    keep = [i for i, im in enumerate(images) if im is not None]
    Z = embed_images(model, [images[i] for i in keep], device)
    emb = {records[i].key: z for i, z in zip(keep, Z)}
    skipped = [r.key for i, r in enumerate(records) if images[i] is None]
    return emb, skipped


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data_root", default=None)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--splits", nargs="+", default=["val"], choices=["val", "test", "cross"])
    ap.add_argument("--final_test_run", action="store_true",
                    help="Required for test/cross. Use once, for the final report.")
    ap.add_argument("--decision_file", default=None, help="decision.json from the val run (needed for test/cross)")
    ap.add_argument("--split_file", default=None)
    ap.add_argument("--n_draws", type=int, default=5)
    ap.add_argument("--n_random", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    if {"test", "cross"} & set(args.splits):
        if not args.final_test_run:
            raise SystemExit("Refusing to touch test/cross without --final_test_run (see CLAUDE.md).")
        if not args.decision_file:
            raise SystemExit("test/cross need --decision_file from the val run (frozen rule + threshold).")
    decision = json.loads(Path(args.decision_file).read_text()) if args.decision_file else None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_checkpoint(args.checkpoint, device)
    cfg = ckpt["config"]
    pcfg = preprocess_config_from(cfg)
    out = Path(args.output_dir)

    roots = args.data_root.split(":") if args.data_root else data_roots_from_env()
    records, _ = discover(roots)
    grouped, _ = records_by_split(records, load_splits(Path(args.split_file)) if args.split_file else load_splits())

    for split in args.splits:
        recs = grouped.get(split, [])
        emb, skipped = embed_split(model, recs, pcfg, device, args.workers)
        usable = [r for r in recs if r.key in emb]
        trials = build_trials(usable, 3, args.n_draws, args.n_random, args.seed)
        threshold = decision["threshold"] if decision else None
        result = {"split": split, "checkpoint": str(args.checkpoint), "checkpoint_epoch": ckpt.get("epoch"),
                  "skipped_empty_images": skipped, "by_aggregation": {}}
        all_scores = {}
        for agg in AGGREGATIONS:
            scores = score_trials(trials, emb, "cosine", agg)
            all_scores[agg] = scores
            thr = threshold if decision and agg == decision["aggregation"] else None
            result["by_aggregation"][agg] = summarise(trials, scores, thr)
            plot_curves(trials, scores, out / f"{split}_{agg}.png", f"{cfg['model']['backbone']}, {split}, agg={agg}")

        if split == "val" and decision is None:
            best = min(AGGREGATIONS, key=lambda a: result["by_aggregation"][a]["eer_skilled"])
            m = result["by_aggregation"][best]
            decision = {"aggregation": best, "threshold": m["eer_threshold_skilled"],
                        "rule": "accept when D <= threshold (D = cosine-distance score, lower = more similar)",
                        "chosen_on": "val, lowest skilled-forgery EER; threshold = val skilled EER threshold",
                        "val_eer_skilled": m["eer_skilled"], "val_eer_random": m.get("eer_random"),
                        "checkpoint_epoch": ckpt.get("epoch"), "n_draws": args.n_draws}
            save_json(decision, out / "decision.json")
            for agg, s in all_scores.items():
                np.savez(out / f"val_scores_{agg}.npz", scores=s, labels=np.array([t.label for t in trials]))
            # FAR/FRR at the chosen threshold on val itself (for the sensitivity discussion)
            result["by_aggregation"][best] = summarise(trials, all_scores[best], decision["threshold"])

        if split != "val" or args.final_test_run:
            _save_trials(out / f"{split}_trials_{(decision or {}).get('aggregation', 'mean')}.csv",
                         trials, all_scores[(decision or {}).get("aggregation", "mean")])
        result["decision"] = decision
        save_json(result, out / f"{split}_metrics.json")
        _print(split, usable, trials, skipped, result, decision)


def _save_trials(path: Path, trials, scores):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["person_id", "draw", "ref1", "ref2", "ref3", "query", "label", "score"])
        for t, s in zip(trials, scores):
            w.writerow([t.person_id, t.draw, *t.refs, t.query, t.label, f"{s:.6f}"])


def _print(split, usable, trials, skipped, result, decision):
    print(f"\n== {split}: {len({r.person_id for r in usable})} persons, {len(trials)} trials, "
          f"{len(skipped)} empty images skipped")
    for agg, m in result["by_aggregation"].items():
        mark = "  <- app rule" if decision and agg == decision["aggregation"] else ""
        print(f"  agg={agg:4s}  EER skilled {m.get('eer_skilled', float('nan')):.2%}   "
              f"EER random {m.get('eer_random', float('nan')):.2%}{mark}")
        if "threshold" in m:
            print(f"        at threshold {m['threshold']:.4f}: FRR {m['frr']:.2%}  "
                  + "  ".join(f"FAR {k[4:]} {v:.2%}" for k, v in m.items() if k.startswith("far_")))
        for ds, d in m["by_dataset"].items():
            print(f"      {ds:8s} ({d['n_persons']:3d} persons)  skilled {d.get('eer_skilled', float('nan')):.2%}"
                  f"   random {d.get('eer_random', float('nan')):.2%}"
                  + (f"   simple {d['eer_simple']:.2%}" if "eer_simple" in d else ""))


if __name__ == "__main__":
    main()
