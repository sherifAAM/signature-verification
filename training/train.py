"""Train the signature embedding CNN.

Usage (on Kaggle, GPU):
    python -m training.train --config configs/cnn_e1.yaml \
        --data_root /kaggle/input --output_dir /kaggle/working/e1 [--resume]

Writes to --output_dir:
    last.pt          full state, saved EVERY epoch (for --resume)
    best.pt          model with the best validation skilled-forgery EER
    metrics.csv      one row per epoch
    history.json     the same, plus run information (versions, config)

Model selection uses the VALIDATION split only (fast protocol: 1 draw).
The test and cross splits are never loaded here.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from data.datasets import OPPOSITE_HAND, data_roots_from_env, discover
from data.splits import load_splits, records_by_split
from evaluation.embed import embed_images, preprocess_config_from
from evaluation.metrics import eer
from evaluation.protocol import build_trials, score_trials, scores_by_label
from models.embedding import build_model, count_parameters
from training.batches import PKFBatchSampler, SignatureTrainSet, collate, preprocess_all
from training.losses import CosFace, batch_hard_triplet


def set_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _worker_init(_):
    cv2.setNumThreads(1)  # DataLoader workers already run in parallel


def lr_lambda_factory(warmup_steps: int, total_steps: int, min_factor: float = 0.01):
    """Linear warm-up, then cosine decay to min_factor of the base learning rate."""
    def f(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        t = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return min_factor + (1 - min_factor) * 0.5 * (1 + math.cos(math.pi * min(1.0, t)))
    return f


class ValEvaluator:
    """Fast validation EER (few draws) on cached, preprocessed val images."""

    def __init__(self, records, images, n_draws, n_random, aggs, seed):
        keep = [i for i, im in enumerate(images) if im is not None]
        self.records = [records[i] for i in keep]
        self.images = [images[i] for i in keep]
        self.trials = build_trials(self.records, 3, n_draws, n_random, seed)
        self.aggs = aggs

    def __call__(self, model, device) -> dict:
        Z = embed_images(model, self.images, device)
        emb = {r.key: z for r, z in zip(self.records, Z)}
        out = {}
        for agg in self.aggs:
            by = scores_by_label(self.trials, score_trials(self.trials, emb, "cosine", agg))
            for name in ("skilled", "random"):  # nan if a category is absent (tiny test data)
                out[f"val_eer_{name}_{agg}"] = eer(by["genuine"], by.get(name, []))[0]
        out["val_eer_skilled_best"] = float(np.nanmin([out[f"val_eer_skilled_{a}"] for a in self.aggs]))
        return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--data_root", default=None)
    ap.add_argument("--output_dir", default=os.environ.get("OUTPUT_DIR", "outputs/run"))
    ap.add_argument("--split_file", default=None)
    ap.add_argument("--resume", action="store_true", help="Continue from output_dir/last.pt")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default=None)
    # overrides for smoke tests
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--steps_per_epoch", type=int, default=None)
    ap.add_argument("--no_pretrained", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.epochs is not None:
        cfg["optim"]["epochs"] = args.epochs
    if args.steps_per_epoch is not None:
        cfg["optim"]["steps_per_epoch"] = args.steps_per_epoch
    if args.no_pretrained:
        cfg["model"]["pretrained"] = False
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    seed = cfg["seed"]
    set_seeds(seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.backends.cudnn.benchmark = True
    pcfg = preprocess_config_from(cfg)

    # ---- data (train + val only) -------------------------------------------
    roots = args.data_root.split(":") if args.data_root else data_roots_from_env()
    records, _ = discover(roots)
    splits = load_splits(Path(args.split_file)) if args.split_file else load_splits()
    grouped, missing = records_by_split(records, splits)
    if missing:
        raise SystemExit(f"{len(missing)} records belong to persons in no split.")
    train_recs = [r for r in grouped["train"] if r.kind != OPPOSITE_HAND]
    val_recs = grouped["val"]

    t0 = time.time()
    train_clean = preprocess_all([r.path for r in train_recs], pcfg, args.workers, "preprocess train")
    keep = [i for i, im in enumerate(train_clean) if im is not None]
    n_empty = len(train_recs) - len(keep)
    train_recs = [train_recs[i] for i in keep]
    train_clean = [train_clean[i] for i in keep]
    val_images = preprocess_all([r.path for r in val_recs], pcfg, args.workers, "preprocess val")
    print(f"preprocessed {len(train_recs)} train / {len(val_recs)} val images "
          f"in {time.time() - t0:.0f}s ({n_empty} train images without ink skipped)")

    writers = sorted({r.person_id for r in train_recs})
    writer_ids = {p: i for i, p in enumerate(writers)}
    s = cfg["sampler"]
    sampler = PKFBatchSampler(train_recs, s["P"], s["K"], s["F"], cfg["optim"]["steps_per_epoch"],
                              seed, s.get("balance_datasets", True))
    dataset = SignatureTrainSet(train_recs, train_clean, writer_ids, pcfg, cfg["augment"]["p"])
    loader = DataLoader(dataset, batch_sampler=sampler, num_workers=args.workers, collate_fn=collate,
                        pin_memory=device.type == "cuda", persistent_workers=args.workers > 0,
                        worker_init_fn=_worker_init)
    ev = cfg["eval"]
    evaluator = ValEvaluator(val_recs, val_images, ev["n_draws"], ev["n_random"], ev["aggregations"],
                             ev.get("trial_seed", 0))  # same val trials for every run, whatever the training seed

    # ---- model, losses, optimiser -------------------------------------------
    model = build_model(cfg["model"]).to(device)
    lcfg = cfg["loss"]
    cosface = None
    if lcfg.get("cosface_weight", 0) > 0:
        cosface = CosFace(model.emb_dim, len(writers), lcfg.get("cosface_s", 30.0),
                          lcfg.get("cosface_m", 0.35)).to(device)
    params = list(model.parameters()) + (list(cosface.parameters()) if cosface else [])
    o = cfg["optim"]
    optimiser = torch.optim.AdamW(params, lr=o["lr"], weight_decay=o["weight_decay"])
    total_steps = o["epochs"] * o["steps_per_epoch"]
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimiser, lr_lambda_factory(o["warmup_epochs"] * o["steps_per_epoch"], total_steps))
    use_amp = device.type == "cuda" and o.get("amp", True)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch, best, history = 0, float("inf"), []
    if args.resume and (out / "last.pt").exists():
        # load on CPU: the RNG state must stay a CPU ByteTensor (load_state_dict moves the rest)
        st = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        optimiser.load_state_dict(st["optimiser"])
        scheduler.load_state_dict(st["scheduler"])
        scaler.load_state_dict(st["scaler"])
        if cosface:
            cosface.load_state_dict(st["cosface"])
        torch.set_rng_state(st["torch_rng"])
        start_epoch, best, history = st["epoch"] + 1, st["best"], st["history"]
        print(f"resumed from epoch {st['epoch']} (best val skilled EER so far {best:.2%})")
    elif args.resume:
        print("--resume given but no last.pt found: starting from scratch")

    run_info = {
        "config": cfg, "args": vars(args), "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "opencv": cv2.__version__, "numpy": np.__version__},
        "n_train_images": len(train_recs), "n_train_writers": len(sampler.writers),
        "n_val_trials": len(evaluator.trials), "n_parameters": count_parameters(model),
    }
    (out / "run_info.json").write_text(json.dumps(run_info, indent=2))
    print(f"{run_info['n_parameters']:,} parameters, {len(sampler.writers)} writers, device {device}"
          + (f" ({run_info['gpu']})" if run_info["gpu"] else ""))

    # ---- training loop ------------------------------------------------------
    for epoch in range(start_epoch, o["epochs"]):
        model.train()
        sampler.set_epoch(epoch)
        t_ep = time.time()
        sums, n = {}, 0
        for x, writer, forg in loader:
            x, writer, forg = x.to(device, non_blocking=True), writer.to(device), forg.to(device)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                z = model(x)
            loss, stats = batch_hard_triplet(z, writer, forg, lcfg["margin"], lcfg.get("forgery_negatives", True))
            if cosface:
                cf = cosface(z, writer, ~forg)
                loss = loss + lcfg["cosface_weight"] * cf
                stats["cosface"] = float(cf)
            optimiser.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if o.get("grad_clip"):
                scaler.unscale_(optimiser)
                torch.nn.utils.clip_grad_norm_(params, o["grad_clip"])
            scaler.step(optimiser)
            scaler.update()
            scheduler.step()
            stats["loss"] = float(loss)
            for k, v in stats.items():
                if not (isinstance(v, float) and math.isnan(v)):
                    sums[k] = sums.get(k, 0.0) + v
            n += 1

        row = {"epoch": epoch, "lr": optimiser.param_groups[0]["lr"], "train_seconds": round(time.time() - t_ep, 1)}
        row.update({f"train_{k}": v / max(n, 1) for k, v in sums.items()})
        is_eval = (epoch + 1) % ev["every"] == 0 or epoch + 1 == o["epochs"]
        if is_eval:
            t_ev = time.time()
            row.update(evaluator(model, device))
            row["eval_seconds"] = round(time.time() - t_ev, 1)
            if row["val_eer_skilled_best"] < best:
                best = row["val_eer_skilled_best"]
                torch.save({"model": model.state_dict(), "config": cfg, "epoch": epoch, "val": row,
                            "preprocess": pcfg.__dict__}, out / "best.pt")
                row["is_best"] = True
        history.append(row)

        torch.save({"model": model.state_dict(), "optimiser": optimiser.state_dict(),
                    "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                    "cosface": cosface.state_dict() if cosface else None,
                    "torch_rng": torch.get_rng_state(), "epoch": epoch, "best": best,
                    "history": history, "config": cfg}, out / "last.pt")
        _write_logs(out, history, run_info)
        msg = f"epoch {epoch + 1:3d}/{o['epochs']}  loss {row.get('train_loss', float('nan')):.4f}  " \
              f"active {row.get('train_active', float('nan')):.2f}  {row['train_seconds']:.0f}s"
        if is_eval:
            msg += "  val EER skilled " + " ".join(
                f"{a}={row[f'val_eer_skilled_{a}']:.2%}" for a in ev["aggregations"]) + \
                "  random " + " ".join(f"{a}={row[f'val_eer_random_{a}']:.2%}" for a in ev["aggregations"]) + \
                ("  *best*" if row.get("is_best") else "")
        print(msg, flush=True)

    print(f"done. best val skilled EER {best:.2%}  ->  {out / 'best.pt'}")


def _write_logs(out: Path, history: list, run_info: dict):
    (out / "history.json").write_text(json.dumps({"run": run_info, "epochs": history}, indent=2))
    keys = []
    for row in history:
        keys += [k for k in row if k not in keys]
    with open(out / "metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(history)


if __name__ == "__main__":
    main()
