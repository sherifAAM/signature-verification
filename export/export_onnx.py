"""Export the trained embedding model for the Android app.

    python -m export.export_onnx --checkpoint /kaggle/working/e1/best.pt \
        --val_dir /kaggle/working/e1/eval --output_dir /kaggle/working/e1/export \
        [--data_root /kaggle/input]     # optional: int8 model + val EER of fp32 vs int8

Writes to --output_dir (everything the app needs, in one place):
    model.onnx            fp32, input "image" (N,1,H,W) in [0,1], output "embedding" (N,D)
    model_int8.onnx       static int8 quantisation (QDQ, per channel), calibrated on 256
                          TRAIN images; only with --data_root. Used in the app only if
                          it barely changes the val EER (reported here).
    app_config.json       preprocessing config, input size, decision rule, threshold,
                          calibration, model size, timings, versions
    parity/               test images + expected preprocessed tensors + expected
                          embeddings, for the Python-vs-app parity check (Phase 4)
    export_report.json    PyTorch-vs-ONNX difference, sizes, CPU timings

The parity images are the synthetic golden fixtures from tests/fixtures (no
dataset images, so they can be shipped in the app and the public repo).
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from data.preprocess import config_dict, preprocess, read_image
from evaluation.embed import load_checkpoint, preprocess_config_from
from evaluation.report import save_json
from models.embedding import count_parameters

FIXTURES = Path(__file__).resolve().parent.parent / "tests" / "fixtures"
OPSET = 17


def export(model, path: Path, h: int, w: int):
    dummy = torch.zeros(1, 1, h, w)
    torch.onnx.export(model, dummy, str(path), opset_version=OPSET, input_names=["image"],
                      output_names=["embedding"], dynamic_axes={"image": {0: "n"}, "embedding": {0: "n"}},
                      do_constant_folding=True, dynamo=False)  # classic exporter on every torch version
    import onnx

    onnx.checker.check_model(onnx.load(str(path)))


def ort_session(path: Path, threads: int | None = None):
    import onnxruntime as ort

    so = ort.SessionOptions()
    if threads:
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def time_session(sess, h: int, w: int, runs: int = 100) -> dict:
    x = np.random.default_rng(0).random((1, 1, h, w), dtype=np.float32)
    for _ in range(10):
        sess.run(None, {"image": x})
    t = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(None, {"image": x})
        t.append((time.perf_counter() - t0) * 1000)
    return {"median_ms": float(np.median(t)), "p90_ms": float(np.percentile(t, 90))}


def parity_fixtures(model, sess, pcfg, out: Path) -> dict:
    """Preprocessed tensors and embeddings for the app's parity test.

    Files are raw little-endian float32 (.bin, easy to read in Kotlin) plus
    .npy copies; manifest.json lists shapes."""
    out.mkdir(parents=True, exist_ok=True)
    manifest, max_diff = [], 0.0
    for png in sorted(FIXTURES.glob("*.png")):
        img = preprocess(read_image(str(png)), pcfg).image.astype(np.float32)
        x = img[None, None]
        with torch.no_grad():
            z_torch = model(torch.from_numpy(x)).numpy()[0]
        z_onnx = sess.run(None, {"image": x})[0][0]
        max_diff = max(max_diff, float(np.abs(z_torch - z_onnx).max()))
        shutil.copy(png, out / png.name)
        for name, arr in (("preprocessed", img), ("embedding", z_onnx.astype(np.float32))):
            arr.astype("<f4").tofile(out / f"{png.stem}.{name}.bin")
            np.save(out / f"{png.stem}.{name}.npy", arr)
        manifest.append({"image": png.name, "preprocessed": f"{png.stem}.preprocessed.bin",
                         "preprocessed_shape": list(img.shape), "embedding": f"{png.stem}.embedding.bin",
                         "embedding_dim": int(z_onnx.shape[0])})
    save_json({"dtype": "float32 little-endian", "items": manifest}, out / "manifest.json")
    return {"n_images": len(manifest), "max_abs_diff_torch_vs_onnx": max_diff}


def load_split_images(data_root: str, split: str, pcfg, workers: int, limit: int | None = None,
                      split_file: str | None = None):
    """(records, uint8 images) of one split; images without ink are dropped."""
    import random

    from data.datasets import discover
    from data.splits import load_splits, records_by_split
    from training.batches import preprocess_all

    records, _ = discover(data_root.split(":"))
    recs = records_by_split(records, load_splits(Path(split_file)) if split_file else load_splits())[0][split]
    if limit:
        recs = sorted(random.Random(0).sample(recs, min(limit, len(recs))), key=lambda r: r.key)
    images = preprocess_all([r.path for r in recs], pcfg, workers, f"preprocess {split}")
    keep = [i for i, im in enumerate(images) if im is not None]
    return [recs[i] for i in keep], [images[i] for i in keep]


def quantize_int8(fp32: Path, int8: Path, calib_images: list):
    """Static QDQ int8 quantisation. (Dynamic quantisation turns convolutions into
    ConvInteger, which ONNX Runtime's CPU provider cannot run.)"""
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter(calib_images)

        def get_next(self):
            im = next(self.it, None)
            return None if im is None else {"image": (im.astype(np.float32) / 255.0)[None, None]}

    pre = int8.with_name("model_preprocessed.onnx")
    quant_pre_process(str(fp32), str(pre))
    quantize_static(str(pre), str(int8), Reader(), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)
    pre.unlink()


def val_eer_onnx(model_paths: dict, pcfg, data_root: str, decision: dict, workers: int,
                 split_file: str | None = None) -> dict:
    """Val skilled/random EER of each ONNX file with the frozen decision rule."""
    from evaluation.metrics import eer
    from evaluation.protocol import build_trials, score_trials, scores_by_label

    usable, images = load_split_images(data_root, "val", pcfg, workers, split_file=split_file)
    keep = list(range(len(images)))
    trials = build_trials(usable, 3, decision.get("n_draws", 5), 20, 0)
    out = {}
    for name, path in model_paths.items():
        sess = ort_session(path)
        Z = np.concatenate([sess.run(None, {"image": (np.stack([images[i] for i in keep[j:j + 128]])
                                                       .astype(np.float32) / 255.0)[:, None]})[0]
                            for j in range(0, len(keep), 128)])
        emb = {r.key: z for r, z in zip(usable, Z)}
        by = scores_by_label(trials, score_trials(trials, emb, "cosine", decision["aggregation"]))
        out[name] = {"eer_skilled": eer(by["genuine"], by["skilled"])[0],
                     "eer_random": eer(by["genuine"], by.get("random", []))[0]}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--val_dir", default=None, help="folder with decision.json and calibration.json")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--data_root", default=None, help="if given: compare fp32 and int8 val EER")
    ap.add_argument("--split_file", default=None)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    model, ckpt = load_checkpoint(args.checkpoint, "cpu")
    cfg = ckpt["config"]
    pcfg = preprocess_config_from(cfg)
    h, w = pcfg.out_h, pcfg.out_w

    fp32 = out / "model.onnx"
    export(model, fp32, h, w)
    models = {"fp32": fp32}
    if args.data_root:
        _, calib = load_split_images(args.data_root, "train", pcfg, args.workers, 256, args.split_file)
        models["int8"] = out / "model_int8.onnx"
        quantize_int8(fp32, models["int8"], calib)

    sess = ort_session(fp32)
    report = {"parity": parity_fixtures(model, sess, pcfg, out / "parity")}
    x = np.random.default_rng(1).random((8, 1, h, w), dtype=np.float32)
    with torch.no_grad():
        zt = model(torch.from_numpy(x)).numpy()
    report["parity"]["max_abs_diff_random_batch"] = float(np.abs(zt - sess.run(None, {"image": x})[0]).max())
    report["size_mb"] = {k: p.stat().st_size / 1e6 for k, p in models.items()}
    report["n_parameters"] = count_parameters(model)
    report["cpu_timing_batch1"] = {
        f"{name}_{t}thread": time_session(ort_session(p, t), h, w)
        for name, p in models.items() for t in (1, 4)
    }
    report["timing_machine"] = {"platform": platform.platform(), "processor": platform.processor()}

    decision = calibration = None
    if args.val_dir:
        decision = json.loads((Path(args.val_dir) / "decision.json").read_text())
        cal_path = Path(args.val_dir) / "calibration.json"
        calibration = json.loads(cal_path.read_text()) if cal_path.exists() else None
        if args.data_root:
            report["val_eer_onnx"] = val_eer_onnx(models, pcfg, args.data_root, decision, args.workers,
                                                  args.split_file)
    save_json(report, out / "export_report.json")

    import onnxruntime

    app_config = {
        "model_file": "model.onnx",
        "input": {"name": "image", "shape": [1, 1, h, w], "dtype": "float32",
                  "range": "[0, 1], ink bright on black, output of the preprocessing below"},
        "output": {"name": "embedding", "dim": model.emb_dim, "normalised": True},
        "preprocessing": config_dict(pcfg),
        "distance": "cosine: d = 1 - dot(a, b)",
        "decision": decision,
        "calibration": {k: calibration[k] for k in ("model", "a", "b", "p_at_threshold", "ece")} if calibration else None,
        "model": {"backbone": cfg["model"]["backbone"], "emb_dim": model.emb_dim,
                  "n_parameters": report["n_parameters"], "checkpoint_epoch": ckpt.get("epoch")},
        "versions": {"opencv": cv2.__version__, "torch": torch.__version__,
                     "onnxruntime": onnxruntime.__version__, "opset": OPSET},
    }
    save_json(app_config, out / "app_config.json")

    print(json.dumps({k: report[k] for k in ("parity", "size_mb", "cpu_timing_batch1")}, indent=2))
    if "val_eer_onnx" in report:
        print("val EER (ONNX):", json.dumps(report["val_eer_onnx"]))


if __name__ == "__main__":
    main()
