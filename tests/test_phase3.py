"""Phase 3: model, losses, batch plan, calibration, and an end-to-end smoke run
(train 1 tiny epoch -> evaluate on val -> calibrate -> export ONNX) on synthetic data."""

import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from data.datasets import GENUINE, OPPOSITE_HAND, SignatureRecord, discover
from data.splits import save_splits, split_persons
from evaluation.calibrate import balanced_weights, fit_platt, sigmoid
from evaluation.protocol import Trial, score_trials
from models.embedding import SignatureEmbedder
from training.batches import PKFBatchSampler
from training.losses import batch_hard_triplet

ROOT = Path(__file__).resolve().parent.parent


# ---- model -----------------------------------------------------------------

@pytest.mark.parametrize("backbone", ["mobilenet_v3_small", "resnet18"])
def test_embedder_shape_and_unit_norm(backbone):
    m = SignatureEmbedder(backbone, emb_dim=32, pretrained=False).eval()
    z = m(torch.rand(3, 1, 128, 256))
    assert z.shape == (3, 32)
    assert torch.allclose(z.norm(dim=1), torch.ones(3), atol=1e-5)


# ---- loss ------------------------------------------------------------------

def _toy_batch():
    """Writer 0: two genuine at e0 and one forgery that is IDENTICAL to them.
    Writer 1: two genuine far away."""
    e0, e1 = torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])
    z = torch.stack([e0, e0, e0, e1, e1])
    writer = torch.tensor([0, 0, 0, 1, 1])
    forg = torch.tensor([False, False, True, False, False])
    return z, writer, forg


def test_forgery_negatives_are_used():
    z, writer, forg = _toy_batch()
    with_f, _ = batch_hard_triplet(z, writer, forg, margin=0.3, forgery_negatives=True)
    without, _ = batch_hard_triplet(z, writer, forg, margin=0.3, forgery_negatives=False)
    # the identical forgery is a violating negative only when forgery negatives are on
    assert with_f.item() > 0.1
    assert without.item() == pytest.approx(0.0)


def test_forgeries_are_never_anchors_or_positives():
    z, writer, forg = _toy_batch()
    z = z.clone()
    z[2] = torch.tensor([-1.0, 0.0])  # move the forgery far away: no violation left
    loss, _ = batch_hard_triplet(z, writer, forg, margin=0.3)
    assert loss.item() == pytest.approx(0.0)


# ---- batch plan ------------------------------------------------------------

def _records():
    recs = []
    for ds, n_writers in (("bhsig_h", 20), ("cedar", 6), ("utsig", 8)):
        for p in range(n_writers):
            pid = f"{ds}_{p:03d}"
            for i in range(8):
                recs.append(SignatureRecord(ds, pid, GENUINE, i, f"/x/{pid}/g{i}"))
            for i in range(3):
                recs.append(SignatureRecord(ds, pid, "skilled", i, f"/x/{pid}/f{i}"))
    return recs


def test_batches_are_balanced_and_well_formed():
    recs = _records()
    s = PKFBatchSampler(recs, P=6, K=4, F=2, steps_per_epoch=20, seed=1)
    for batch in s:
        assert len(batch) == 6 * 6
        idx = [i for i, _ in batch]
        per_writer = Counter(recs[i].person_id for i in idx)
        assert len(per_writer) == 6 and set(per_writer.values()) == {6}
        per_ds = Counter(recs[i].dataset for i in idx)
        assert set(per_ds.values()) == {12}  # 2 writers x 6 samples per dataset
        forg = Counter((recs[i].person_id, recs[i].kind != GENUINE) for i in idx)
        assert all(v == (2 if is_f else 4) for (_, is_f), v in forg.items())


def test_batches_are_deterministic_per_epoch():
    recs = _records()
    a = PKFBatchSampler(recs, 6, 4, 2, 5, seed=1)
    b = PKFBatchSampler(recs, 6, 4, 2, 5, seed=1)
    b.set_epoch(0)
    assert list(a) == list(b)
    b.set_epoch(1)
    assert list(a) != list(b)


def test_no_forgeries_when_F_is_zero():
    recs = _records()
    for batch in PKFBatchSampler(recs, 6, 4, 0, 5, seed=1):
        assert all(recs[i].kind == GENUINE for i, _ in batch)


# ---- protocol: normalised aggregation --------------------------------------

def test_norm_aggregation_tolerates_variable_writers():
    """Same query distance, but the writer whose references vary more gets the lower score."""
    emb = {"q": np.array([1.0, 0.0]),
           "tight1": np.array([0.8, 0.6]), "tight2": np.array([0.8, 0.6]), "tight3": np.array([0.8, 0.6]),
           "loose1": np.array([0.8, 0.6]), "loose2": np.array([0.8, -0.6]), "loose3": np.array([0.8, 0.6])}
    tight = Trial("a", 0, ("tight1", "tight2", "tight3"), "q", "genuine")
    loose = Trial("b", 0, ("loose1", "loose2", "loose3"), "q", "genuine")
    s_mean = score_trials([tight, loose], emb, "cosine", "mean")
    s_norm = score_trials([tight, loose], emb, "cosine", "norm")
    assert s_mean[0] == pytest.approx(s_mean[1])
    assert s_norm[1] < s_norm[0]


# ---- calibration -----------------------------------------------------------

def test_platt_recovers_a_known_logistic_model():
    rng = np.random.default_rng(0)
    D = rng.uniform(0, 1, 20000)
    a_true, b_true = -12.0, 4.0
    y_bool = rng.random(D.size) < sigmoid(a_true * D + b_true)
    labels = np.where(y_bool, "genuine", "skilled")
    keep, y, w = balanced_weights(labels)
    a, b = fit_platt(D[keep], y, np.ones_like(y) / y.size)
    assert a == pytest.approx(a_true, rel=0.1) and b == pytest.approx(b_true, rel=0.1)
    assert w.sum() == pytest.approx(1.0)


# ---- end-to-end smoke run ----------------------------------------------------

def test_train_eval_calibrate_export_smoke(fake_root, tmp_path):
    records, _ = discover([fake_root])
    persons = defaultdict(list)
    for r in records:
        persons[r.dataset].append(r.person_id)
    split_file = tmp_path / "splits.json"
    save_splits(split_persons(persons, 0), 0, split_file)

    cfg = yaml.safe_load((ROOT / "configs" / "cnn_e1.yaml").read_text())
    cfg["model"]["pretrained"] = False
    cfg["sampler"].update(P=3, K=2, F=1)
    cfg["optim"].update(epochs=1, steps_per_epoch=2, warmup_epochs=1)
    cfg_file = tmp_path / "cfg.yaml"
    cfg_file.write_text(yaml.safe_dump(cfg))
    run, ev, ex = tmp_path / "run", tmp_path / "eval", tmp_path / "export"
    common = ["--data_root", str(fake_root), "--split_file", str(split_file), "--workers", "0"]

    def py(*args):
        res = subprocess.run([sys.executable, "-m", *args], cwd=ROOT, capture_output=True, text=True)
        assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-3000:]
        return res

    py("training.train", "--config", str(cfg_file), "--output_dir", str(run), *common)
    assert (run / "best.pt").exists() and (run / "last.pt").exists() and (run / "metrics.csv").exists()
    py("training.train", "--config", str(cfg_file), "--output_dir", str(run), "--resume", *common)  # no-op resume

    py("evaluation.evaluate_model", "--checkpoint", str(run / "best.pt"), "--output_dir", str(ev), *common)
    decision = json.loads((ev / "decision.json").read_text())
    assert decision["aggregation"] in ("mean", "min", "max", "norm")
    py("evaluation.calibrate", "--val_dir", str(ev))
    assert "a" in json.loads((ev / "calibration.json").read_text())

    py("export.export_onnx", "--checkpoint", str(run / "best.pt"), "--val_dir", str(ev), "--output_dir", str(ex))
    report = json.loads((ex / "export_report.json").read_text())
    assert report["parity"]["max_abs_diff_torch_vs_onnx"] < 1e-4
    app = json.loads((ex / "app_config.json").read_text())
    assert app["decision"]["threshold"] == decision["threshold"]


def test_model_eval_refuses_test_split(tmp_path):
    res = subprocess.run([sys.executable, "-m", "evaluation.evaluate_model", "--checkpoint", "x.pt",
                          "--output_dir", str(tmp_path), "--splits", "test"],
                         cwd=ROOT, capture_output=True, text=True)
    assert res.returncode != 0 and "final_test_run" in res.stdout + res.stderr


def test_training_never_sees_opposite_hand():
    src = (ROOT / "training" / "train.py").read_text()
    assert "r.kind != OPPOSITE_HAND" in src and OPPOSITE_HAND == "opposite_hand"


def test_failure_analysis_runs_on_fake_trials(fake_root, tmp_path):
    """Contact sheets and stats from a per-trial CSV (random scores, synthetic images)."""
    import csv as _csv

    from data.preprocess import DEFAULT_CONFIG, config_dict
    from evaluation.protocol import build_trials

    records, _ = discover([fake_root])
    trials = build_trials(records, 3, 2, 5, 0)
    rng = np.random.default_rng(0)
    tfile = tmp_path / "test_trials_norm.csv"
    with open(tfile, "w", newline="") as f:
        w = _csv.writer(f)
        w.writerow(["person_id", "draw", "ref1", "ref2", "ref3", "query", "label", "score"])
        for t in trials:
            w.writerow([t.person_id, t.draw, *t.refs, t.query, t.label, f"{rng.uniform(-0.1, 0.3):.6f}"])
    app = tmp_path / "app_config.json"
    app.write_text(json.dumps({"preprocessing": config_dict(DEFAULT_CONFIG), "decision": {"threshold": 0.1}}))
    out = tmp_path / "fail"
    res = subprocess.run([sys.executable, "-m", "evaluation.failure_analysis", "--data_root", str(fake_root),
                          "--trials", str(tfile), "--app_config", str(app), "--output_dir", str(out), "--n", "3"],
                         cwd=ROOT, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr[-3000:]
    assert (out / "test_fr.png").exists() and (out / "worst_trials.csv").exists()
    stats = json.loads((out / "failure_stats.json").read_text())["test"]
    assert "by_query_aspect_tercile" in stats and "concentration" in stats
