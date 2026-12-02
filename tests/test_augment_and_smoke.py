import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from data.augment import augment
from data.datasets import discover
from data.preprocess import preprocess
from data.splits import save_splits, split_persons
from tests.synthetic import draw_signature, person_base

ROOT = Path(__file__).resolve().parent.parent


def test_augment_is_seeded_and_keeps_signature():
    rng = np.random.default_rng(0)
    img = draw_signature(person_base(rng), rng, 0.01)
    a = augment(img, np.random.default_rng(5))
    b = augment(img, np.random.default_rng(5))
    assert a.dtype == np.uint8 and a.shape == img.shape
    assert np.array_equal(a, b)
    for seed in range(20):  # preprocessing must still find a signature after augmentation
        preprocess(augment(img, np.random.default_rng(seed)))


def test_baseline_end_to_end_on_fake_data(fake_root, tmp_path):
    records, _ = discover([fake_root])
    persons = defaultdict(list)
    for r in records:
        persons[r.dataset].append(r.person_id)
    split_file = tmp_path / "splits.json"
    save_splits(split_persons(persons, 0), 0, split_file)
    out = tmp_path / "out"
    cmd = [sys.executable, "-m", "evaluation.evaluate_baseline", "--data_root", str(fake_root),
           "--output_dir", str(out), "--split_file", str(split_file), "--workers", "1", "--splits", "val"]
    subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True)
    metrics = json.loads((out / "val_metrics.json").read_text())
    assert "eer_skilled" in metrics["by_aggregation"]["mean"]
    assert (out / "val_mean.png").exists()
    assert metrics["aggregation"] in metrics["by_aggregation"] and "threshold" in metrics

    # A frozen rule is applied only to its own aggregation (FAR/FRR reported there, nowhere else).
    rule = tmp_path / "rule.json"
    rule.write_text(json.dumps({"aggregation": "min", "threshold": 0.5}))
    out2 = tmp_path / "out2"
    cmd2 = [sys.executable, "-m", "evaluation.evaluate_baseline", "--data_root", str(fake_root),
            "--output_dir", str(out2), "--split_file", str(split_file), "--workers", "1", "--splits", "val",
            "--threshold_file", str(rule)]
    subprocess.run(cmd2, cwd=ROOT, check=True, capture_output=True)
    m2 = json.loads((out2 / "val_metrics.json").read_text())["by_aggregation"]
    assert m2["min"]["threshold"] == 0.5 and "threshold" not in m2["mean"]


def test_test_split_is_guarded(fake_root, tmp_path):
    cmd = [sys.executable, "-m", "evaluation.evaluate_baseline", "--data_root", str(fake_root),
           "--output_dir", str(tmp_path), "--splits", "test"]
    res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    assert res.returncode != 0 and "final_test_run" in res.stdout + res.stderr
