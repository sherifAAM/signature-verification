# Offline Signature Verification on Mobile

Writer-independent signature verification: enrol 3 genuine signatures, then check a new one on-device (Android), for Arabic and English signatures. Full requirements: [docs/brief.md](docs/brief.md). Plans: [Phase 1](docs/phase1_plan.md), [Phase 2](docs/phase2_plan.md), [Phase 3](docs/phase3_plan.md). Results: [Phase 2](docs/phase2_results.md).

## Layout

```
configs/      YAML configs (baseline, later the CNN)
data/         dataset adapters, preprocessing (mirrored in the app), augmentation, splits
evaluation/   3-reference protocol, EER / FAR / FRR, plots, evaluation scripts
models/       HOG+LBP baseline (Phase 2), embedding CNN (Phase 3)
training/     training loop (Phase 3)
export/       ONNX export + parity fixtures (Phase 3/4)
splits/       person-level split file (committed)
tests/        leakage, preprocessing, metrics, smoke tests (synthetic data)
kaggle/       thin notebooks that clone this repo and run the scripts
app/          Android app (Phase 4)
```

## Local setup (code and tests only; no datasets needed)

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q
```

The tests generate tiny synthetic datasets with the real file-name schemes, so the whole pipeline runs without downloading anything.

## Data

| Dataset | Where |
|---|---|
| CEDAR, BHSig260 (Bengali + Hindi) | Kaggle: `ishanikathuria/handwritten-signature-datasets` |
| UTSig | Author's Google Drive (small version, `SigResize/`), private Kaggle dataset `sherifawny/utsig-signatures`. Per person: 27 genuine, 6 skilled, 36 simple, 3 opposite-hand (person 4 has 5 skilled) |

`DATA_ROOT` (or `--data_root`) points at the folder that contains them; several roots can be joined with `:`. Files are recognised by name, so the exact folder nesting does not matter.

## Reproduce Phase 2 (on Kaggle)

Open `kaggle/phase2_baseline.ipynb`, set `REPO`, turn Internet on, add both datasets, run all. It runs these commands:

```bash
python -m data.inspect_data --data_root /kaggle/input --output_dir /kaggle/working/inspect
python -m data.make_splits --data_root /kaggle/input --seed 42          # once; commit splits/splits.json
python -m data.preview_augment --data_root /kaggle/input --out /kaggle/working/augment_grid.png
python -m evaluation.evaluate_baseline --config configs/baseline.yaml \
    --data_root /kaggle/input --output_dir /kaggle/working/baseline --splits val
```

## Reproduce Phase 3 (on Kaggle, GPU T4)

`kaggle/phase3/phase3_train.ipynb` (set `EXPERIMENTS`, e.g. `['e1']`). Pushed from the command line with
`kaggle kernels push -p kaggle/phase3 --accelerator NvidiaTeslaT4`. Per experiment it runs:

```bash
python -m training.train --config configs/cnn_e1.yaml --data_root /kaggle/input \
    --output_dir /kaggle/working/e1 --resume                     # checkpoint every epoch
python -m evaluation.evaluate_model --checkpoint /kaggle/working/e1/best.pt \
    --data_root /kaggle/input --output_dir /kaggle/working/e1/eval --splits val
python -m evaluation.calibrate --val_dir /kaggle/working/e1/eval
python -m export.export_onnx --checkpoint /kaggle/working/e1/best.pt --val_dir /kaggle/working/e1/eval \
    --output_dir /kaggle/working/e1/export --data_root /kaggle/input
```

Experiments: `cnn_e1` main (MobileNetV3-Small, triplet with forgery negatives), `e2` without forgery negatives,
`e3` ResNet-18, `e4` + CosFace, `e5` 112×336 input. All are compared on val only.

## Rules that the code enforces

- Splits are by person; `tests/test_splits.py` fails on any person leakage. Forgeries go with the person they imitate.
- `evaluate_baseline` and `evaluate_model` refuse the `test` and `cross` splits without `--final_test_run` (used once, at the end of Phase 3). Training never loads them.
- Preprocessing is deterministic; golden outputs in `tests/fixtures/` catch accidental changes. Regenerate them only on purpose: `python -m tests.make_golden`.
- OpenCV is pinned to 4.10.0, the same version as the OpenCV Android SDK used by the app.

## Versions

Local: Python 3.12 with `requirements.txt`. On Kaggle (Python 3.13), the notebook pins only OpenCV 4.10.0 and keeps Kaggle's own NumPy and scikit-image, then prints all versions. scikit-image is used only by the baseline, never by the preprocessing that must match the app.
