# Phase 3: Model Development and Evaluation

Status: plan, waiting for confirmation. No code yet.

Goal: a small writer-independent embedding CNN that clearly beats the HOG+LBP baseline on **skilled** forgeries (baseline val EER: 26.5% skilled, 7.5% random), a decision rule for the 3 references, a calibrated confidence score, and one final, honest test run.

---

## 1. Model

**Recommended: MobileNetV3-Small backbone, ImageNet-pretrained, 1-channel input, 128-d L2-normalised embedding.**

| Part | Choice | Why |
|---|---|---|
| Backbone | `torchvision` MobileNetV3-Small, pretrained | ~1.5M parameters in the feature extractor, a few MB on disk, built for phones. Pretraining helps a lot with only 232 training writers. |
| Input | 1×128×256 from `data/preprocess.py` | The first conv's RGB weights are summed into one channel, so the pretrained filters are kept. |
| Head | global average pool → linear → 128-d → L2 normalise | Cosine distance between embeddings, the same distance the protocol already uses. |
| Export | ONNX (opset 17), only standard ops (conv, BN, hard-swish, pooling, linear) | Runs in ONNX Runtime Android without custom operators. |

Alternatives:

| Alternative | Decision |
|---|---|
| ResNet-18 (pretrained) | **Run as a comparison.** Stronger and simpler, but about 11M parameters (~45 MB fp32). Kept if it is clearly better on val and still fast enough. |
| SigNet (Hafemann et al.) trained from scratch | Rejected: about 15M parameters, designed for much larger training sets (e.g. GPDS with hundreds of writers), and no pretrained weights for our setting. |
| Vision transformer | Rejected: needs much more data and is slower on phones. |
| Pair network (two images in, one score out) | Rejected in Phase 1: the app must store embeddings, not images. |

---

## 2. Training objective

**Recommended: batch-hard triplet loss on cosine distance, with skilled forgeries as explicit hard negatives.**

Each batch holds P writers × (K genuine + F forgeries of that writer), e.g. P=16, K=6, F=2:
- **positives:** other genuine signatures of the same writer;
- **negatives:** the writer's **own forgeries** (skilled, and UTSig simple) *and* other writers' genuine signatures;
- for every anchor the hardest positive and the hardest negative in the batch are used (batch-hard mining).

Training on the writer's own forgeries is what teaches the model the difference between "looks like X" and "is X". Without it, a model mostly learns to tell writers apart, which only solves random forgeries. This is tested directly by an ablation (E2).

Other details:
- **Dataset-balanced sampling:** writers are drawn evenly from Hindi, CEDAR and UTSig, so the Arabic-like UTSig writers are not outnumbered by Hindi.
- **Opposite-hand samples** are not used in training (they are the real writer, so they are neither clearly genuine nor forgeries). They stay a separate evaluation category.
- **Augmentation:** `data/augment.py` (phone-photo simulation) on raw images, applied with probability 0.7, then the fixed preprocessing.

| Alternative | Decision |
|---|---|
| Contrastive (pair) loss | Rejected as the main loss: it uses only one pair at a time, so it learns slowly from hard cases. |
| Softmax / CosFace over the 232 training writers | **Run as an ablation (E4)**: as an auxiliary loss next to the triplet loss. Works well for writer identity, but on its own it never sees forgeries. |
| Forgeries as their own class (SigNet-F style) | Covered by the explicit forgery negatives in the triplet loss. |

Optimiser: AdamW, learning rate 1e-3 with cosine decay and a short warm-up, weight decay 1e-4, mixed precision, about 40 epochs. Everything is set in a YAML config.

---

## 3. Training on Kaggle

- GPU notebook (T4 or P100), Internet on (clone the repo and download the pretrained weights). Pushed and watched from here with the Kaggle CLI, as in Phase 2.
- A checkpoint every epoch, `--resume`, metrics logged to CSV and JSON, all seeds fixed.
- **Model selection on val only:** every 2 epochs, compute the val EER with a fast version of the protocol (1 draw instead of 5). The best epoch by **val skilled EER** is kept.
- Budget: about 1–2 GPU hours per run. Kaggle gives about 30 GPU hours per week, which is enough for the experiment list below.
- Locally (CPU): unit tests and a 1-epoch smoke run on the synthetic data, so a run never fails on Kaggle because of a code bug.

### Experiments (all compared on val only)

| ID | Change | Question it answers |
|---|---|---|
| E1 | MobileNetV3-Small + triplet with forgery negatives | Main model |
| E2 | E1 without forgery negatives | How much do skilled forgeries in training help? |
| E3 | ResNet-18 instead of MobileNetV3 | Is a bigger backbone worth the size and speed? |
| E4 | E1 + CosFace auxiliary loss | Does writer classification help the embedding? |
| E5 | E1 with a 112×336 input | Do the very wide signatures need a wider input? |

At most 2 more runs to tune whatever wins (e.g. embedding size, augmentation strength). All results go into a table in `docs/phase3_results.md`, including the weak ones.

---

## 4. Decision rule and confidence score

**Aggregation of the 3 reference distances,** compared on val:
- **mean** of the 3 distances,
- **min** (the closest reference; best for the baseline),
- **normalised**: mean distance minus the average distance *among* the 3 references. A person whose own signatures vary a lot gets a more tolerant score automatically, without retraining.

The rule with the lowest val skilled EER is used in the app.

**Threshold:** chosen on val. Default operating point: the val **EER threshold for skilled forgeries**, a balanced choice. The report also shows the val sensitivity table (FRR 1–30% vs. FAR), so the trade-off is visible, and explains why the operating point was chosen.

**Confidence score:** a logistic (Platt) calibration fitted on val scores maps the distance D to a probability "same writer". Calibration quality is checked on val with a reliability plot. The app shows this percentage next to the decision.

---

## 5. Final evaluation (run once)

After the model, rule, threshold and calibration are frozen and committed, **one** run with `--final_test_run` evaluates the baseline and the final model on:

1. **test** (49 unseen persons: Hindi, CEDAR, UTSig): EER skilled and random, FAR and FRR at the frozen threshold, per dataset;
2. **cross** (100 Bengali persons, never trained on): same metrics;
3. **your phone photos** (Arabic and English): evaluated **locally on your Mac** with the exported ONNX model, so the photos never leave the computer. Includes skilled forgeries from your volunteers and the "bad input" photos for the quality checks.

The test split is not opened before that run (the evaluation scripts refuse to).

**Failure analysis:** the worst false accepts and false rejects from test and cross (public dataset images), grouped by cause (e.g. very wide signature, thin strokes, near-identical skilled forgery). Your own photos are analysed only by their numbers, unless you agree to me looking at specific images.

---

## 6. Export (first step towards Phase 4)

- `export/export_onnx.py`: PyTorch → ONNX, then check that ONNX Runtime gives the same embeddings as PyTorch (report the max absolute difference).
- Model size (fp32, and int8 dynamic quantisation if it barely changes val EER).
- First speed estimate: ONNX Runtime on CPU with 1 thread (Kaggle and your Mac). Real phone timing comes in Phase 4.
- The export folder also contains the preprocessing config, the decision rule, the threshold and the calibration parameters, so the app reads everything from one place.

---

## 7. Code to write

```
models/embedding.py         backbone + head
training/batches.py         P×(K+F) sampler, dataset-balanced, augmentation
training/losses.py          batch-hard triplet with forgery negatives, CosFace
training/train.py           loop, AMP, checkpoints, --resume, CSV/JSON log, val selection
evaluation/evaluate_model.py  same protocol as the baseline, all aggregations
evaluation/calibrate.py     threshold + Platt calibration from val
export/export_onnx.py       ONNX export, parity check, size, CPU timing
configs/cnn_e1.yaml ... e5  one config per experiment
kaggle/phase3_train.ipynb + kernel-metadata (GPU)
tests/                      loss and sampler tests, 1-epoch smoke run on synthetic data
```

Local setup: CPU-only PyTorch and ONNX Runtime are added to `requirements.txt`.

## 8. Risks

| Risk | Mitigation |
|---|---|
| Overfitting: only 232 training writers | Pretrained backbone, augmentation, weight decay, early selection on val |
| Kaggle session limits or quota | Checkpoints, `--resume`, small model, about 1–2 h per run |
| Skilled-forgery EER stays high | Reported honestly, with the E2 ablation showing what the forgery negatives contribute. The brief expects that skilled forgeries can still be accepted. |
| Phone photos are worse than the scans | Augmentation in training, and the separate phone-photo evaluation shows the real gap |
