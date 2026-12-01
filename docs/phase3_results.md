# Phase 3 Results (in progress)

Only the **validation** split has been used. Test and cross stay locked until the final run.

## E1, version 1 (Kaggle T4, 40 epochs, 1-draw val selection)

Raw numbers: [results/phase3/e1_v1/](../results/phase3/e1_v1/). Model: MobileNetV3-Small, 1.0M parameters, 128-d embedding. Training: 13,508 train images of 232 writers, about 82 s per epoch (55 min in total).

### Validation, full protocol (5 draws, 18,685 trials), checkpoint chosen by the 1-draw selection

| Aggregation | EER skilled | EER random | Baseline (HOG+LBP, min) |
|---|---|---|---|
| mean | 19.3% | 5.4% | |
| min | 17.9% | 5.0% | 26.5% / 7.5% |
| max | 24.0% | 8.3% | |
| **norm** | **17.8%** | **4.9%** | |

Per dataset (norm): Hindi 17.8% / 5.7%, CEDAR 16.1% / 3.4% (8 persons, noisy), UTSig 25.5% / 4.2% (simple forgeries 23.6%).

At the val skilled-EER threshold: FRR 17.8%, FAR skilled 17.8%, FAR random 1.5%, FAR simple 30.0%, FAR opposite-hand 18.8%.

### What went wrong, honestly

- **The selected checkpoint is from epoch 2** of 40. Val skilled EER (1 draw) moved between about 15% and 24% during training without a clear trend, while the training loss went to almost zero (only 5% of the anchors still violate the margin at the end). The epoch-2 value of 14.5% was a lucky draw: on the full 5-draw protocol the same checkpoint gives 17.8%.
- So in this run, **longer training improved random forgeries** (val random EER from about 5–6% to 2–3% with norm) **but not skilled forgeries**. The model learns the training writers' own forgeries by heart instead of a general rule. This is the overfitting risk named in the plan.
- **int8 quantisation is not usable**: val skilled EER 33.6% (fp32 ONNX: 17.8%) and it was not faster on Kaggle's CPU. The app will use the fp32 model (4.0 MB).
- A resume bug on the GPU (the saved RNG state was moved to the GPU) was found by the test suite on Kaggle. Fixed.

### Changes before the next runs

- Model selection uses the same 5-draw protocol as the final numbers (1 draw was too noisy).
- Then E1 (rerun) and E2–E5 in one Kaggle session, as planned. Those runs show whether forgery negatives, CosFace, a wider input or a bigger backbone help skilled forgeries, or whether stronger regularisation is needed (one of the two allowed tuning runs).

### Export (E1 v1)

| | |
|---|---|
| ONNX vs PyTorch, max embedding difference | 1.7 × 10⁻⁶ |
| Size (fp32) | 4.0 MB |
| CPU time, batch 1, Kaggle Xeon, 1 thread | 1.5 ms (preprocessing not included) |
| Calibration (Platt on val, norm score) | ECE 0.019; p(same writer) at the threshold = 0.68 |
