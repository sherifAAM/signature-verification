# Phase 3 Results (in progress)

Only the **validation** split has been used. Test and cross stay locked until the final run.

## E1–E5 (Kaggle T4, 40 epochs each, checkpoint chosen on the 5-draw val protocol)

Raw numbers: `results/phase3/e1_v2`, `e2` … `e5`. Val = 49 unseen persons (Hindi 24, CEDAR 8, UTSig 17), 5 draws of 3 references. All numbers are **val** EERs with the `norm` aggregation unless marked; one seed per run.

| Run | Change vs. E1 | Best epoch | EER skilled | EER random | FAR simple* | FAR opp. hand* | Size fp32 | CPU 1 thread** |
|---|---|---|---|---|---|---|---|---|
| Baseline | HOG+LBP, min | – | 26.5% | 7.5% | | | | |
| E1 | MobileNetV3-S, triplet + forgery negatives, 128×256 | 17 | 14.8% | 2.7% | 28.2% | 25.9% | 4.0 MB | 1.5 ms |
| E2 | no forgery negatives | 37 | 18.4% | **1.1%** | 21.2% | 5.9% | 4.0 MB | 1.5 ms |
| E3 | ResNet-18 (rule chose `min`) | 9 | 15.0% | **30.5%** | 96.9% | 95.3% | 44.9 MB | 22.3 ms |
| E4 | + CosFace auxiliary loss | 31 | 14.2% | 2.4% | 23.7% | 16.9% | 4.0 MB | 1.5 ms |
| E5 | 112×336 input | 15 | 12.6% | 2.0% | 28.1% | 25.5% | 4.0 MB | 1.7 ms |
| **T1** | **E5 + CosFace (tuning run 1)** | 39 | **12.5%** | 2.1% | 26.8% | 18.0% | 4.0 MB | 1.8 ms |
| T2 | T1 with seed 1 (tuning run 2) | 7 | 12.6% | 1.8% | 25.4% | 16.9% | 4.0 MB | 1.8 ms |

\* FAR at that run's own val skilled-EER threshold. ** Kaggle Xeon, ONNX Runtime, batch 1, preprocessing not included.

Per dataset, skilled / random EER (norm): T1 Hindi 7.9/0.5, CEDAR 17.4/3.0, UTSig 27.8/3.1 · T2 7.5/0.7, 19.6/4.0, 25.7/1.9 · E1 Hindi 10.2/0.9, CEDAR 18.0/3.5, UTSig 31.5/4.7 · E4 10.7/1.1, 16.6/2.4, 27.5/3.7 · E5 6.3/1.0, 20.8/4.0, 30.4/2.4.

### What the experiments show

**Tuning runs (T1, T2).** Combining the wide input with CosFace gives the same skilled EER as E5 (12.5% vs. 12.6%), but two things improve: the val curve is flat at about 13% from epoch 11 to 40 (E5 jumped between 13% and 18%), and fewer opposite-hand (18% vs. 26%) and simple forgeries (27% vs. 28%) are accepted. T2, the same setup with another seed, lands at 12.6% / 1.8%: the seed changes the result by about 0.1–0.4 points overall and about 2 points per dataset, so the run-to-run noise is small compared with the gap to the baseline. Small differences between E1, E4 and E5 (under 1–2 points) should still be read with care.

**Chosen model: T1** (MobileNetV3-Small, 112×336 input, triplet with forgery negatives + CosFace, seed 0, epoch 39), `norm` aggregation, threshold = its val skilled-EER threshold 0.0949, Platt calibration (ECE 0.014; p(same writer) at the threshold 0.73). Reasons: best val skilled EER (tied with E5 and T2), the most stable training curve, lower FAR on opposite-hand and simple forgeries than E5, and confirmed by a second seed. T1 and not T2 because seed 0 was fixed before the runs. The plan's 2 tuning runs are now used up.

- **Every MobileNet run beats the baseline clearly** on both forgery types.
- **Forgery negatives (E1 vs. E2)** lower skilled EER from 18.4% to 14.8%, at a price: random EER rises from 1.1% to 2.7%, and opposite-hand signatures are accepted far more often (25.9% vs. 5.9%). The model learns "same shape" more than "same writer". Skilled forgeries are the main goal of the project, so forgery negatives stay.
- **A wider input (E5)** gives the best skilled EER (12.6%), mainly on Hindi (6.3%). It costs nothing in size and 0.2 ms.
- **CosFace (E4)** helps a little (14.8% → 14.2%) and lowers FAR on simple and opposite-hand forgeries.
- **ResNet-18 (E3) failed.** Skilled EER is similar, but random EER is 30%: different writers end up close together (UTSig random 26.5%, simple-forgery FAR 97%). It is also 11× larger and 15× slower. Rejected. Note: the aggregation rule picks on skilled EER only, so it chose `min` here; for choosing between runs both EERs are read.
- **UTSig (Persian) stays hard** in every run: skilled EER 27–31%, simple forgeries accepted 20–28% of the time. This matters for the Arabic signatures in the app and will be reported.
- **Caveats:** one seed per run, and the val set has only 49 persons (CEDAR only 8). Differences of 1–2 points (E1 vs. E4) may be noise. The best epoch is chosen on the same val set that reports the EER, so the val numbers are slightly optimistic; the test set will show the real value.
- **Training curves:** after about epoch 15 the val EER is flat (E1, E4, E5 around 14–15% skilled) while the training loss keeps falling. More epochs do not help; they do not hurt much either.
- **int8 is dropped for good:** skilled EER gets 7–11 points worse in every MobileNet run and it is about 2× slower on CPU. Parity of fp32 ONNX vs. PyTorch: below 1 × 10⁻⁶ in all runs. Calibration ECE 0.015–0.021 (MobileNet runs).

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
