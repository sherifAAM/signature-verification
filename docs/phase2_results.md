# Phase 2 Results: Data and Baseline

Run: Kaggle notebook `sherifawny/signature-verification-phase2`, version 3 (CPU, Python 3.13, OpenCV 4.10.0). Raw numbers: [results/phase2/](../results/phase2/). Only the **validation** split was used. Test and cross stay locked until the end of Phase 3.

## Data found

| Dataset | Persons | Genuine / person | Forgeries / person | Notes |
|---|---|---|---|---|
| CEDAR | 55 | 24 | 24 skilled | matches the published size |
| BHSig260 Hindi | 160 | 24 | 30 skilled | person 123: the 24 genuine files carry a wrong person number in the file name; the folder number is used (24 files relabelled) |
| BHSig260 Bengali | 100 | 24 | 30 skilled | held out (cross) |
| UTSig (small version) | 115 | 27 | 6 skilled, 36 simple, 3 opposite-hand | person 4 has 5 skilled; the paper's "42 forgeries" are 6 skilled + 36 simple |

No unrecognised files and no conflicting files.

## Splits (by person, seed 42)

| train | val | test | cross |
|---|---|---|---|
| 232 | 49 | 49 | 100 (all Bengali) |

Val = 24 Hindi + 8 CEDAR + 17 UTSig persons. `tests/test_splits.py` checks the committed file for person leakage.

**Caveat:** only 8 CEDAR persons in val, so per-dataset CEDAR numbers on val are noisy.

## Input size

Cropped width/height (median): Bengali 4.9, Hindi 4.5, CEDAR 2.3, UTSig 1.4 ([figure](figures/aspect_ratios.png)). The model input stays **128×256 (2:1)**: it is closest to the scripts the app targets (Arabic-like and English). Very wide Indic signatures get less height after fitting. A wider input (e.g. 112×336) is a Phase 3 ablation.

## Preprocessing portability

Golden fixtures were generated on arm64 macOS. On Kaggle x86_64 with the same OpenCV version:

| fixture | max difference | pixels that differ |
|---|---|---|
| clean_scan | 0 | 0% |
| wide_signature | 0 | 0% |
| tall_signature | 0 | 0% |
| photo_like | 1 gray level (of 255) | 0.006% |

So the pipeline is bit-exact on clean input and differs by at most 1 gray level on a noisy photo across CPU architectures. Android phones are arm64, like the machine that made the fixtures. The real Python-vs-app check is done in Phase 4.

## Baseline: HOG + LBP, cosine distance, validation

Protocol: 3 references per person, 5 random draws, 20 random forgeries per draw **from the same dataset**. 18,685 trials.

| Aggregation of the 3 distances | EER skilled | EER random |
|---|---|---|
| mean | 32.1% | 10.9% |
| **min** | **26.5%** | **7.5%** |
| max | 36.5% | 17.3% |

Per dataset (min aggregation):

| Dataset (val persons) | EER skilled | EER random | EER simple |
|---|---|---|---|
| BHSig Hindi (24) | 18.0% | 3.7% | |
| CEDAR (8) | 28.4% | 8.4% | |
| UTSig (17) | 29.8% | 7.1% | 27.6% |

Threshold sensitivity (min aggregation, val). The threshold is set so that a given share of genuine signatures is rejected (FRR), and the table shows how many forgeries are then accepted (FAR):

| FRR | threshold | FAR skilled | FAR random | FAR simple |
|---|---|---|---|---|
| 1% | 0.801 | 93.2% | 54.9% | 92.0% |
| 5% | 0.651 | 79.9% | 14.4% | 67.1% |
| 10% | 0.568 | 63.7% | 3.4% | 45.5% |
| 20% | 0.489 | 41.3% | 0.6% | 28.8% |
| 30% | 0.430 | 20.6% | 0.1% | 18.4% |

Figures: [min](figures/baseline_val_min.png), [mean](figures/baseline_val_mean.png).

## What this tells us

- Taking the **closest** reference (min) works best for this baseline. Mean and min are both evaluated again for the CNN in Phase 3 before the rule is fixed.
- Random forgeries are fairly easy even for hand-crafted features. **Skilled forgeries are not:** at a usable FRR of 10%, the baseline accepts about 64% of skilled forgeries. That is the gap Phase 3 has to close.
- An earlier run that drew random forgeries from *all* datasets gave a random EER of 5.6% instead of 7.5%. The difference comes from dataset style (scanner, script), not from signature identity. That is why random forgeries are now drawn from the same dataset.
- Arabic-like signatures (UTSig) are the hardest of the three for the baseline (29.8% skilled EER).

## Not included in the repo

The augmentation preview grid (`augment_grid.png`) shows dataset signature images. It stays in `outputs/` (not committed), because the repo is public and the datasets' licenses do not clearly allow redistributing their images.
