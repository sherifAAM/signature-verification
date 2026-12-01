# Phase 2: Data Preparation and Baseline

Status: plan, waiting for confirmation. No code yet.

Goal of this phase: a deterministic preprocessing pipeline, leakage-free person-level splits with an automated test, the shared 3-reference evaluation code, a classical baseline with validation numbers, and phone-photo augmentation ready for Phase 3.

---

## 1. Data sources and loading

| Dataset | Source | How it reaches Kaggle |
|---|---|---|
| CEDAR + BHSig260 (Bengali, Hindi) | Kaggle `ishanikathuria/handwritten-signature-datasets` | "Add Data" in the notebook |
| UTSig | Author's Google Drive ("small version", ~60 MB), linked from the first author's site; full version referenced at `mlcm.ut.ac.ir/Datasets.html` **[verify which version we use and its resolution]** | You download it once and upload it as a **private** Kaggle dataset |

`data/datasets.py` gives one adapter per dataset. Each adapter turns the dataset's own folder layout into a common record:

```
{dataset, person_id, path, kind}   # kind ∈ {genuine, skilled, opposite_hand}
```

`person_id` is namespaced (`cedar_012`, `utsig_045`, `bhsig_h_101`) so ids from different datasets can never collide.

**Forgery ownership rule:** a forgery belongs to the person whose signature it *imitates*. It goes into that person's split. This is the leakage trap most projects miss: if X's forgeries sit in train while X is in test, the model has already seen X's signature shape.

Known limitation: the datasets do not always say *who the forger was*. A forger may also be a subject in another split. We cannot control that, and the report will say so.

---

## 2. Preprocessing (deterministic, mirrored in the app)

Pipeline in `data/preprocess.py`, using only OpenCV functions that exist with the same behavior in the OpenCV Android SDK:

| Step | OpenCV call | Why |
|---|---|---|
| 1. Grayscale | `cvtColor(BGR2GRAY)` | Colour of ink and paper is not identity. |
| 2. Flatten lighting | background = `GaussianBlur` with a large kernel (or `morphologyEx` close), then `divide(gray, background, scale=255)` | Removes shadows and uneven phone lighting. Scans are barely changed. |
| 3. Ink mask | `threshold(..., THRESH_BINARY_INV + THRESH_OTSU)` | Separates ink from paper with no manual threshold. |
| 4. Remove specks | `connectedComponentsWithStats`, drop components below a minimum area | Dust, paper texture and noise would otherwise stretch the bounding box. |
| 5. Crop | bounding box of the remaining ink + small margin | The signature, not its position on the page, is what matters. |
| 6. Clean background | inverted grayscale inside the mask, 0 outside | Keeps ink intensity (stroke pressure and thickness cues) but removes paper texture. |
| 7. Resize + pad | aspect-ratio-preserving `resize(INTER_AREA)` to fit, then `copyMakeBorder` centred, to **H×W = 128×256** | No distortion of the shape. Final size confirmed from the aspect-ratio histogram of all three datasets. |
| 8. Scale | `float32 / 255` → `[0, 1]` | Model input. |

The function also returns **quality signals** (ink pixel ratio, blur score from the variance of the Laplacian, mean brightness). The app's "reject empty, blurry or dark image" checks will use the same numbers, with thresholds chosen on data in Phase 4.

Determinism and parity rules:
- No randomness inside `preprocess`. Every parameter is a named constant in one config.
- Pin `opencv-python-headless` to the same major.minor version as the OpenCV Android SDK used in Phase 4.
- `tests/test_preprocess.py`: same input twice → byte-identical output; golden-output test on a few fixture images so any accidental change is caught.

Alternatives considered:

| Alternative | Why rejected |
|---|---|
| Fully binary output (0/1) | Simplest to match in the app, but throws away ink intensity. Kept as an ablation option in Phase 3 if parity turns out hard. |
| Raw grayscale, no background removal | The model could learn "scanner background vs phone background" instead of the signature. Dangerous because training data is scans and app data is photos. |
| Deskew / rotation normalization | People sign at a natural slant that may be part of their identity. Rotation robustness is handled by augmentation instead. |
| Fixed-size stretch without padding | Distorts wide and short signatures differently. |

---

## 3. Person-level splits

`data/make_splits.py` (seed fixed, output committed to `splits/`):

| Split | Contents |
|---|---|
| train | ~70% of persons in CEDAR, BHSig-Hindi, UTSig |
| val | ~15% of persons in each |
| test | ~15% of persons in each |
| cross | all 100 BHSig-Bengali persons |

Splitting is done per dataset (stratified by dataset), so every split contains all three sources.

`tests/test_splits.py` asserts:
- no `person_id` in more than one split,
- every image of a person, including forgeries of that person, is in that person's split,
- no image path appears twice,
- the split files are reproducible from the seed.

---

## 4. Evaluation protocol (shared by baseline and final model)

Written now in `evaluation/`, so the baseline and the Phase 3 model are measured with exactly the same code.

For every person in the evaluated split:
1. Draw 3 genuine references (fixed seed, repeated over **5 draws** to reduce luck from a single choice).
2. Queries:
   - **genuine:** the person's remaining genuine signatures,
   - **skilled:** that person's skilled forgeries,
   - **random:** genuine signatures of *other* persons in the same split (fixed sample size per person).
3. Score `D = agg(d1, d2, d3)` from the model's distance function.

Outputs: EER for skilled and for random forgeries separately, ROC/DET curves, FAR and FRR at a given threshold, and a threshold sensitivity table. The threshold is always chosen on **val** and only applied to other splits.

In Phase 2 we only report **val** numbers. The test split stays untouched until the single final run at the end of Phase 3, where baseline and final model are both run on it once.

---

## 5. Baseline

**Recommended:** HOG + LBP features on the preprocessed image, standardized with statistics from the train split, cosine distance, mean over the 3 references. No learning beyond the scaler. This is the honest "what do you get without deep learning" reference point.

**Optional second baseline (if time allows):** a writer-independent SVM in dissimilarity space (Rivard et al.): train on `|f(a) − f(b)|` pairs from train persons, labelled same/different, so it learns which feature differences matter.

Runs on CPU (Kaggle CPU or locally), no GPU needed.

| Alternative | Why not the main baseline |
|---|---|
| A basic Siamese CNN | That is close to the main model. A classical baseline shows more clearly what learning adds. |
| Pixel or template matching | Too weak to be a meaningful comparison. |

---

## 6. Phone-photo augmentation (training only)

`data/augment.py`, applied to the **raw image before preprocessing**, so the model learns from what the preprocessing outputs on photo-like inputs (as happens in the app):

- small rotation (about ±8°) and perspective warp (phone held at an angle),
- Gaussian and motion blur,
- brightness, contrast and gamma changes, plus a soft shadow gradient,
- Gaussian noise and JPEG compression,
- paper texture (blend with a smooth random noise pattern) and slight paper tint.

Library: `albumentations` (training only, so app parity is not needed for this part). A script saves a grid of before/after examples to `docs/figures/` so we can check by eye that the results look like real phone photos.

---

## 7. Deliverables of Phase 2

- `requirements.txt` with pinned versions, `README.md` with exact commands
- `data/` (adapters, preprocess, augment, make_splits), `evaluation/`, `models/baseline.py`
- `splits/*.json` committed
- `tests/` (leakage, preprocessing determinism and golden outputs, smoke test on tiny synthetic images)
- `kaggle/phase2_baseline.ipynb` (thin: clone, install, run scripts)
- Short results note: dataset statistics, aspect-ratio histogram, augmentation grid, baseline **val** EER (skilled/random) with ROC curves

## 8. What I need from you

1. Upload UTSig (from the author's Google Drive link) as a **private** Kaggle dataset.
2. Push this repo to GitHub (private is fine; the notebook will then use a token stored in Kaggle Secrets).
3. Optional, makes local work much easier: install the Kaggle CLI (`pip install kaggle`) and put your API token in `~/.kaggle/kaggle.json`. Then I can download a tiny sample of each dataset locally to write the adapters against the real folder layout, and push and run notebooks from here. Without it, send me the folder tree (`ls -R | head -100`) of each dataset from a Kaggle notebook.

Local machine: Python 3.12 is installed. Kaggle CLI is not.
