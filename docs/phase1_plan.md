# Phase 1: Planning and Literature

Status: draft v2, waiting for confirmation. No code is written in this phase.

Facts marked **[verify]** (licenses, exact counts) must be checked against the dataset's official page before we rely on them.

## Decisions taken (from the project owner)

| Topic | Decision |
|---|---|
| Team | Solo project |
| Deadline | Self-set, no external deadline. The timeline below is a personal target. |
| Training | Kaggle GPU notebooks. Code lives in the repo; the notebook only clones and runs scripts. |
| Test phone | Samsung Galaxy S22 Ultra (Android) |
| Own data | 10–20 people, Arabic and English signatures, phone photos, with consent |
| Dataset access | **No license requests.** Only datasets that can be downloaded directly are used. This drops GPDS Synthetic and MCYT-75. |

---

## (a) Problem formulation

### Chosen formulation: writer-independent metric learning

We learn one embedding function `f(x) -> R^d` (a small CNN) that maps a preprocessed signature image to a vector. Signatures by the same person land close together, and signatures by different people or forgers land far apart. Verification for any person, including people never seen in training, works like this:

1. **Enroll:** compute `e1, e2, e3 = f(r1), f(r2), f(r3)` for the 3 references. Store only these vectors.
2. **Verify:** compute `q = f(test)`, then the distances `d_i = dist(q, e_i)`.
3. **Aggregate:** `D = agg(d1, d2, d3)` (mean by default; min, max and a spread-normalized score are compared on validation in Phase 3).
4. **Decide:** "similar" if `D < τ`. Map `D` to a confidence score (calibrated on validation data, for example with logistic/Platt scaling).

Training uses contrastive or triplet loss. Negatives are random signatures of other writers *and* skilled forgeries of the anchor writer (when the dataset has them), so the model learns the hard case on purpose.

### Why this formulation

| Requirement in the brief | How metric learning satisfies it |
|---|---|
| Works for people never seen before, no retraining | `f` is fixed. A new person is only 3 forward passes. |
| Exactly 3 references | No training per user. The 3 embeddings are the user's whole model. |
| Store derived data, not images | We store `3 × d` floats per profile. |
| Confidence, not only yes/no | `D` is continuous and can be calibrated. |
| Fast on a mid-range phone | One small CNN forward pass per verification (references are cached). |

### Alternatives considered

| Alternative | Why rejected (or where it is used) |
|---|---|
| **Writer-dependent classifier** (one model per person) | Needs training on the device for every new user, has only 3 positive samples and no forgeries of that person. It breaks the "no retraining" rule. Rejected. |
| **Closed-set classification** (softmax over known writers) | Cannot handle new people at test time. **Partially kept:** a softmax over *training* writers can be an auxiliary loss for learning features (as in SigNet by Hafemann et al.). At test time we still only use the embedding. Decided in Phase 3 on validation. |
| **Pair classifier** (network takes both images, outputs same/different) | Must run once per reference for every check and cannot cache references as embeddings. It conflicts with "store embeddings". Rejected as the main model. |
| **Classical features** (HOG / LBP + distance or SVM on difference vectors) | Easy to understand and fast, but usually weaker on skilled forgeries and photo noise. **Kept as the Phase 2 baseline** the brief requires. |
| **Online (dynamic) verification** (pen trajectory, pressure) | The brief requires images (camera or gallery), so stroke dynamics are not available. Out of scope. |
| **Reading the text (OCR)** | The brief says compare appearance, not letters. OCR also fails on stylized signatures. Rejected. |

### Mobile framework and runtime

**Recommendation: native Android in Kotlin (Jetpack Compose + CameraX) with ONNX Runtime Android and the OpenCV Android SDK.**

- **Training → runtime:** PyTorch → ONNX → ONNX Runtime. Converting PyTorch to TFLite often fails on unsupported operators. The architecture uses only standard ops (conv, BN, ReLU/hard-swish, pooling, linear) so export stays easy.
- **Preprocessing parity:** this is the main reason for OpenCV. The Python pipeline uses `cv2`, and the app calls the *same* OpenCV functions (same version, same parameters) through the Android SDK. That makes the "identical results" check realistic instead of re-implementing every step by hand.
- **Why Kotlin, not a cross-platform framework:** there is only one target device (Android). CameraX gives full camera control for the quality checks, and ONNX Runtime and OpenCV both have first-class Android libraries.

| Alternative | Why rejected |
|---|---|
| Flutter + ONNX Runtime plugin | Cross-platform is not needed. OpenCV in Flutter needs community plugins or native bridges, which makes parity harder. |
| React Native | Same problem as Flutter, plus a JS bridge in the image path. |
| TFLite / LiteRT | Viable, but the PyTorch → TFLite conversion is the riskier step. ONNX keeps one clean export path. |

**Note on "mid-range phone":** the S22 Ultra is a flagship. Timings measured on it will be optimistic. We will also report timings with ONNX Runtime limited to 1 CPU thread (and on a mid-range Android emulator profile) as a closer stand-in for a mid-range phone, and say this clearly in the report.

---

## (b) Datasets

| Dataset | Script | Signers | Genuine / forged per signer | Forgery types | Direct download? | Use |
|---|---|---|---|---|---|---|
| **CEDAR** (Kalera, Srihari, Xu 2004) | English | 55 | 24 / 24 | Skilled | **Yes**, on Kaggle (`ishanikathuria/handwritten-signature-datasets`, license "Other") | ✅ |
| **BHSig260** (Pal et al. 2016) | Bengali (100), Hindi (160) | 260 | 24 / 30 | Skilled | **Yes**, same Kaggle dataset (4.17 GB together with CEDAR) | ✅ |
| **UTSig** (Soleimani et al. 2016) | Persian (Arabic-based) | 115 | 27 genuine, 3 opposite-hand, 42 skilled forgeries by 6 forgers | Skilled, opposite-hand | Described by the authors as public; a listing exists on OpenML. Exact download source to confirm in Phase 2 **[verify]** | ✅ if download works |
| **GPDS Synthetic** (Ferrer et al.) | Latin-like (synthetic) | 4,000 | 24 / 30 | Simulated skilled | No, license request form | ❌ (no requests) |
| **MCYT-75** (Ortega-Garcia et al. 2003) | Latin (Spanish) | 75 | 15 / 15 | Skilled | No, signed license | ❌ (no requests) |
| **Own collection** | Arabic + English | 10–20 | 3 refs + ~5 test genuine; forgeries by volunteers | Random + skilled (practiced) | Collected by us, with written consent | ✅ test only |

Gap: **no public dataset has native Arabic signatures**. UTSig (Persian) is the closest script. Our own phone-photo collection is the only true Arabic test data, so it is required, not optional.

Second gap after dropping GPDS and MCYT: **CEDAR is the only Latin-script public set.** We cannot both train on English and hold out a public English set. The recommended split below trains on part of CEDAR and uses a whole *script* (Bengali) as the cross-dataset test.

### Recommended split (all splits by person, never by image)

| Role | Data | Why |
|---|---|---|
| **Train** | ~70% of persons from BHSig260-Hindi, UTSig and CEDAR | Writer diversity, skilled forgeries as hard negatives, and all three stroke styles we care about (Arabic-like, Latin, Indic). |
| **Validation** | ~15% of persons from each of those three | Threshold, calibration and model selection only. |
| **Test (in-domain)** | ~15% of persons from each of those three | Used **once** for final numbers. |
| **Cross-dataset (held out)** | **BHSig260-Bengali, all 100 persons** | Never trained on. A different dataset subset and a different script. |
| **Real phone photos** | Own collection (Arabic + English) | The real target condition. The most important result for the app. |

Alternative split (rejected as default): hold out all of CEDAR as the cross-dataset test. That gives a "cleaner" cross-dataset result, but then the model never sees a Latin signature in training, and English in the app would rest only on generalization. Can be run as an extra experiment in Phase 3.

Honest limitation for the report: Bengali and Hindi come from the same collection (same scanner, same protocol), so the Bengali hold-out is a weaker cross-dataset test than a fully independent dataset.

Split lists are generated once with a fixed seed, saved as JSON in `splits/`, and checked by an automated test that asserts zero person overlap.

Fallback if UTSig cannot be downloaded: train on BHSig260-Hindi + CEDAR, keep Bengali held out, and rely more heavily on our own Arabic collection. This is reported as a limitation.

---

## (c) Proposed folder structure

```
signature-verification/
├── CLAUDE.md
├── README.md                 # exact reproduce commands
├── requirements.txt
├── configs/                  # YAML configs (baseline, siamese, ...)
├── docs/                     # brief, phase plans, report drafts
├── splits/                   # person-level split JSONs (committed)
├── data/                     # dataset loaders, preprocessing, augmentation
│   ├── datasets.py
│   ├── preprocess.py         # deterministic; mirrored in the app
│   ├── augment.py            # phone-photo simulation (train only)
│   └── make_splits.py
├── models/                   # baseline (HOG/LBP) + embedding CNN
├── training/                 # train loop, losses, checkpoint/resume
├── evaluation/               # 3-reference protocol, EER, FAR/FRR, plots
├── export/                   # ONNX export + parity fixtures
├── tests/                    # leakage test, preprocessing tests, smoke tests
├── kaggle/                   # thin notebook + kernel-metadata.json
├── app/                      # Android app, Kotlin (Phase 4)
└── report/                   # report sources, figures, slides
```

Datasets and checkpoints are **not** committed. Their paths come from `DATA_ROOT` / `OUTPUT_DIR` (Kaggle: `/kaggle/input/...`, `/kaggle/working`).

---

## (d) Timeline (personal target, solo)

No external deadline. About 10 weeks as a working target, adjusted as we go.

| Week | Phase | Output |
|---|---|---|
| 1 | 1 | This plan approved, datasets added on Kaggle, consent form and collection sheet drafted |
| 2–3 | 2 | Preprocessing, splits + leakage test, HOG/LBP baseline with EER, augmentation; start own data collection |
| 4–6 | 3 | Embedding CNN on Kaggle, aggregation and threshold on validation, single test run, failure analysis |
| 7–8 | 4 | App: profiles, enroll, verify, quality checks, disclaimer; ONNX integration; parity check; on-device timing |
| 9–10 | 5 | Phone-photo results, report (10–15 pages), slides, demo script, buffer |

Critical path: **own data collection** (needs 10–20 people and consent). It starts in week 1 so the photos are ready by Phase 3.

---

## (e) Key papers to cite

**Surveys**
- L. G. Hafemann, R. Sabourin, L. S. Oliveira. "Offline handwritten signature verification — Literature review." IPTA 2017.
- M. Diaz, M. A. Ferrer, D. Impedovo, M. I. Malik, G. Pirlo, R. Plamondon. "A perspective analysis of handwritten signature technology." ACM Computing Surveys, 2019.

**Writer-independent / deep signature verification**
- L. G. Hafemann, R. Sabourin, L. S. Oliveira. "Learning features for offline handwritten signature verification using deep convolutional neural networks." Pattern Recognition, 2017 (SigNet).
- S. Dey et al. "SigNet: Convolutional Siamese network for writer independent offline signature verification." arXiv:1707.02131, 2017.
- J.-P. Rivard, E. Granger, R. Sabourin. "Multi-feature extraction and selection in writer-independent off-line signature verification." IJDAR, 2013.

**Metric learning**
- J. Bromley et al. "Signature verification using a 'Siamese' time delay neural network." NeurIPS 1993.
- R. Hadsell, S. Chopra, Y. LeCun. "Dimensionality reduction by learning an invariant mapping." CVPR 2006 (contrastive loss).
- F. Schroff, D. Kalenichenko, J. Philbin. "FaceNet: A unified embedding for face recognition and clustering." CVPR 2015 (triplet loss).

**Efficient models**
- M. Sandler et al. "MobileNetV2: Inverted residuals and linear bottlenecks." CVPR 2018.
- A. Howard et al. "Searching for MobileNetV3." ICCV 2019.

**Datasets** (cite the ones we actually use)
- M. A. Ferrer, M. Diaz-Cabrera, A. Morales. "Static signature synthesis: A neuromotor inspired approach for biometrics." IEEE TPAMI, 2015 (GPDS Synthetic).
- M. K. Kalera, S. Srihari, A. Xu. "Offline signature verification and identification using distance statistics." IJPRAI, 2004 (CEDAR).
- A. Soleimani, K. Fouladi, B. N. Araabi. "UTSig: A Persian offline signature dataset." IET Biometrics, 2016.
- S. Pal et al. "Performance of an off-line signature verification method based on texture features on a large Indic-script signature dataset." DAS 2016 (BHSig260).
- J. Ortega-Garcia et al. "MCYT baseline corpus: a bimodal biometric database." IEE Proc. Vision, Image and Signal Processing, 2003; J. Fierrez-Aguilar et al. "An off-line signature verification system based on fusion of local and global information." BioAW 2004 (MCYT-75 offline).

**Runtime**
- ONNX Runtime Mobile documentation (onnxruntime.ai).

All citation details are checked against Google Scholar before going into the report **[verify]**.
