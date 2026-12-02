# Project: Offline Signature Verification on Mobile

The full brief is in @docs/brief.md. It is the source of truth for requirements, evaluation, and deliverables. Re-read it when unsure.

## Goal
Writer-independent signature verification. The user enrolls exactly 3 genuine signatures, then a new signature is compared against them and the app shows a similarity decision with a confidence score. Arabic and English, fully on-device, no network calls, graceful handling of bad input.

## Workflow rules
- Work one phase at a time (Phase 1: planning/literature, 2: data + baseline, 3: model + evaluation, 4: mobile app, 5: report/presentation). Never jump ahead.
- At the start of each phase: state the plan, the design choices, and the alternatives considered with reasons for rejecting them (the brief requires this). Then wait for my confirmation before coding.
- Use plan mode for design decisions. Commit to git after each finished step with a clear message.
- If something is unclear (GPU, deadline, team size, framework), ask me briefly instead of assuming.

## Hard constraints
- Split data BY PERSON (train/val/test, zero overlap). Add an automated test that asserts no person leakage.
- Threshold and model selection on VALIDATION only. The test set is used once, for the final report.
- Preprocessing must be deterministic and give identical results in Python and in the app. Produce a numeric parity check (report max difference).
- Store embeddings, not raw images, in the app. The UI must say the result is a decision aid, not proof of identity.
- Report EER (3-reference protocol, unseen people) separately for skilled and random forgeries, plus FAR/FRR at the app threshold, cross-dataset results, real phone photo results, model size, and inference time.
- Be honest about weak results and failure cases. Never hide them.

## Code standards
- Fixed seeds, requirements.txt, README with exact reproduce commands.
- Separate modules: data/, models/, training/, evaluation/, export/, app/.
- Clean, commented, readable code.

## Project decisions
- Solo project, self-set deadline (no external one).
- Test device: Samsung Galaxy S22 Ultra (Android). App: Kotlin + Jetpack Compose + CameraX, ONNX Runtime Android, OpenCV Android SDK (same OpenCV functions as the Python preprocessing). It is a flagship, so also report 1-thread timings as a mid-range stand-in.
- Datasets: only directly downloadable ones (CEDAR, BHSig260, UTSig). No license requests, so no GPDS or MCYT.
- Own data: 10–20 people, Arabic and English, phone photos, written consent. Test only, never used for training or tuning.

## Training environment: Kaggle
- Training and evaluation run on Kaggle notebooks (GPU), NOT locally. Locally, only write code and run smoke tests on tiny data (CPU).
- All training code lives in the repo as scripts with CLI args (e.g. `python -m training.train --config configs/siamese.yaml`). The Kaggle notebook only clones the repo and calls these scripts.
- Paths come from config/env (`DATA_ROOT`, `OUTPUT_DIR`), never hardcoded. Kaggle layout: datasets in `/kaggle/input/<name>`, outputs in `/kaggle/working`.
- Sessions are time-limited, so training MUST save a checkpoint every epoch, support `--resume`, log metrics to CSV/JSON, and fix all seeds.
- Person-level split lists are generated once, saved as JSON in `splits/`, and reused everywhere.
- The export step (`export/`) produces the ONNX model plus test images with their expected preprocessed tensors, for the parity check in the app.
- No internet during training except to clone the repo and pip install. Datasets are added through Kaggle's "Add Data".

## Current status
Phase: 3 nearly done. Final model T1 frozen (results/final/FROZEN.md); final test/cross run done once (docs/final_results.md): test EER skilled 11.1% / random 3.8% (baseline 22.2 / 6.0), cross 14.1 / 3.3 (baseline 15.0 / 5.1). Left: failure analysis, own phone-photo evaluation.
