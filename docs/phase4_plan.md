# Phase 4: Mobile App (Android)

Status: approved.

Goal: a working, fully offline Android app on the Samsung Galaxy S22 Ultra that enrolls a person with exactly 3 signatures, verifies a new one with the frozen model T1, shows a decision with a confidence score, handles bad input, and proves that its preprocessing matches Python. The model, rule, threshold and calibration are frozen (`results/final/`) and are **not** changed here.

---

## 1. Fixed by CLAUDE.md (no alternatives discussed)

Kotlin + Jetpack Compose + CameraX, ONNX Runtime Android, OpenCV Android SDK 4.10.0 (the same version as the Python preprocessing). Test device S22 Ultra; 1-thread timings reported as a mid-range stand-in.

---

## 2. Toolchain (one-time setup on the Mac)

Nothing for Android is installed yet (no Java, no Android SDK, no adb). 42 GB disk free.

**Recommended:** I install with Homebrew a JDK 17 (`openjdk@17`) and the Android command-line tools (`android-commandlinetools`), then the SDK packages (platform 35, build-tools, platform-tools for adb). About 3–4 GB. The app is built with the Gradle wrapper from the terminal and installed with `adb install` over USB.

| Alternative | Decision |
|---|---|
| Android Studio (about 10 GB with SDK and emulator) | Optional for you, if you want to open the project in an IDE. Not needed for building, and it needs a GUI installer I cannot drive well. |
| Emulator instead of the phone | Rejected as the main target: the brief wants times on a real phone, and the emulator camera is fake. |

**What you do once:** on the phone, enable Developer options and USB debugging, connect it by USB, and accept the "Allow USB debugging" prompt.

---

## 3. App structure (`app/`, one Gradle module)

| Package | Content |
|---|---|
| `preprocess/` | Kotlin port of `data/preprocess.py`, step by step with the **same OpenCV calls** (resize INTER_AREA, morphological close with BORDER_REPLICATE, divide, Otsu threshold, connected components, bounding box with round-half-up, aspect-preserving resize, zero padding) and the same numbers from `app_config.json`. Also the quality signals (blur, brightness, ink ratio). |
| `model/` | ONNX Runtime session (fp32 `model.onnx`, 4.0 MB, sha256 checked against `FROZEN.md` at build time), embedding, cosine distance, `norm` aggregation, threshold, Platt confidence. All numbers read from `app_config.json` in the assets, never typed into the code. |
| `data/` | Profiles in a small Room database in app-private storage: name, 3 embeddings (128 floats each), the reference spread, creation date. **No images are stored.** |
| `ui/` | Compose screens (below), English and Arabic strings, right-to-left layout for Arabic. |
| `diagnostics/` | A hidden screen that runs the parity check and the timing benchmark on the phone and shows/exports the numbers for the report. |

**No `INTERNET` permission in the manifest**, so the app cannot send anything off the device; `allowBackup=false`, so profiles are not copied to cloud backups.

---

## 4. Screens and flow

1. **Profiles:** list of people, add, delete (with confirmation). A short line on every screen: "Decision aid, not proof of identity."
2. **Enroll:** 3 signatures, each by camera (CameraX) or gallery (Android Photo Picker, no storage permission needed). After each photo: a crop box the user can adjust, then the quality check, then a preview of the processed signature. After the 3rd: the consistency check (section 5). Only then the profile is saved.
3. **Verify:** choose a profile, take or pick a photo, crop, quality check, then the result: **"Similar" / "Not similar"**, the confidence ("82% likely the same writer" from the frozen calibration), and a preview of the processed query (the references cannot be shown, because they are not stored as images).
4. **About:** what the app does, the measured error rates from the final run (FAR/FRR at the threshold), that very simple signatures are easy to imitate, privacy statement.

**Crop box before processing.** The failure analysis showed that a straight line at the border (scan edge; on a phone: paper or table edge) is taken as ink and ruins the crop. Phone photos will have this often, so the user frames the signature with a crop box (default: the centre 80%).

| Alternative | Decision |
|---|---|
| Automatic paper/document detection | Rejected: a new, untested step that Python does not have, so parity and the evaluation would not cover it. |
| No crop, rely on preprocessing | Rejected: failure cause 5 would hit many phone photos. |

---

## 5. Input checks (from the failure analysis)

| Check | Signal | What the user sees |
|---|---|---|
| Empty image | no ink found (`EmptySignatureError`) or ink ratio very low | "No signature found." |
| Blurry | variance of the Laplacian below a limit | "Photo is blurry, hold still." |
| Too dark | mean brightness below a limit | "Too dark, use more light." |
| Faint ink | low contrast of the ink pixels after lighting correction | "Ink is too faint." |
| Line at the border | ink touching the crop border along a long straight run | "Something touches the edge, adjust the crop." |
| **Enrollment consistency** | mean pairwise distance of the 3 references (the spread that `norm` subtracts) above a limit | "These 3 signatures differ too much. Please sign again." |

**How the limits are set (no test data, no own photos):**
- Image checks: on **val** images plus synthetic bad versions of them (Gaussian blur, darkening, contrast reduction, an added border line), chosen so that almost all clean val images pass (e.g. 99%) and most degraded ones fail. A small script `evaluation/quality_limits.py`, run on Kaggle, writes the limits into the app config.
- Consistency: the 99th percentile of the reference spread of genuine 3-reference sets on **val**, plus its effect on val EER (how many enrollments would be refused, and how FAR changes when they are). Run on Kaggle with the frozen T1.
- The "bad input" phone photos from the own data later show whether the limits work in practice (reported, not tuned on).

This adds to the frozen decision, but it does not change the model, rule, threshold or calibration: it only refuses input. The report states it.

---

## 6. Parity check (Python vs. app)

- **Fixtures:** the export already produced `parity/` (synthetic PNGs, the expected preprocessed tensors and embeddings as float32 .bin). I re-export them with the frozen T1 and the 112×336 config into the app's test assets.
- **Instrumented test on the phone** (`./gradlew connectedAndroidTest`): for each fixture, Kotlin preprocessing → compare with the Python tensor (max absolute difference, and number of pixels that differ), ONNX on the phone → compare with the Python embedding, and compare the final decision and confidence.
- **Pass criteria:** preprocessed tensors identical or max difference ≤ 1/255 on a few pixels (1 grey level, from interpolation rounding), embedding max difference ≤ 1e-4, identical decisions. Any difference is reported exactly, not rounded away.
- Also run in the diagnostics screen, so the report can show a screenshot from the real phone.
- **Real photos:** a parity check on a few public dataset images too (Python computes the expected tensors on Kaggle; dataset images are not committed, they are pushed to the phone only for the test and deleted after).
- JPEG decoding and EXIF rotation happen before preprocessing; the app applies EXIF rotation, then converts to grey with the same formula as `cv2.cvtColor`. Decoding itself can differ slightly between Android and OpenCV for JPEGs; the parity check uses PNGs for the exact comparison and reports the JPEG difference separately.

---

## 7. Measurements for the report

On the S22 Ultra, in the diagnostics screen: median and 90th percentile over 50 runs of (a) preprocessing, (b) inference, (c) the full verification, with 4 threads and with **1 thread** (mid-range stand-in). APK size and model size. Results go into `docs/phase4_results.md`.

---

## 8. Tests and quality

- JVM unit tests: distance, `norm` aggregation, threshold rule and Platt confidence against values computed in Python (same numbers to 1e-6).
- Instrumented parity test (above).
- Python test: the app's `app_config.json` and `model.onnx` hash equal the frozen ones in `results/final/`.
- README: exact build and install commands.

---

## 9. Order of work (one commit per step)

1. Toolchain install, empty Compose project that builds and runs on the phone.
2. Preprocessing port + parity test on the phone (the riskiest part first).
3. ONNX inference + decision + confidence, unit tests, embedding parity.
4. Storage, profiles, enrollment and verification screens, camera, gallery, crop box.
5. Quality limits and enrollment consistency limit (Kaggle, val only), then the input checks in the app.
6. Arabic UI, About screen, diagnostics, timings on the phone.
7. Demo recording, `docs/phase4_results.md`.

---

## 10. Risks

| Risk | Plan |
|---|---|
| OpenCV Java API behaves slightly differently from Python (e.g. rounding in resize, Otsu on edge cases) | Port step by step and compare each intermediate step on the fixtures, not only the final tensor. |
| Phone photos differ a lot from scans (shadows, perspective, pen colour) | Lighting correction already handles shadows; the crop box handles edges; the own photos measure the rest honestly. |
| Arabic signatures are weak (UTSig 26% skilled EER) | Shown in the About screen and in the report; not hidden. |
| Disk space (42 GB free) | Command-line SDK only, about 3–4 GB. |
