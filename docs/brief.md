# Offline Signature Verification on Mobile

## Project Brief

### 1. Overview

Checking whether a handwritten signature matches a person's usual signature is slow and subjective when done by eye. In this project you will design, build, and evaluate a mobile application that does this check automatically, privately, and without an internet connection.

A user enrolls **three reference signatures**. Later, the user presents a **new signature**, and the system decides whether it is **similar** to the enrolled ones or **not**. The system should work with signatures written in **Arabic or English**.

How you solve the problem is up to you. This brief defines the goal, the constraints, and how your work will be judged, not the method.

### 2. Problem Statement

Given three genuine reference signatures of one person and one test signature, decide whether the test signature was likely written by the same person.

Points to think about:

- Nobody signs identically twice, so some variation between genuine signatures is normal.
- A forger may be unskilled (a random signature) or skilled (someone who practiced imitating the signature). Skilled forgeries are much harder to detect.
- The system must work for people it has never seen before. You cannot retrain it for every new user.
- Signatures are compared by their appearance (strokes, shape, layout), not by reading the letters.

### 3. Objectives

By the end of the project you should be able to:

1. Frame signature verification as a machine learning problem and justify your formulation.
2. Prepare and clean real datasets, including a leakage-free train, validation, and test split.
3. Design, train, and evaluate a model of your own choosing.
4. Deploy the model in a working mobile application that runs fully on-device.
5. Report results honestly, including failure cases and limitations.

### 4. Requirements

**Functional**

- Enroll a person using exactly three reference signatures (camera capture or gallery import).
- Verify a new signature against a chosen person and show a clear result.
- Support multiple people (profiles).
- Show the user how confident the result is, not only a yes or no.
- Handle bad input gracefully (blurry photo, empty image, poor lighting).

**Technical**

- All processing happens on the device. No network calls for verification.
- The model runs fast enough for interactive use on a mid-range phone.
- The app works with Arabic and English signatures.
- Any image preprocessing used in training must give the same results inside the app. Show how you checked this.

**Privacy and ethics**

- Do not send signatures off the device.
- Prefer storing derived data (for example, numeric features) over raw images, and justify your choice.
- State clearly in the app that the result is a decision aid, not proof of identity.

### 5. Freedom of Approach

You decide:

- The model type and architecture (classical methods, deep learning, or a combination).
- The preprocessing pipeline.
- How the three references and the test signature are compared, and how the final decision is made.
- The mobile framework and inference runtime.
- The user interface design.

Whatever you choose, document **why** you chose it and what alternatives you considered.

### 6. Data

You may use public datasets, your own collected data, or both. Some options:

| Dataset | Notes |
|---|---|
| GPDS Synthetic | Large, synthetic signatures with simulated forgeries |
| CEDAR | Small, clean scans with genuine and forged signatures |
| UTSig | Persian signatures (Arabic-based script) with skilled forgeries |
| BHSig260 | Bengali and Hindi signatures |
| MCYT-75 | Spanish signatures |

Check each dataset's license and access conditions, and cite the original papers. If you collect your own signatures, get consent from every participant and store the data responsibly.

**Rules for splitting data**

- Split by **person**, not by image. No person may appear in more than one of train, validation, and test.
- Make decisions (model selection, thresholds) using validation data only.
- Use the test data once, for the final report.

### 7. Evaluation

Report at least the following:

- **Equal Error Rate (EER)** on unseen people, using the three-reference protocol that the app uses.
- Results **separately for skilled forgeries and random forgeries**.
- **False accept rate (FAR)** and **false reject rate (FRR)** at the threshold your app uses.
- Results on at least one dataset you did **not** train on, if possible.
- Results on **real phone photos** that you collected, even if there are only a few.
- The model size and the time per verification on a real phone or an emulator.

Explain how you chose the decision threshold and what happens when it is made stricter or more lenient.

### 8. Deliverables

1. **Source code** for data preparation, training, evaluation, and the mobile app, with instructions to reproduce your results.
2. **A working mobile app** (an installable build or a recorded demo).
3. **A written report** (suggested length 10 to 15 pages) covering the problem, related work, data, method, experiments, results, limitations, and ethics.
4. **A short presentation and live demo.**

### 9. Suggested Timeline

| Phase | Focus |
|---|---|
| 1 | Literature review, dataset selection, project plan |
| 2 | Data preparation and baseline method |
| 3 | Model development and evaluation |
| 4 | Mobile app development and on-device testing |
| 5 | Final evaluation, report, presentation |

### 10. Assessment Criteria

| Area | What is looked at |
|---|---|
| Problem understanding | Clear framing, awareness of skilled forgeries and user variation |
| Data handling | Sound splits, no leakage, documented preprocessing |
| Method | Justified choices, comparison with at least one alternative or baseline |
| Evaluation | Appropriate metrics, honest reporting, failure analysis |
| Application | Works offline, usable, handles errors, matches the model's preprocessing |
| Engineering | Reproducible, readable, well-structured code |
| Communication | Report, presentation, and demo |

### 11. Limitations to Discuss in Your Report

- Public datasets are mostly clean scans, while real users take photos in varied conditions.
- Skilled forgeries can still be accepted by any practical system.
- Accuracy on public benchmarks does not guarantee the same accuracy on a new group of users.
- A stricter threshold rejects more genuine signatures, and a more lenient one accepts more forgeries.

### 12. Suggested Reading

- Surveys on offline handwritten signature verification.
- The papers that introduced the datasets listed above (cite them if you use them).
- Work on metric learning and writer-independent signature verification.
- Documentation of your chosen mobile inference runtime.
