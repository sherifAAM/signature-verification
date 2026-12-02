# Final results: test and cross (run once)

The model, rule, threshold and calibration were frozen on validation and committed before this run (`results/final/FROZEN.md`, commit 79ea574). The run (Kaggle kernel `signature-verification-final`, version 1) checked the checkpoint's sha256 and evaluated each split exactly once. Raw files: `results/final/test_run/` (metrics, plots, per-trial scores as .csv.gz).

Protocol: 3 random genuine references per person, 5 draws, writer-independent (no test or cross person was seen in training or tuning). **test** = 49 persons (Hindi 24, CEDAR 8, UTSig 17); **cross** = 100 Bengali persons (BHSig260-B), a script never used in training.

## Main table

| | test EER skilled | test EER random | cross EER skilled | cross EER random |
|---|---|---|---|---|
| Baseline (HOG+LBP, min) | 22.2% | 6.0% | 15.0% | 5.1% |
| **Model T1 (norm)** | **11.1%** | **3.8%** | **14.1%** | **3.3%** |
| T1 on val (for comparison) | 12.5% | 2.1% | – | – |

## At the app threshold (D ≤ 0.0949, frozen on val)

| | FRR | FAR skilled | FAR random | FAR simple | FAR opposite hand |
|---|---|---|---|---|---|
| Model, test | 12.8% | 9.5% | 1.8% | 28.9% | 22.4% |
| Model, cross | 14.9% | 13.4% | 0.5% | – | – |
| Baseline, test (its own threshold) | 19.4% | 27.7% | 0.3% | 20.3% | 18.0% |
| Baseline, cross | 12.6% | 19.1% | 0.8% | – | – |

Confidence score (Platt fitted on val, applied unchanged): ECE 0.013 on test, 0.024 on cross, so the shown percentage stays reliable on unseen people.

## Per dataset (model, test, skilled / random EER)

| Hindi (24) | CEDAR (8) | UTSig, Persian (17) |
|---|---|---|
| 6.5% / 0.9% | 13.1% / 1.0% | **26.3% / 8.6%** (simple forgeries 22.8%) |

## Honest reading

- **On test the model halves the baseline's skilled-forgery error** (11.1% vs. 22.2%), and the test result is close to val (12.5%), so the val-based choices did not overfit badly.
- **On the unseen Bengali script the gain almost disappears for skilled forgeries**: 14.1% vs. 15.0% for the baseline. The model still clearly wins on random forgeries (3.3% vs. 5.1%). So what the model learned about skilled forgeries transfers only partly to a new script; a new script would need its own training data.
- **Persian (UTSig) is the weak spot**: 26.3% skilled and 8.6% random EER, and it is the closest script to Arabic. The phone-photo test with Arabic signatures will show whether this carries over; it has to be expected.
- **Simple forgeries (writer knows only the name) and opposite-hand signatures are accepted often** (29% and 22% at the threshold). The model judges the shape of the signature, not the writer's hand. Simple forgeries are easier for the baseline (20.3%).
- **Errors are concentrated on a few people.** On test, the worst 20% of persons cause 59% of the false accepts of skilled forgeries; 16 of 49 persons have none. The worst persons are all UTSig (up to 90% of their forgeries accepted). Every person has at least one false reject.
- Size and speed: 4.0 MB fp32 ONNX, about 1.8 ms per signature on one CPU thread (Kaggle Xeon, model only); phone timings come in Phase 4.

## Still to do in Phase 3

- Failure analysis: look at the worst false accepts and false rejects (public dataset images only) and group them by cause.
- Phone photos (Arabic and English) from the own data: evaluated locally on the Mac with the frozen ONNX model, after the collection is done.

## Failure analysis

Made with `evaluation/failure_analysis.py` (Kaggle kernel `signature-verification-failures`) from the per-trial scores of the final run; nothing was re-scored. Contact sheets of the 12 worst errors of each kind were inspected by eye. They contain dataset images, so they are **not** in the public repo (`outputs/kaggle_failures/`, regenerate with the kernel); the trial list and statistics are in `results/final/failures/`.

### Causes found

1. **Inconsistent references make the `norm` rule too tolerant (the most important finding).** `norm` subtracts the spread among the 3 references. When one reference is very faint or a different variant of the signature (e.g. utsig_080: two faint grey scans and one bold one; utsig_096: three different shapes), the spread is large, the score D becomes strongly negative and almost anything is accepted, **even other people's signatures** (most of the worst random false accepts on test have such references). This is a weakness of the chosen rule, not only of the model.
2. **Very simple signatures are easy to forge.** Many skilled false accepts are UTSig signatures made of an oval or one long stroke plus a small mark (utsig_015, 078, 014, 038). A careful forgery is almost identical in shape; nothing is left to tell them apart. Test numbers agree: in the third of queries with the smallest crop aspect ratio (compact signatures) FAR skilled is 23.6% vs. 4.6% in the widest third, and in the third with the least ink it is 26.7% vs. 4.4%. (Compact and low-ink queries are mostly UTSig, so this is partly the same effect as the per-dataset result.)
3. **Faint or light ink.** Faint genuine signatures are rejected (utsig_080 genuine 005/006: the strokes are light grey after preprocessing while the references are dark), and faint references lead to cause 1. The preprocessing keeps the grey level of the ink; it does not normalise stroke darkness.
4. **Natural variation of the writer.** A genuine signature that is written smaller, more compact or joined (bhsig_h_002: the two words written as one; utsig_097: a short version) is rejected. Three references do not cover such variants.
5. **A preprocessing failure: scan borders.** bhsig_h_144: a vertical scan-border line on the left is kept as ink, so the crop includes it and the signature becomes small in the model input. Rare in the datasets, but phone photos (paper edges, table edges) can cause the same.
6. **Skilled forgeries that are really good** (cross, Bengali): the worst false accepts look like the genuine ones to a non-expert eye too. Here the model meets its limit; only the stroke thickness sometimes differs.

### What follows for the app (Phase 4), without touching the frozen model

- **Enrollment check:** refuse 3 references that disagree too much with each other (their mean pairwise distance, the quantity `norm` subtracts) and ask for new ones. The limit must be set on **val** data. This addresses cause 1 directly.
- **Input checks:** warn about faint ink (cause 3) and about long straight lines touching the image border (cause 5), using the existing quality signals.
- **UI text:** say that very simple signatures can be imitated easily and that the result is a decision aid.
