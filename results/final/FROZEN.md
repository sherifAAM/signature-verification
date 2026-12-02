# Frozen before the final test run

Everything in this folder was chosen on **validation only** and committed **before** the test and cross splits were opened (kaggle/final/final_eval.ipynb, run once).

| Item | Value |
|---|---|
| Model | T1: MobileNetV3-Small, 112×336 input, triplet with forgery negatives + CosFace (configs/cnn_t1.yaml), seed 0, epoch 39 |
| Checkpoint | output of Kaggle kernel `signature-verification-phase3` (version 3), `t1/best.pt`, sha256 `e9751d941b572c8d6f86bc9dd55b26958396f095a34c46289ebfa0fa3ad7450d` |
| ONNX (app) | `t1/export/model.onnx`, fp32, 4.0 MB, sha256 `84a2e16287992bf258ddb1196c672b43a21132102a3e06165e27cb50f42831dc` |
| Decision rule | `norm` aggregation, accept when D ≤ 0.0949 (val skilled-EER threshold), model_decision.json |
| Confidence | Platt calibration on val, calibration.json |
| App config | app_config.json |
| Baseline | HOG+LBP, `min` aggregation, threshold 0.4481 (val skilled-EER threshold, Phase 2 val run), baseline_decision.json |

Val numbers for reference: T1 skilled EER 12.5%, random 2.1%; baseline 26.5% / 7.5%.
