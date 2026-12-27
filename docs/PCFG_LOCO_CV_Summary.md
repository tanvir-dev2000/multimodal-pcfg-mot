# CSE713: 4-Fold Leave-One-Camera-Out Cross-Validation (LOCO-CV) — Multimodal Probabilistic Context-Free Grammar (PCFG) Tracking Benchmark

> **Key Abbreviations:** **AssA** = Association Accuracy; **CCTV** = Closed-Circuit Television; **CI** = Confidence Interval; **CKY** = Cocke–Kasami–Younger (Viterbi Parser); **CNF** = Chomsky Normal Form; **DMP** = Dhaka Metropolitan Police; **GT** = Ground Truth; **HMM** = Hidden Markov Model; **HOTA** = Higher Order Tracking Accuracy; **IDF1** = Identification F1-Score; **IDSW** = Identity Switch; **LLR** = Log-Likelihood Ratio; **MLE** = Maximum Likelihood Estimation (Laplace-Smoothed); **MOT 1.1** = Multi-Object Tracking Format 1.1; **TP / FP** = True Positive / False Positive.

- **Ground Truth (GT):** Human-verified Dhaka Metropolitan Police (DMP) Closed-Circuit Television (CCTV) Multi-Object Tracking (`MOT 1.1`) (`6` sequences across `4` cameras: `ch091`, `ch092`, `ch093` center pole, `ch095` yellow-box junction; `9,870` boxes, `107` manually verified occlusion pairs = `33` true re-identifications + `74` rejected pairs).
- **Protocol:** Strict 4-Fold Leave-One-Camera-Out Cross-Validation (`LOCO-CV`). All Laplace-smoothed Maximum Likelihood Estimation (`MLE`) grammar probabilities and Log-Likelihood Ratio (`LLR`) operating thresholds for every baseline and `PCFG` variant are fit solely on the 3 training cameras and evaluated on the unseen held-out camera.

## 1. Overall 4-Fold LOCO-CV Comparison (Mean Across 6 Held-Out Sequences + 95% CI)
| Method | HOTA_Mean | HOTA_CI95 | AssA_Mean | IDF1_Mean | IDF1_CI95 | Total_IDSW | Total_SameCls_IDSW | Stitch_TP | Stitch_FP | Stitch_F1 | Runtime_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Raw ByteTrack (Unstitched) | 96.42 | [91.83, 101.01] | 93.12 | 94.68 | [87.70, 101.67] | 32 | 17 | 0 | 0 | 0.0 | 0.1 |
| Kalman Extrapolation | 96.43 | [92.72, 100.15] | 93.1 | 94.88 | [89.29, 100.46] | 16 | 8 | 17 | 30 | 39.1 | 7.6 |
| 1st-Order Markov | 96.59 | [92.58, 100.61] | 93.42 | 94.8 | [88.50, 101.10] | 21 | 9 | 12 | 6 | 43.6 | 30.21 |
| Trigram (N-Gram) | 96.56 | [92.66, 100.46] | 93.36 | 94.77 | [88.62, 100.93] | 20 | 10 | 15 | 14 | 45.5 | 33.06 |
| 3-State HMM (Viterbi) | 96.56 | [92.65, 100.47] | 93.35 | 94.8 | [88.62, 100.98] | 21 | 10 | 13 | 10 | 41.9 | 46.12 |
| Multimodal PCFG (Prior Unfitted) | 95.46 | [91.51, 99.41] | 91.25 | 93.91 | [88.50, 99.31] | 20 | 11 | 15 | 56 | 27.0 | 135.44 |
| Visual-Only PCFG (LOCO-CV MLE) | 96.15 | [91.96, 100.33] | 92.57 | 94.68 | [88.86, 100.50] | 18 | 10 | 17 | 22 | 43.6 | 119.01 |
| Multimodal PCFG (LOCO-CV MLE, Ours) | 96.28 | [92.20, 100.36] | 92.82 | 94.97 | [89.48, 100.46] | 17 | 9 | 18 | 19 | 47.4 | 119.83 |

## 2. Paired Statistical Significance Tests (Ours vs. Baselines, Two-Sided Paired t-Test)
| Comparison | Delta_HOTA | HOTA_p | Delta_IDF1 | IDF1_p | IDSW_Reduced_PerSeq | IDSW_p |
| --- | --- | --- | --- | --- | --- | --- |
| Multimodal PCFG (Ours) vs. Raw ByteTrack (Unstitched) | -0.138 | 0.73901 | 0.288 | 0.721 | 2.5 | 0.08124 |
| Multimodal PCFG (Ours) vs. Kalman Extrapolation | -0.153 | 0.6845 | 0.093 | 0.72696 | -0.167 | 0.74115 |
| Multimodal PCFG (Ours) vs. 1st-Order Markov | -0.315 | 0.56716 | 0.168 | 0.82044 | 0.667 | 0.39388 |
| Multimodal PCFG (Ours) vs. Trigram (N-Gram) | -0.283 | 0.65393 | 0.195 | 0.80759 | 0.5 | 0.51767 |
| Multimodal PCFG (Ours) vs. 3-State HMM (Viterbi) | -0.28 | 0.65639 | 0.17 | 0.83137 | 0.667 | 0.36322 |
| Multimodal PCFG (Ours) vs. Multimodal PCFG (Prior Unfitted) | 0.818 | 0.06299 | 1.062 | 0.06606 | 0.5 | 0.29556 |
| Multimodal PCFG (Ours) vs. Visual-Only PCFG (LOCO-CV MLE) | 0.133 | 0.10233 | 0.292 | 0.25417 | 0.167 | 0.61088 |

## 3. Per-Camera Fold Breakdown (Ours vs. Raw ByteTrack)
| Camera | Sequence | Method | HOTA | AssA | IDF1 | IDSW | SameClass_IDSW | Stitch_TP | Stitch_FP | Stitch_F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ch091 | ch091_win1_21s | Raw ByteTrack (Unstitched) | 99.8 | 99.59 | 99.64 | 1 | 0 | 0 | 0 | 0.0 |
| ch091 | ch091_win1_21s | Multimodal PCFG (LOCO-CV MLE, Ours) | 99.8 | 99.59 | 99.64 | 1 | 0 | 0 | 0 | 0.0 |
| ch092 | ch092_win2_0s | Raw ByteTrack (Unstitched) | 99.36 | 98.73 | 99.29 | 3 | 3 | 0 | 0 | 0.0 |
| ch092 | ch092_win2_0s | Multimodal PCFG (LOCO-CV MLE, Ours) | 97.93 | 95.89 | 97.1 | 3 | 3 | 0 | 1 | 0.0 |
| ch092 | ch092_win3_11s | Raw ByteTrack (Unstitched) | 99.6 | 99.2 | 99.37 | 5 | 4 | 0 | 0 | 0.0 |
| ch092 | ch092_win3_11s | Multimodal PCFG (LOCO-CV MLE, Ours) | 99.58 | 99.15 | 99.43 | 1 | 0 | 4 | 5 | 53.33 |
| ch093 | ch093_win4_361s | Raw ByteTrack (Unstitched) | 92.75 | 86.02 | 89.41 | 11 | 3 | 0 | 0 | 0.0 |
| ch093 | ch093_win4_361s | Multimodal PCFG (LOCO-CV MLE, Ours) | 92.03 | 84.69 | 89.65 | 5 | 1 | 8 | 8 | 50.0 |
| ch093 | ch093_win5_666s | Raw ByteTrack (Unstitched) | 89.33 | 79.8 | 83.65 | 10 | 5 | 0 | 0 | 0.0 |
| ch093 | ch093_win5_666s | Multimodal PCFG (LOCO-CV MLE, Ours) | 90.8 | 82.44 | 87.27 | 5 | 3 | 6 | 4 | 54.55 |
| ch095 | part_1 | Raw ByteTrack (Unstitched) | 97.67 | 95.39 | 96.73 | 2 | 2 | 0 | 0 | 0.0 |
| ch095 | part_1 | Multimodal PCFG (LOCO-CV MLE, Ours) | 97.54 | 95.14 | 96.73 | 2 | 2 | 0 | 1 | 0.0 |
