# CSE713: Zero-Shot External Multi-Object Tracking 2017 (`MOT17`) Generalizability Validation

> **Key Abbreviations:** **AssA** = Association Accuracy; **CCTV** = Closed-Circuit Television; **CI** = Confidence Interval; **FPS** = Frames Per Second; **GT** = Ground Truth; **HMM** = Hidden Markov Model; **HOTA** = Higher Order Tracking Accuracy; **IDF1** = Identification F1-Score; **IDSW** = Identity Switch; **MOTA** = Multiple Object Tracking Accuracy; **PCFG** = Probabilistic Context-Free Grammar; **SDP** = Scale-Dependent Pooling Detector.

- **External Unseen Dataset:** Official Multi-Object Tracking 2017 (`MOT17`) Benchmark (`7` public sequences: `MOT17-02-SDP`, `04`, `05`, `09`, `10`, `11`, `13`; `39,539` evaluated pedestrian Ground Truth (`GT`) boxes at ~10 Frames Per Second (`FPS`)).
- **Zero-Shot Protocol:** Loaded `models/pcfg/dhaka_visual_only_pcfg.json` trained **exclusively** on 4 Dhaka Bangladesh vehicle Closed-Circuit Television (`CCTV`) cameras — **zero retraining, zero rule editing, and zero threshold tuning on `MOT17`**.
- **Same-Class Multi-Impersonation Stress Test:** All MOT17 targets share a single object class (`pedestrian`), directly testing cross-domain generalization under dense same-class occlusion.
- **Headline Zero-Shot Result:** Dhaka-trained PCFG reduced total ID switches from **`1,641` -> `1,471` (`-10.4%`)**, lifting mean `IDF1` (`55.00% -> 59.56%`) and `HOTA` (`48.53% -> 50.65%`) on unseen non-Dhaka footage.

## 1. Overall External MOT17 Summary (Mean Across 7 Unseen Sequences + 95% CI)
| Method | HOTA (%) | HOTA 95% CI | AssA (%) | IDF1 (%) | IDF1 95% CI | MOTA (%) | Total IDSW | Total Stitches | Mean Runtime (ms) |
| --- | ---: | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| Raw Base Tracker (Unstitched) | 48.53 | [40.80, 56.27] | 41.48 | 55.00 | [45.54, 64.46] | 60.87 | 1,641 | 0 | 0.00 |
| Kalman Extrapolation | 45.03 | [37.74, 52.32] | 35.98 | 50.73 | [42.69, 58.77] | 61.48 | 1,456 | 946 | 168.93 |
| 1st-Order Markov | 48.01 | [40.80, 55.22] | 40.60 | 55.84 | [47.77, 63.91] | 61.59 | 1,431 | 867 | 516.47 |
| Trigram (N-Gram) | 48.38 | [41.08, 55.68] | 41.17 | 56.18 | [47.72, 64.64] | 61.56 | 1,441 | 823 | 521.71 |
| 3-State HMM (Viterbi) | 47.52 | [40.91, 54.13] | 39.70 | 54.84 | [47.62, 62.07] | 61.56 | 1,442 | 908 | 616.20 |
| Dhaka PCFG (Ours, Zero-Shot) | 50.65 | [42.34, 58.96] | 45.08 | 59.56 | [48.97, 70.15] | 61.44 | 1,471 | 431 | 1,920.88 |

## 2. Paired Significance Tests (Zero-Shot Dhaka PCFG vs. Baselines, n = 7 Sequences)
| Comparison | Delta HOTA | HOTA p (t-test) | Delta IDF1 | IDF1 p (t-test) | IDSW Reduced / Seq | IDSW p (t-test) | IDSW p (Wilcoxon) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dhaka PCFG (Ours, Zero-Shot) vs. Raw Base Tracker (Unstitched) | +2.116 | 0.00178 | +4.561 | 0.00131 | +24.29 | 0.00108 | 0.01562 |
| Dhaka PCFG (Ours, Zero-Shot) vs. Kalman Extrapolation | +5.617 | 0.02164 | +8.831 | 0.04459 | -2.14 | 0.17795 | 0.25000 |
| Dhaka PCFG (Ours, Zero-Shot) vs. 1st-Order Markov | +2.640 | 0.05510 | +3.721 | 0.19235 | -5.71 | 0.00466 | 0.01562 |
| Dhaka PCFG (Ours, Zero-Shot) vs. Trigram (N-Gram) | +2.270 | 0.06595 | +3.383 | 0.21473 | -4.29 | 0.00257 | 0.01562 |
| Dhaka PCFG (Ours, Zero-Shot) vs. 3-State HMM (Viterbi) | +3.127 | 0.02945 | +4.719 | 0.10910 | -4.14 | 0.04894 | 0.06250 |

## 3. Per-Sequence Breakdown (Zero-Shot Dhaka PCFG vs. Raw Base Tracker)
| Sequence | Method | Eff FPS | GT Boxes | HOTA (%) | AssA (%) | IDF1 (%) | MOTA (%) | IDSW | Stitches |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MOT17-02-SDP | Raw Base Tracker (Unstitched) | 10.0 | 4,375 | 37.32 | 31.91 | 44.03 | 37.37 | 189 | 0 |
| MOT17-02-SDP | Dhaka PCFG (Ours, Zero-Shot) | 10.0 | 4,375 | 39.08 | 34.97 | 46.55 | 38.13 | 156 | 109 |
| MOT17-04-SDP | Raw Base Tracker (Unstitched) | 10.0 | 15,766 | 57.11 | 51.39 | 65.59 | 73.30 | 185 | 0 |
| MOT17-04-SDP | Dhaka PCFG (Ours, Zero-Shot) | 10.0 | 15,766 | 60.03 | 56.77 | 71.41 | 73.50 | 153 | 59 |
| MOT17-05-SDP | Raw Base Tracker (Unstitched) | 14.0 | 5,526 | 55.66 | 50.50 | 65.81 | 68.28 | 137 | 0 |
| MOT17-05-SDP | Dhaka PCFG (Ours, Zero-Shot) | 14.0 | 5,526 | 58.68 | 56.17 | 70.58 | 68.86 | 105 | 85 |
| MOT17-09-SDP | Raw Base Tracker (Unstitched) | 10.0 | 1,441 | 53.31 | 43.31 | 60.97 | 72.24 | 42 | 0 |
| MOT17-09-SDP | Dhaka PCFG (Ours, Zero-Shot) | 10.0 | 1,441 | 56.19 | 48.10 | 67.12 | 73.07 | 30 | 23 |
| MOT17-10-SDP | Raw Base Tracker (Unstitched) | 10.0 | 3,876 | 39.23 | 25.56 | 41.59 | 61.09 | 495 | 0 |
| MOT17-10-SDP | Dhaka PCFG (Ours, Zero-Shot) | 10.0 | 3,876 | 41.58 | 28.66 | 47.30 | 62.00 | 460 | 76 |
| MOT17-11-SDP | Raw Base Tracker (Unstitched) | 10.0 | 2,784 | 54.06 | 44.26 | 58.94 | 72.38 | 132 | 0 |
| MOT17-11-SDP | Dhaka PCFG (Ours, Zero-Shot) | 10.0 | 2,784 | 55.90 | 47.34 | 65.19 | 72.81 | 120 | 32 |
| MOT17-13-SDP | Raw Base Tracker (Unstitched) | 12.5 | 5,771 | 43.05 | 43.46 | 48.07 | 41.45 | 461 | 0 |
| MOT17-13-SDP | Dhaka PCFG (Ours, Zero-Shot) | 12.5 | 5,771 | 43.09 | 43.54 | 48.78 | 41.69 | 447 | 47 |
