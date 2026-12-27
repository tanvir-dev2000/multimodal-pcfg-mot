# CSE713 You Only Look Once (YOLO) Training & Validation Summary (NVIDIA RTX 3070)

> **Key Abbreviations:** **AP50 / mAP@50** = (Mean) Average Precision at 0.50 Intersection over Union (IoU); **mAP@50:95** = Mean Average Precision averaged across IoU thresholds from 0.50 to 0.95; **CCTV** = Closed-Circuit Television; **CI** = Confidence Interval; **CNG** = Compressed Natural Gas Auto-Rickshaw; **CV** = Cross-Validation; **Eigen-CAM** = Principal-Component Class Activation Mapping; **FPS** = Frames Per Second; **HSV** = Hue, Saturation, and Value; **MPV** = Multi-Purpose Vehicle; **XAI** = Explainable Artificial Intelligence.

- **Ultralytics Version:** `8.4.260`
- **Best Checkpoint:** `yolo26s_dhaka_best.pt` (`19.37 MB`)
- **Epochs:** Stage A = `15`, Stage B 5-Fold CV = `15`

## 1. Stage A — Model & Augmentation Benchmark (Fold 0)
| Run                     | Model   |   mAP50 |   mAP50_95 |   Precision |   Recall |     F1 |   Inf_ms |   Total_ms |   FPS |   Model_MB |   Train_Min |
|:------------------------|:--------|--------:|-----------:|------------:|---------:|-------:|---------:|-----------:|------:|-----------:|------------:|
| stageA_yolo26s_default  | yolo26s |  0.7787 |     0.5922 |      0.7812 |   0.7007 | 0.7388 |     2.68 |       3.3  | 302.8 |      19.37 |       25.12 |
| stageA_yolo12s_default  | yolo12s |  0.7706 |     0.5789 |      0.7689 |   0.7049 | 0.7355 |     3.33 |       3.92 | 255   |      18.05 |       30.46 |
| stageA_yolo11s_default  | yolo11s |  0.7663 |     0.576  |      0.7678 |   0.7002 | 0.7324 |     2.43 |       3.04 | 329.3 |      18.27 |       21.47 |
| stageA_yolo26s_cctv_aug | yolo26s |  0.7651 |     0.5644 |      0.7623 |   0.6899 | 0.7243 |     2.45 |       3.05 | 327.4 |      19.37 |       26.78 |

## 2. Stage B — 5-Fold Sequence-Grouped CV (YOLO26s CCTV-Adapted)
| Metric    |     Mean |    Std |   CI95_Low |   CI95_High |
|:----------|---------:|-------:|-----------:|------------:|
| mAP50     |   0.8078 | 0.0243 |     0.7777 |      0.838  |
| mAP50_95  |   0.5828 | 0.0118 |     0.5681 |      0.5975 |
| Precision |   0.7809 | 0.0109 |     0.7674 |      0.7943 |
| Recall    |   0.7482 | 0.0331 |     0.7071 |      0.7893 |
| F1        |   0.764  | 0.0226 |     0.736  |      0.7921 |
| Inf_ms    |   2.456  | 0.0498 |     2.3942 |      2.5178 |
| FPS       | 328.52   | 5.6158 |   321.547  |    335.493  |

## 3. Stage C — Untouched 15% Held-Out Test
| Split                            |   Images |   mAP50 |   mAP50_95 |   Precision |   Recall |     F1 |   Inf_ms |
|:---------------------------------|---------:|--------:|-----------:|------------:|---------:|-------:|---------:|
| Held-Out Test (All 2,601 images) |     2601 |  0.7806 |     0.5606 |      0.7547 |   0.7363 | 0.7454 |     2.38 |

### Weather-Stratified Held-Out Test
| Weather_Subset   |   Test_Images |   mAP50 |   mAP50_95 |   Precision |   Recall |     F1 |
|:-----------------|--------------:|--------:|-----------:|------------:|---------:|-------:|
| Foggy Taton      |            70 |  0.678  |     0.4284 |      0.7437 |   0.5162 | 0.6094 |
| Foggy_Image      |             1 |  1      |     0.7252 |      0.9428 |   1      | 0.9706 |
| numeric          |          2319 |  0.7903 |     0.5694 |      0.7569 |   0.7464 | 0.7516 |
| rainy            |           211 |  0.6004 |     0.4026 |      0.6838 |   0.5153 | 0.5877 |

### Per-Class Held-Out Test Breakdown
|   Class_ID | Class       |   Precision |   Recall |     F1 |   AP50 |   AP50_95 |
|-----------:|:------------|------------:|---------:|-------:|-------:|----------:|
|         11 | PowerTiller |      0.9521 |   0.937  | 0.9445 | 0.9688 |    0.7549 |
|          6 | Leguna      |      0.8995 |   0.8883 | 0.8938 | 0.9257 |    0.7938 |
|          4 | CNG         |      0.8546 |   0.8448 | 0.8497 | 0.9131 |    0.6834 |
|         12 | Rickshaw    |      0.8278 |   0.8257 | 0.8267 | 0.9021 |    0.6741 |
|          3 | Car         |      0.8388 |   0.8078 | 0.823  | 0.8912 |    0.6627 |
|          1 | Bus         |      0.8408 |   0.8258 | 0.8332 | 0.8782 |    0.6479 |
|          5 | Easybike    |      0.8259 |   0.7856 | 0.8052 | 0.8526 |    0.5975 |
|          0 | Bicycle     |      0.8589 |   0.7646 | 0.809  | 0.8479 |    0.5521 |
|         16 | Wheelbarrow |      0.8243 |   0.7375 | 0.7785 | 0.8269 |    0.6018 |
|          7 | Motorbike   |      0.8255 |   0.7279 | 0.7736 | 0.8108 |    0.4332 |
|          2 | Bhotbhoti   |      0.8646 |   0.7538 | 0.8054 | 0.7942 |    0.61   |
|          8 | MPV         |      0.7206 |   0.7092 | 0.7149 | 0.7241 |    0.5735 |
|         15 | Van         |      0.6964 |   0.6192 | 0.6555 | 0.7004 |    0.4273 |
|         13 | ShoppingVan |      0.6382 |   0.564  | 0.5988 | 0.6079 |    0.4308 |
|          9 | Pedestrian  |      0.6162 |   0.5144 | 0.5607 | 0.6058 |    0.3429 |
|         10 | Pickup      |      0.4333 |   0.6428 | 0.5177 | 0.5996 |    0.4517 |
|         14 | Truck       |      0.3132 |   0.5684 | 0.4038 | 0.42   |    0.2927 |
