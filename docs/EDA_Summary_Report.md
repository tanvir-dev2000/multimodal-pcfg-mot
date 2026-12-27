# CSE713 Exploratory Data Analysis (EDA) Summary Report

> **Key Abbreviations:** **BNVD** = Bangladeshi Native Vehicle Dataset (`ODS_New`); **CCTV** = Closed-Circuit Television; **CV** = Cross-Validation; **CVAT** = Computer Vision Annotation Tool; **dBFS** = Decibels Relative to Full Scale; **DMP** = Dhaka Metropolitan Police; **ESC-50** = Environmental Sound Classification 50-Class Dataset; **FPS** = Frames Per Second; **IoU** = Intersection over Union; **JSD** = Jensen–Shannon Divergence; **KS** = Kolmogorov–Smirnov; **pHash** = Perceptual Hash; **PSI** = Population Stability Index; **RMS** = Root Mean Square; **ZCR** = Zero-Crossing Rate.

## 1. Object Detection Dataset (`ODS_New` / BNVD) & Cleaning Audit
- **Total images:** 17,326 | **Corrupt images:** 0
- **Total validated boxes:** 81,542 across 17 classes (imbalance ratio: 10.69x)
- **Pre-cleaning out-of-bounds boxes:** 1,324 across 1,230 files -> **Post-cleaning invalid:** 0
- **Classes.txt hygiene check:** [(10, "'Pickup\\t'")]

### Source / Weather Subsets
| source_group   |   Image_Count |   Min_Index |   Max_Index |   Share (%) |
|:---------------|--------------:|------------:|------------:|------------:|
| numeric        |         14521 |           1 |       14521 |       83.81 |
| rainy          |          1460 |           1 |        2045 |        8.43 |
| Foggy_Image    |           705 |           1 |         705 |        4.07 |
| Foggy Taton    |           640 |           1 |         777 |        3.69 |

## 2. Occlusion & Same-Class ('Multi-Impersonation') Proxy Analysis
- **Images with overlapping boxes (IoU > 0.3):** 431 (2.49%)
- **Total overlapping pairs (IoU > 0.3):** 520
- **Same-class overlapping pairs (IoU > 0.3):** 130 (25.00% of all IoU>0.3 overlaps)

## 3. Anti-Leakage Sequence-Grouped 5-Fold CV + Test Splits
- **pHash scene-cut threshold:** 26 | **Merged leak-free groups:** 6,862
- **Exact pHash overlap (Test vs TrainVal):** 0

| Bucket   |   Images |   Image_Share (%) |   Groups |   Boxes |   Class_PSI_vs_All |   Class_JSD_vs_All |
|:---------|---------:|------------------:|---------:|--------:|-------------------:|-------------------:|
| test     |     2601 |             15.01 |      904 |   12101 |            0.00049 |            9e-05   |
| fold_0   |     2945 |             17    |     1247 |   14637 |            0.0108  |            0.00194 |
| fold_1   |     2945 |             17    |     1174 |   13695 |            0.00067 |            0.00012 |
| fold_2   |     2944 |             16.99 |     1174 |   13706 |            0.00064 |            0.00011 |
| fold_3   |     2946 |             17    |     1181 |   13699 |            0.00063 |            0.00011 |
| fold_4   |     2945 |             17    |     1182 |   13704 |            0.00062 |            0.00011 |

## 4. DMP_Videos Metadata & Candidate CVAT Clips
| Video                        | Channel   |   Size_MB | Resolution   |   FPS |   Total_Frames |   Duration_Sec |   Duration_Min | Codec   |   Mean_Brightness |   Mean_Motion_Energy |   Median_BG_Stability_Corr |
|:-----------------------------|:----------|----------:|:-------------|------:|---------------:|---------------:|---------------:|:--------|------------------:|---------------------:|---------------------------:|
| ch091_20250901163218.mp4     | ch091     |     16.66 | 1920x1080    | 25.05 |           1495 |           59.7 |           0.99 | h264    |            126.26 |                22.05 |                      0.39  |
| ch092_20250901161832.mp4     | ch092     |     13.54 | 1920x1080    | 25.05 |           1499 |           59.8 |           1    | h264    |            136.44 |                11.61 |                      0.776 |
| ch092_20250901162500.mp4     | ch092     |     13.65 | 1920x1080    | 25.05 |           1478 |           59   |           0.98 | h264    |            140.89 |                11.39 |                      0.575 |
| ch093_20250901152012_002.mp4 | ch093     |    543.58 | 1920x1080    | 50    |          40231 |          804.6 |          13.41 | h264    |            123.72 |                20.26 |                      0.585 |
| ch095_20250927171010_011.mp4 | ch095     |    955.81 | 1920x1080    | 25    |         106349 |         4253.8 |          70.9  | h264    |            117.38 |                26.5  |                      0.36  |

### Nominated 25s CVAT Verification Windows
| Video                        | Channel   |   Start_Sec |   End_Sec |   Window_Mean_Motion |   Window_Mean_Brightness | Note                           |
|:-----------------------------|:----------|------------:|----------:|---------------------:|-------------------------:|:-------------------------------|
| ch091_20250901163218.mp4     | ch091     |        21.4 |      46.4 |                23.73 |                   126.05 | Top-1 high-activity 25s window |
| ch092_20250901161832.mp4     | ch092     |         0   |      25   |                12.82 |                   131.77 | Top-1 high-activity 25s window |
| ch092_20250901162500.mp4     | ch092     |        11.4 |      36.5 |                13.59 |                   140.27 | Top-1 high-activity 25s window |
| ch093_20250901152012_002.mp4 | ch093     |       361.3 |     386.3 |                26.47 |                   121.58 | Top-1 high-activity 25s window |
| ch093_20250901152012_002.mp4 | ch093     |       666.8 |     691.8 |                26.23 |                   120.42 | Top-2 high-activity 25s window |
| ch095_20250927171010_011.mp4 | ch095     |        93.9 |     118.9 |                44.43 |                   115.45 | Top-1 high-activity 25s window |
| ch095_20250927171010_011.mp4 | ch095     |      1902.7 |    1927.7 |                42.35 |                   114.51 | Top-2 high-activity 25s window |

## 5. Inter-Dataset Shift (ODS_New vs DMP_Videos)
| Feature           |    PSI |   PSI_CI95_Low |   PSI_CI95_High |    JSD |   JSD_CI95_Low |   JSD_CI95_High |   KS_Stat |   KS_p_value | Shift_Level         |
|:------------------|-------:|---------------:|----------------:|-------:|---------------:|----------------:|----------:|-------------:|:--------------------|
| brightness        | 4.0181 |         3.1774 |          4.2597 | 0.242  |         0.2266 |          0.2676 |    0.4291 |   1.651e-94  | Significant (>0.25) |
| contrast          | 9.62   |         9.4145 |          9.8451 | 0.5958 |         0.5691 |          0.621  |    0.7946 |   0          | Significant (>0.25) |
| saturation        | 8.01   |         7.1448 |          8.9528 | 0.5798 |         0.5524 |          0.6088 |    0.7795 |   0          | Significant (>0.25) |
| r_mean            | 4.1128 |         3.9229 |          5.0107 | 0.254  |         0.2294 |          0.2814 |    0.416  |   1.463e-88  | Significant (>0.25) |
| g_mean            | 3.252  |         3.075  |          4.1275 | 0.236  |         0.2168 |          0.2595 |    0.402  |   1.708e-82  | Significant (>0.25) |
| b_mean            | 5.3639 |         5.1496 |          5.5417 | 0.3264 |         0.3012 |          0.3467 |    0.5032 |   3.093e-132 | Significant (>0.25) |
| sharpness_lap_var | 2.9277 |         2.8258 |          3.1257 | 0.2076 |         0.1907 |          0.2363 |    0.444  |   1.802e-101 | Significant (>0.25) |
| edge_density      | 1.8276 |         1.7128 |          2.7706 | 0.1592 |         0.1444 |          0.1992 |    0.2415 |   2.439e-29  | Significant (>0.25) |

### Shift by DMP Channel
| DMP_Channel   |   Sampled_Frames |   Mean_PSI_vs_ODS | Max_PSI_Feature   |   Mean_JSD_vs_ODS |
|:--------------|-----------------:|------------------:|:------------------|------------------:|
| ch091         |               60 |            7.0575 | saturation        |            0.4268 |
| ch092         |              120 |            8.3642 | saturation        |            0.5132 |
| ch093         |              201 |            7.781  | saturation        |            0.5156 |
| ch095         |              200 |            7.1013 | contrast          |            0.4661 |

## 6. Audio Modality Audit (DMP Silence + NoisySoundBD + ESC-50)
### DMP Video Audio Track Audit
| Video                        | Has_Audio_Stream   | Codec   |   Sample_Rate |   Channels |   Sampled_RMS_dBFS |   Peak_Amp | Status                        |
|:-----------------------------|:-------------------|:--------|--------------:|-----------:|-------------------:|-----------:|:------------------------------|
| ch091_20250901163218.mp4     | True               | aac     |          8000 |          1 |             -46.92 |   0.00525  | Noise floor only (< -40 dBFS) |
| ch092_20250901161832.mp4     | True               | aac     |          8000 |          1 |             -53.07 |   0.002647 | Noise floor only (< -40 dBFS) |
| ch092_20250901162500.mp4     | True               | aac     |          8000 |          1 |             -53.09 |   0.002677 | Noise floor only (< -40 dBFS) |
| ch093_20250901152012_002.mp4 | True               | aac     |          8000 |          1 |            -160    |   0        | Digital silence (-160 dBFS)   |
| ch095_20250927171010_011.mp4 | True               | aac     |          8000 |          1 |            -160    |   0        | Digital silence (-160 dBFS)   |

### NoisySoundBD (Dhaka) Class Summary
| audio_class           |   Clips |   Unique_Sessions |   Corrupt |   Mean_Dur_Sec |   Mean_RMS_dB |   Mean_Centroid_Hz |   Mean_ZCR |   Has_GPS_Pct |   Has_Severity_Pct |   Share (%) |
|:----------------------|--------:|------------------:|----------:|---------------:|--------------:|-------------------:|-----------:|--------------:|-------------------:|------------:|
| construction_industry |     287 |                19 |         0 |           5.04 |        -21.37 |            3319.81 |       0.21 |          19.2 |               97.2 |       37.03 |
| misc                  |     261 |                62 |         0 |           4.86 |        -34.67 |            1642.93 |       0.08 |          67.4 |               71.6 |       33.68 |
| traffic               |     227 |                85 |         0 |           4.63 |        -21.41 |            1633.36 |       0.09 |          50.2 |               52   |       29.29 |

### NoisySoundBD Leak-Free 5-Fold Audio Splits
| Bucket   |   Clips |   Share (%) |   Unique_Groups |   Class_PSI_vs_All |   Class_JSD_vs_All |
|:---------|--------:|------------:|----------------:|-------------------:|-------------------:|
| test     |     116 |       14.97 |              30 |            0       |              0     |
| fold_0   |     132 |       17.03 |              31 |            0.00014 |              3e-05 |
| fold_1   |     132 |       17.03 |              30 |            0.00014 |              3e-05 |
| fold_2   |     132 |       17.03 |              31 |            6e-05   |              1e-05 |
| fold_3   |     132 |       17.03 |              31 |            6e-05   |              1e-05 |
| fold_4   |     131 |       16.9  |              36 |            0.00012 |              2e-05 |

### Inter-Dataset Audio Shift (Dhaka NoisySoundBD vs Global ESC-50)
| Feature            |    PSI |   PSI_CI95_Low |   PSI_CI95_High |    JSD |   JSD_CI95_Low |   JSD_CI95_High |   KS_Stat |   KS_p_value | Shift_Level          |
|:-------------------|-------:|---------------:|----------------:|-------:|---------------:|----------------:|----------:|-------------:|:---------------------|
| rms_db             | 0.4546 |         0.3362 |          0.8159 | 0.0786 |         0.0584 |          0.1277 |    0.158  |    0.0001816 | Significant (>0.25)  |
| zcr                | 0.3063 |         0.2043 |          0.5802 | 0.0532 |         0.0359 |          0.0947 |    0.2228 |    1.828e-08 | Significant (>0.25)  |
| spectral_centroid  | 0.1472 |         0.1152 |          0.3738 | 0.0259 |         0.0204 |          0.0611 |    0.1252 |    0.005745  | Moderate (0.10-0.25) |
| spectral_bandwidth | 0.4008 |         0.2538 |          0.6776 | 0.0696 |         0.0448 |          0.1161 |    0.2272 |    8.733e-09 | Significant (>0.25)  |
| spectral_rolloff   | 0.3413 |         0.2134 |          0.6763 | 0.0595 |         0.0378 |          0.1102 |    0.1728 |    2.922e-05 | Significant (>0.25)  |
| spectral_flatness  | 0.6109 |         0.4307 |          0.9209 | 0.1051 |         0.0748 |          0.1472 |    0.217  |    4.696e-08 | Significant (>0.25)  |
| silence_ratio      | 0.3969 |         0.1581 |          1.4487 | 0.0643 |         0.0275 |          0.1027 |    0.128  |    0.004395  | Significant (>0.25)  |

## 7. Exported Artifacts
- **Cleaned Labels Archive:** `/content/drive/MyDrive/CSE713_Project/EDA/outputs/labels_cleaned.zip`
- **Figures (SVG + PDF + PNG):** `/content/drive/MyDrive/CSE713_Project/EDA/outputs/figures`
- **Tables (CSV):** `/content/drive/MyDrive/CSE713_Project/EDA/outputs/tables`
- **Leak-Free 5-Fold Splits:** `/content/drive/MyDrive/CSE713_Project/EDA/outputs/splits`