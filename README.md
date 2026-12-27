# Multimodal Probabilistic Context-Free Grammar (PCFG) Tracklet Stitching for Occlusion-Robust Closed-Circuit Television (CCTV) Multi-Object Tracking (MOT)

**Course:** CSE713 — Advanced Syntactic Pattern Recognition (Fall 2026)  
**Author:** Tanvir Rahman (`1000065114`, Group 11)  
**Faculty:** Annajiat Rasel

> **Mobile Study & Defense Handbook:** Want the complete plain-English walkthrough (EDA, Audio, YOLO, PCFG/CNF/CKY/Hungarian step-by-step, Web UI guide, 2-minute spoken demo script, A–Z glossary, and 15 faculty viva Q&As)? Read **[docs/CSE713_Master_Study_and_Defense_Guide.md](docs/CSE713_Master_Study_and_Defense_Guide.md)**.

---

## Plain-English Overview: What Does This Project Do?

On crowded Dhaka roads, standard frame-by-frame vehicle trackers such as **You Only Look Once (`YOLO`) + `ByteTrack`** frequently lose a vehicle's identity whenever it disappears for 2–4 seconds behind a street pole, bus, or traffic jam, creating broken track fragments (**tracklets**) and assigning a brand-new number when the vehicle reappears (**Identity Switch (`IDSW`)**). When two or more vehicles of the exact same class (e.g., two bicycles or two green Compressed Natural Gas auto-rickshaws (`CNG`s)) enter the same occlusion zone together, simple distance rules often swap their identities — a failure mode termed **multi-impersonation**.

This repository implements a complete, explainable, end-to-end **Multimodal Probabilistic Context-Free Grammar (`PCFG`)** tracking system that fixes occlusion breaks by combining vision, Dhaka street audio, and formal syntactic parsing:

1. **Stage 1 — Visual Detection & Base Tracking ("The Eyes"):** A domain-adapted **You Only Look Once version 26 small (`YOLO26s`)** detector trained on 17 Bangladeshi vehicle classes runs with **`ByteTrack`** to produce initial tracklets on **Central Processing Unit (`CPU`)** via **Open Neural Network Exchange (`ONNX`)** Runtime or on **Graphics Processing Unit (`GPU`)** via PyTorch.
2. **Stage 2 — Acoustic Context Symbolization ("The Ears"):** A **4th-order Butterworth 4 kilohertz (`kHz`) low-pass filtered Random Forest (`RF`)** audio classifier listens to Dhaka street sound and emits a discrete acoustic context token (`A_TRAFFIC_HIGH`, `A_TRAFFIC_MOD`, `A_CONSTRUCTION`, `A_AMBIENT`). If a camera feed is silent, the pipeline automatically logs a warning and falls back cleanly to **Visual-Only `PCFG`** (`A_NEUTRAL`).
3. **Stage 3 — Syntactic Tracklet Stitching ("The Brain"):** Every candidate occlusion pair (`Pre-Occlusion Tracklet -> Post-Occlusion Tracklet`) is symbolized into an 8-token multimodal sentence (motion, gap length, occlusion cause, audio context, kinematic error, heading direction, box scale, and class compatibility). A **Chomsky Normal Form (`CNF`) `PCFG`** is parsed bottom-up using the **Cocke–Kasami–Younger (`CKY`) Viterbi parser** under two competing sentence roots — `TRACK_STITCH` (same vehicle) vs. `FALSE_LINK` (unrelated vehicle or impostor) — producing a **Log-Likelihood Ratio (`LLR`)** score.
4. **Stage 4 — Multi-Impersonation Guard & Syntactic Explainable Artificial Intelligence (`XAI`):** All accepted links are resolved globally with the **Hungarian (Kuhn–Munkres) bipartite assignment algorithm** so competing same-class vehicles cannot steal each other's identity. Every accepted stitch exports a human-readable **Scalable Vector Graphics (`SVG`)** `CKY` derivation parse tree showing *why* the stitch was made.

---

## Repository Layout

```text
multimodal-pcfg-mot/
├── app/                                   # Interactive local Web Studio (no GPU required)
│   ├── server.py                          # Python stdlib HTTP server with H.264 Range streaming & live pipeline runner
│   └── index.html                         # Dark-mode browser UI: Before/After video, audio bar, SVG parse trees & benchmarks
├── pipeline/                              # Unified production-ready end-to-end multimodal pipeline
│   ├── __init__.py                        # Public Python API: MultimodalTrackingPipeline, PipelineConfig, PipelineResult
│   └── engine.py                          # Stage 1 (YOLO26s + ByteTrack) -> Stage 2 (4 kHz Audio/Fallback) -> Stage 3 (Calibrated PCFG) -> Stage 4 (SVG Trees + H.264 Video)
├── prototype/                             # Pure-Python core MOT + PCFG engine
│   ├── mot_io.py                          # MOT 1.1 Comma-Separated Values (CSV) I/O, tracklet extraction, Computer Vision Annotation Tool (CVAT) 1.1 zip exporter
│   ├── symbolizer.py                      # Visual kinematics + Dhaka 4 kHz acoustic symbolizer
│   ├── pcfg_stitcher.py                   # CNF CKY Viterbi PCFG stitcher, JSON persistence, Hungarian (Kuhn-Munkres) resolver, SVG/ASCII parse trees
│   ├── baselines.py                       # Kalman Extrapolation, 1st-Order Markov, Trigram (N-Gram), and 3-State Hidden Markov Model (HMM) baselines
│   └── mot_metrics.py                     # Higher Order Tracking Accuracy (HOTA), DetA, AssA, IDF1, MOTA, IDSW, SameClass_IDSW, Fragmentation
├── models/
│   ├── audio/dhaka_audio_symbolizer.joblib        # Trained 4 kHz low-pass Random Forest Dhaka audio symbolizer (2.8 MB)
│   ├── audio/acoustic_symbolizer_config.json      # Acoustic token mapping & -20.06 dBFS loudness split threshold
│   └── pcfg/dhaka_multimodal_pcfg.json            # Calibrated Multimodal CNF PCFG weights (plus dhaka_visual_only_pcfg.json)
├── scripts/
│   ├── run_full_pipeline.py               # Single-command end-to-end Command-Line Interface (CLI) (CPU ONNX or GPU auto)
│   ├── export_calibrated_pcfg.py          # Fits & saves Laplace-smoothed Maximum Likelihood Estimation (MLE) PCFG JSON models
│   ├── run_loco_cv_benchmark.py           # Strict 4-Fold Leave-One-Camera-Out Cross-Validation (LOCO-CV) across 8 methods
│   ├── run_external_mot_validation.py     # Zero-shot external validation on all 7 official MOT17-SDP public sequences
│   ├── build_methodology_flowchart.py     # ANSI/ISO 5807 scalable vector SVG & Portable Document Format (PDF) flowchart generator
│   ├── train_yolo_3070.py                 # Local Compute Unified Device Architecture (CUDA) YOLO benchmark + 5-fold CV + Eigen-CAM
│   └── build_full_pipeline_notebook.py    # Generator for 1-click Google Colab notebooks/CSE713_Full_Pipeline.ipynb
├── notebooks/
│   ├── CSE713_EDA.ipynb                   # Multimodal Exploratory Data Analysis (EDA)
│   ├── CSE713_Audio_Train.ipynb           # Dhaka 4 kHz audio classifier (5 models, 5-fold CV, ESC-50 ablation, SHAP & LIME)
│   ├── CSE713_YOLO_Results_Executed.ipynb # Executed YOLO benchmark + 5-fold CV + Held-out test + Eigen-CAM notebook
│   └── CSE713_Full_Pipeline.ipynb         # 1-click Colab GPU/CPU full end-to-end multimodal pipeline notebook
├── docs/
│   ├── figures/fig00_methodology_flowchart.svg    # Formal ANSI/ISO 5807 scalable vector methodology flowchart (+ .pdf)
│   ├── CSE713_Master_Study_and_Defense_Guide.md   # Plain-English viva study cheat-sheet
│   ├── EDA_Summary_Report.md                      # Verified EDA findings (visual, CCTV shift, occlusion matrix, audio)
│   ├── Audio_Training_Summary.md                  # Verified audio training, ESC-50 4 kHz ablation, and SHAP/LIME results
│   ├── YOLO_Training_Summary.md                   # Verified YOLO Stage A/B/C/D training & Eigen-CAM summary
│   ├── PCFG_LOCO_CV_Summary.md                    # Verified 4-Fold LOCO-CV Dhaka CCTV tracking benchmark summary
│   └── External_MOT17_Validation_Summary.md       # Verified zero-shot external MOT17 generalizability benchmark summary
├── external_mot17_outputs/                # External MOT17 CSV tables, vector SVG/PDF benchmark chart & zero-shot SVG parse trees
├── pcfg_benchmark_outputs/                # Dhaka 4-Fold LOCO-CV CSV tables, vector SVG charts & calibrated SVG parse trees
├── tests/
│   ├── test_pcfg_prototype.py             # Core grammar, baselines & synthetic Dhaka occlusion unit tests
│   └── test_full_pipeline.py              # Unified pipeline integration, JSON round-trip & silent-audio fallback tests
└── requirements.txt
```

---

## Completed Milestones & Verified Results

### 1. Multimodal Exploratory Data Analysis (`EDA`) — [docs/EDA_Summary_Report.md](docs/EDA_Summary_Report.md)
- **Vehicle Dataset (`ODS_New` / Bangladeshi Native Vehicle Dataset (`BNVD`)):** `17,326` valid images, `81,542` bounding boxes across `17` Bangladeshi vehicle classes (`10.69x` class imbalance ratio). Cleaned `1,324` out-of-bounds boxes, `20` corrupt rows, and a `'Pickup\t'` tab-character typo down to `0` invalid labels.
- **Anti-Leakage Grouping:** Built **Perceptual Hash (`pHash`)** sequence-grouped 5-fold Cross-Validation (`CV`) + `15%` untouched test splits (`6,862` scene groups, `0` shared scenes across splits, **Population Stability Index (`PSI`)** `<= 0.0108`, **Jensen–Shannon Divergence (`JSD`)** `<= 0.00194`).
- **Occlusion & Multi-Impersonation Audit:** Found `520` high-overlap bounding-box pairs (**Intersection over Union (`IoU`) > 0.3**) across `431` images; **`25.0%` (`130` pairs)** are same-class overlaps plus `123` `Car`–Multi-Purpose Vehicle (`MPV`) overlaps, motivating our confusable-class groups and Hungarian multi-impersonation guard.
- **Dhaka Metropolitan Police (`DMP`) CCTV Domain Shift:** Quantified severe visual shift between `ODS_New` training photos and real `DMP_Videos` CCTV (`Contrast PSI = 9.62`, `Saturation PSI = 8.01`, Kolmogorov–Smirnov (`KS`) $p < 10^{-28}$), confirmed visually with linear **Principal Component Analysis (`PCA`)** and non-linear **t-Distributed Stochastic Neighbor Embedding (`t-SNE`)** and **Uniform Manifold Approximation and Projection (`UMAP`)**.
- **Audio Modality Audit (`NoisySoundBD` + Environmental Sound Classification 50-Class Dataset (`ESC-50`)):** Confirmed `DMP_Videos` audio tracks contain digital silence (`-160` Decibels Relative to Full Scale (`dBFS`)) or noise floor (`-53 dBFS`). Audited `775` Dhaka `NoisySoundBD` clips (`287` construction, `261` misc, `227` traffic) with leak-free temporal-block splits (`PSI <= 0.00014`). Mel-spectrogram inspection uncovered a `~4.5 kHz` recording cutoff in Dhaka traffic clips, motivating our 4 kHz Butterworth low-pass filter to prevent microphone-bandwidth shortcut learning.

### 2. Dhaka Acoustic Context Classifier — [docs/Audio_Training_Summary.md](docs/Audio_Training_Summary.md)
- **5-Fold Temporal-Block `CV` (5 Model Families, 4 kHz Low-Pass Filtered, 95 features including Mel-Frequency Cepstral Coefficients (`MFCC`s), Root Mean Square (`RMS`) energy, Zero-Crossing Rate (`ZCR`), and spectral flatness):**
  - **Random Forest (`RF`, Winner):** **`0.9203`** Macro-F1 (**`95%` Confidence Interval (`CI`) `[0.8794, 0.9611]`**), **`92.26%`** Accuracy, **`0.9823`** Macro Receiver Operating Characteristic — Area Under the Curve (`ROC-AUC`), `0.78 ms/clip`. Significantly beat Logistic Regression (`+4.18%` Macro-F1, paired *t*-test `p = 0.0151`).
  - Also benchmarked Multilayer Perceptron (`MLP`, `0.9132`), Extreme Gradient Boosting (`XGBoost`, `0.9109`), Support Vector Machine with Radial Basis Function kernel (`SVM-RBF`, `0.8972`), and Logistic Regression (`0.8785`).
- **Untouched 15% Dhaka Test (`n = 116`):** `85.34%` Accuracy, `0.8536` Macro-F1, `0.9585` Macro `ROC-AUC` (`traffic` F1 = `0.9014`, `AUC = 0.989`).
- **Controlled 4 kHz vs. 11 kHz Ablation on Unseen External `ESC-50` (`n = 240`):**
  - 4 kHz Low-Pass Filtered: Traffic-vs-Misc `ROC-AUC` = **`0.7308`** `[0.6698, 0.7892]`, F1 = **`0.5641`**
  - Unfiltered Full-Band (11 kHz): `ROC-AUC` = `0.6899`, F1 = `0.4941` (**`+4.09` percentage points (`pp`) `AUC`**, **`+7.00 pp` F1** gain from removing shortcut learning).
- **Acoustic `XAI`:** Global **SHapley Additive exPlanations (`SHAP`)** and local **Local Interpretable Model-agnostic Explanations (`LIME`)** confirmed spectral flatness drives `construction_industry`, upper `MFCC`s drive traffic horns, and `RMS` / `MFCC-1` separate quiet `misc` scenes.

### 3. Dhaka 17-Class Vehicle Detector — [docs/YOLO_Training_Summary.md](docs/YOLO_Training_Summary.md)
- **Stage A Fold-0 Benchmark (`15` epochs, NVIDIA RTX 3070 `GPU`):**
  - `YOLO26s` (Default): **`0.7787`** Mean Average Precision at `0.50` IoU (`mAP@50`), **`0.5922`** `mAP@50:95`, `302.8` Frames Per Second (`FPS`), `19.4 MB`.
  - `YOLO12s` (Default): `0.7706` `mAP@50`, `0.5789` `mAP@50:95`, `255.0 FPS`.
  - `YOLO11s` (Default): `0.7663` `mAP@50`, `0.5760` `mAP@50:95`, `329.3 FPS`.
  - `YOLO26s` (CCTV-Adapted Hue, Saturation, and Value (`HSV`) + Erasing Augmentation): `0.7651` `mAP@50`, `0.5644` `mAP@50:95`, `327.4 FPS` — no statistically significant drop on clean `ODS_New` (paired *t*-test `p = 0.1027`) while regularizing for shifted `DMP` CCTV.
- **Stage B 5-Fold Sequence-Grouped `CV` (`YOLO26s` CCTV-Adapted):** **`0.8078 ± 0.0243`** `mAP@50` (`95% CI [0.7777, 0.8380]`), **`0.5828 ± 0.0118`** `mAP@50:95`, **`0.7640`** F1, **`328.5 FPS`** (`2.46 ms/image`).
- **Stage C Untouched 15% Held-Out Test (`2,601` images):** **`0.7806`** `mAP@50`, **`0.5606`** `mAP@50:95`, **`0.7454`** F1 (`PowerTiller 0.969`, `Leguna 0.926`, `CNG 0.913`, `Rickshaw 0.902`, `Car 0.891`, `Bus 0.878`). Weather breakdown: Clear (`numeric`, `n = 2,319`) `0.7903`, `Foggy Taton` (`n = 70`) `0.6780`, `rainy` (`n = 211`) `0.6004`.
- **Stage D Visual `XAI`:** **Principal-Component Class Activation Mapping (`Eigen-CAM`)** heatmaps across clear crowded, rainy, and foggy scenes ([yolo_outputs/figures/fig04_yolo26s_eigencam_xai_grid.svg](yolo_outputs/figures/fig04_yolo26s_eigencam_xai_grid.svg)).

### 4. Human-Verified Dhaka CCTV `MOT` & 4-Fold Leave-One-Camera-Out `CV` (`LOCO-CV`) — [docs/PCFG_LOCO_CV_Summary.md](docs/PCFG_LOCO_CV_Summary.md)
- **Human-Verified Ground Truth (`GT`):** `6` sequences across all `4` `DMP` CCTV cameras (`ch091`, `ch092`, `ch093` center metal pole, `ch095` yellow-box junction; `9,870` boxes, `107` manually verified occlusion pairs = `33` true re-identifications + `74` rejected pairs) compiled into disjoint-frame-verified `MOT 1.1` format.
- **4-Fold `LOCO-CV` Results (all Laplace-smoothed `MLE` rule probabilities & `LLR` thresholds fit strictly on 3 training cameras and tested on the unseen 4th camera):**
  - **Multimodal `PCFG` (`LOCO-CV` `MLE`, Ours):** Highest overall **Identification F1-Score (`IDF1`) = `94.97%`** (`95% CI [89.48, 100.46]`) and highest **`Stitch F1` = `47.4%`**, reducing total `IDSW` **`32 -> 17` (`-46.9%`)** and same-class multi-impersonation switches (`SameClass_IDSW`) **`17 -> 9` (`-47.1%`)** in `119.8 ms/clip`.
  - **Heavy Center-Pole Occlusion (`ch093_win5`):** Boosted **Higher Order Tracking Accuracy (`HOTA`)** `89.33% -> 90.80%` (`+1.47 pp`), **Association Accuracy (`AssA`)** `79.80% -> 82.44%` (`+2.64 pp`), `IDF1` `83.65% -> 87.27%` (`+3.62 pp`), cutting `IDSW` in half (`10 -> 5`).
  - **Ablations:** Outperformed both **Prior Unfitted `PCFG`** (`+1.06 pp IDF1`, `+0.82 pp HOTA`, `-66%` false merges) and **Visual-Only `PCFG`** (`+0.29 pp IDF1`, `+0.13 pp HOTA`, `+3.8 pp Stitch F1`), while providing vector `SVG` `CKY` parse trees for every stitch.

### 5. Zero-Shot External Unseen `MOT17` Generalizability Validation — [docs/External_MOT17_Validation_Summary.md](docs/External_MOT17_Validation_Summary.md)
- **Cross-Domain & Same-Class Multi-Impersonation Stress Test:** Evaluated our Dhaka-trained `PCFG` (`models/pcfg/dhaka_visual_only_pcfg.json` — **zero retraining, zero rule editing, zero threshold tuning**) across all **`7` official unseen `MOT17-SDP`** sequences (`39,539` pedestrian `GT` boxes, where 100% of targets share one class).
- **Headline Result (Improved on 7/7 Unseen Sequences):**
  - **Dhaka `PCFG` (Ours, Zero-Shot):** **`HOTA = 50.65%`** (`+2.12 pp` vs. Raw `48.53%`, paired *t*-test **`p = 0.00178`**), **`AssA = 45.08%`** (`+3.60 pp`), **`IDF1 = 59.56%`** (`+4.56 pp` vs. Raw `55.00%`, **`p = 0.00131`**), cutting total `IDSW` **`1,641 -> 1,471` (`-10.4%`, paired *t*-test `p = 0.00108`, exact Wilcoxon `p = 0.01562`)**.
  - **Why Hierarchical Grammar Won:** Every flat baseline (`Kalman 45.03%`, `HMM 47.52%`, `Markov 48.01%`, `Trigram 48.38%`) degraded `HOTA` by over-merging dense same-class distractors (`823–946` merges), whereas our zero-shot Dhaka `PCFG` made half as many high-precision syntactic merges (`431`) and was the **only** method to improve both `HOTA` and `IDF1` (`+5.62 pp HOTA` over Kalman, `p = 0.0216`; `+3.13 pp HOTA` over `HMM`, `p = 0.0295`).

### 6. Unified Full Pipeline & Local Web Studio (CPU-Capable, No GPU Required)
- **Interactive Web Studio (`app/server.py`):** Browser dashboard at `http://127.0.0.1:8765` featuring side-by-side H.264 Before/After video with slow-motion & jump-to-occlusion buttons, clickable 4 kHz Dhaka audio timeline, live `SVG` `CKY` parse-tree inspector, live pipeline runner with custom video/audio upload & silent-CCTV fallback testing, and embedded vector benchmark figures.
- **Verified CPU-Only Speed (AMD Ryzen 7 7735HS, `ONNX` Runtime, No `GPU`):** `50.6 seconds` end-to-end for a 25-second 10-FPS Dhaka CCTV clip (`251` frames: `35.4 s` `YOLO26s` + `ByteTrack`, `5.7 s` audio, `97 ms` `PCFG`, `2.7 ms` `SVG` trees, `5.6 s` 1920x540 demo MP4), lifting `ch093_win5` `HOTA` `67.90% -> 70.41%` and `IDF1` `73.87% -> 77.01%`.
- **Formal Vector Methodology Flowchart:** [docs/figures/fig00_methodology_flowchart.svg](docs/figures/fig00_methodology_flowchart.svg) (+ `.pdf`), following **American National Standards Institute / International Organization for Standardization (`ANSI/ISO`) 5807** shapes with recurring `CV` & per-frame loops, explicit error/fallback handling, and zero dead ends.

---

## Quick Start (Local CPU Web UI & CLI)

1. **Launch the Interactive Web Studio (`http://127.0.0.1:8765`):**
   ```powershell
   .\.venv_cpu\Scripts\python.exe app\server.py --port 8765
   ```
2. **Run all unit & full-pipeline integration tests:**
   ```powershell
   .\.venv_cpu\Scripts\python.exe -m pytest tests/ -v
   ```
3. **Run the unified end-to-end CLI on any CCTV video + Dhaka audio (CPU `ONNX` or auto `CUDA` `GPU`):**
   ```powershell
   .\.venv_cpu\Scripts\python.exe scripts/run_full_pipeline.py `
     --video DMP_Videos/ch093_20250901152012_002.mp4 `
     --start-sec 666.8 --end-sec 691.8 `
     --audio Audio/NoisySoundBD/traffic `
     --camera-preset ch093 `
     --use-onnx --export-cvat-zip
   ```
   *(Omit `--audio` on silent CCTV clips to activate automatic graceful fallback to `models/pcfg/dhaka_visual_only_pcfg.json`. Pass `--gt-mot <gt.txt> --run-baselines` to score `HOTA`/`IDF1`/`IDSW` against all baselines.)*
4. **Reproduce the 4-Fold Dhaka `LOCO-CV` Benchmark or Zero-Shot External `MOT17` Benchmark:**
   ```powershell
   python scripts/run_loco_cv_benchmark.py
   python scripts/run_external_mot_validation.py
   ```

---

## Glossary of Terms & Abbreviations

| Abbreviation / Term | Full Form | Plain-English Meaning in This Project |
| :--- | :--- | :--- |
| **`PCFG`** | Probabilistic Context-Free Grammar | Formal hierarchical grammar where every structural rule has a learned probability (`0` to `1`) used to score occlusion events. |
| **`CNF`** | Chomsky Normal Form | Strict tidy grammar format where every rule is either binary (`A -> B C`) or unary leaf (`A -> token`), enabling exact `CKY` parsing. |
| **`CKY` Parser** | Cocke–Kasami–Younger Viterbi Parser | Bottom-up dynamic programming algorithm that builds the single highest-probability parse tree over an 8-token occlusion sentence. |
| **`LLR`** | Log-Likelihood Ratio | $\log P(\text{TRACK\_STITCH}) - \log P(\text{FALSE\_LINK})$; positive scores above threshold (`1.5` multimodal / `2.0` visual) approve a stitch. |
| **Hungarian Guard** | Kuhn–Munkres Bipartite Assignment | Global 1-to-1 optimal matcher that resolves all competing same-class vehicles simultaneously so they never steal each other's ID. |
| **Multi-Impersonation** | Same-Class Occlusion Ambiguity | When $\ge 2$ visually similar same-class vehicles (e.g., two bicycles or two CNGs) occlude near each other and risk swapping IDs. |
| **`MLE` (Laplace)** | Maximum Likelihood Estimation (Laplace-Smoothed) | Learning grammar probabilities from training counts plus a small smoothing constant (`+0.5`) so unseen tokens never produce $\log(0)$. |
| **`MOT` / `MOT 1.1`** | Multi-Object Tracking (Standard Format 1.1) | Tracking multiple moving vehicles simultaneously across video frames; `MOT 1.1` is the standard CSV format used by `CVAT`. |
| **Tracklet** | Track Fragment | Short unbroken sequence of detections for one vehicle before or after an occlusion breaks its ID. |
| **`HOTA` / `DetA` / `AssA`** | Higher Order Tracking Accuracy / Detection Accuracy / Association Accuracy | Gold-standard modern tracking metrics: $\text{HOTA} = \sqrt{\text{DetA} \times \text{AssA}}$, balancing box detection (`DetA`) and ID consistency (`AssA`). |
| **`IDF1` / `MOTA`** | Identification F1-Score / Multiple Object Tracking Accuracy | `IDF1` measures how long a tracker stays locked onto the right ID; `MOTA` combines missed boxes, false alarms, and ID switches. |
| **`IDSW` / `SameClass_IDSW`** | Identity Switch / Same-Class Identity Switch | Number of times a real vehicle's assigned ID changes mid-video (lower is better); `SameClass_IDSW` directly counts impersonation swaps. |
| **`LOCO-CV`** | Leave-One-Camera-Out Cross-Validation | Train grammar on 3 Dhaka cameras and test strictly on the unseen 4th camera, rotating across all 4 cameras. |
| **`EDA`** | Exploratory Data Analysis | Auditing data integrity, leakage, class balance, and domain shifts before training any model. |
| **`pHash`** | Perceptual Hash | Visual fingerprint of an image used to cluster consecutive near-duplicate road frames so train and test sets share `0` scenes. |
| **`PSI` / `JSD`** | Population Stability Index / Jensen–Shannon Divergence | Statistical measures of distribution shift between two datasets (`PSI > 0.25` indicates major real-world domain shift). |
| **`PCA` / `t-SNE` / `UMAP`** | Principal Component Analysis / t-Distributed Stochastic Neighbor Embedding / Uniform Manifold Approximation and Projection | Linear (`PCA`) and non-linear (`t-SNE`, `UMAP`) dimensionality reduction methods for visualizing high-dimensional dataset clusters. |
| **`IoU` / `mAP@50`** | Intersection over Union / Mean Average Precision at `0.50` IoU | `IoU` measures box overlap (`0`–`1`); `mAP@50` averages detection accuracy across all 17 Dhaka vehicle classes at `IoU >= 0.50`. |
| **`MFCC` / `RMS` / `dBFS`** | Mel-Frequency Cepstral Coefficients / Root Mean Square / Decibels Relative to Full Scale | Core audio features capturing sound texture (`MFCC`) and loudness (`RMS` in `dBFS`). |
| **`XAI`** | Explainable Artificial Intelligence | Transparent methods explaining model decisions: **`SHAP`** (global audio), **`LIME`** (local audio), **`Eigen-CAM`** (visual `YOLO`), and **`CKY` Parse Trees** (syntactic `PCFG`). |
| **`ONNX` Runtime** | Open Neural Network Exchange Runtime | Lightweight cross-platform inference engine that runs our trained `YOLO26s` detector cleanly on laptop `CPU` without needing a `GPU`. |
| **`HMM`** | Hidden Markov Model | Classic flat sequential probabilistic baseline compared against our hierarchical `PCFG`. |
