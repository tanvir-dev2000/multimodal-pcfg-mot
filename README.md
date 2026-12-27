# Multimodal PCFG Tracklet Stitching for Occlusion-Robust CCTV Multi-Object Tracking

**Course:** CSE713 — Advanced Syntactic Pattern Recognition (Fall 2026)  
**Author:** Tanvir Rahman (`1000065114`, Group 11)  
**Faculty:** Annajiat Rasel

This repository holds the reproducible notebooks, local GPU training scripts, trained Dhaka acoustic context symbolizer, CVAT MOT 1.1 draft tooling, and Multimodal Probabilistic Context-Free Grammar (PCFG) tracklet-stitching prototype for Dhaka traffic CCTV tracking under severe occlusion and same-class overlap ("multi impersonation").

---

## Repository Layout

```text
multimodal-pcfg-mot/
├── prototype/                             # Pure-Python core MOT + PCFG engine
│   ├── mot_io.py                          # MOT 1.1 I/O, tracklet extraction, CVAT 1.1 zip exporter
│   ├── symbolizer.py                      # Visual kinematics + Dhaka 4 kHz audio symbolizer
│   ├── pcfg_stitcher.py                   # CNF CKY Viterbi PCFG stitcher, Hungarian conflict resolver, SVG/ASCII parse trees
│   ├── baselines.py                       # Kalman, 1st-Order Markov, Trigram (N-Gram), and 3-State HMM baselines
│   └── mot_metrics.py                     # HOTA, DetA, AssA, IDF1, MOTA, IDSW, SameClass_IDSW, Frag
├── scripts/
│   ├── train_yolo_3070.py                 # Local CUDA (RTX 3070 / 8 GB VRAM) YOLO benchmark + 5-fold CV + Eigen-CAM
│   ├── generate_cvat_mot_drafts.py        # 10 FPS clip trimmer + ByteTrack CVAT MOT 1.1 draft zip generator
│   ├── run_pcfg_prototype.py              # End-to-end PCFG stitcher, baseline comparison, SVG trees & side-by-side MP4 demo
│   ├── build_eda_notebook.py              # Generator for notebooks/CSE713_EDA.ipynb
│   ├── build_audio_train_notebook.py      # Generator for notebooks/CSE713_Audio_Train.ipynb
│   ├── build_yolo_kaggle_notebook.py      # Generator for notebooks/CSE713_YOLO_Kaggle_Train.ipynb
│   └── build_prototype_notebook.py        # Generator for notebooks/CSE713_MOT_Draft_and_PCFG_Prototype.ipynb
├── notebooks/
│   ├── CSE713_EDA.ipynb                   # Multimodal EDA (ODS_New/BNVD, DMP CCTV, NoisySoundBD, ESC-50)
│   ├── CSE713_Audio_Train.ipynb           # Dhaka 4 kHz audio classifier (5 models, 5-fold CV, ESC-50 ablation, SHAP/LIME)
│   ├── CSE713_YOLO_Kaggle_Train.ipynb     # Kaggle T4x2 YOLO11s/YOLO12s/YOLO26s + 5-fold CV + Eigen-CAM notebook
│   └── CSE713_MOT_Draft_and_PCFG_Prototype.ipynb  # Colab GPU CVAT draft + PCFG prototype + Gradio demo
├── models/audio/
│   ├── dhaka_audio_symbolizer.joblib      # Trained 4 kHz low-pass RandomForest Dhaka audio symbolizer (2.8 MB)
│   └── acoustic_symbolizer_config.json    # Discrete PCFG acoustic token config (-20.06 dBFS split)
├── kaggle_package/
│   └── ods_cleaned_splits.zip             # 17,326 cleaned BNVD labels (0 out-of-bounds) + leak-free 5-fold splits
├── docs/
│   ├── EDA_Summary_Report.md              # Verified EDA findings (visual, CCTV shift, occlusion matrix, audio)
│   ├── Audio_Training_Summary.md          # Verified audio training, ESC-50 4 kHz ablation, and SHAP/LIME results
│   └── eda_tables/                        # Shortlisted 25s DMP CVAT windows & 17x17 IoU occlusion matrix
├── tests/
│   └── test_pcfg_prototype.py             # Stdlib unit tests & synthetic Dhaka occlusion benchmark
├── run_3070.ps1                           # One-command Windows RTX 3070 setup & YOLO training launcher
└── requirements.txt
```

---

## Completed Milestones & Key Results

### 1. Multimodal EDA (`docs/EDA_Summary_Report.md`)
- **Vehicle Dataset (`ODS_New` / BNVD):** `17,326` valid images, `81,542` boxes across 17 Bangladeshi vehicle classes (`10.69x` imbalance). Cleaned `1,324` out-of-bounds boxes, `20` invalid box rows, and the `'Pickup\t'` class typo. Built leak-free pHash sequence-grouped 5-fold CV splits (`0` shared scenes, `PSI <= 0.0108`).
- **Occlusion & Multi-Impersonation Audit:** `520` high-overlap (`IoU > 0.3`) pairs across `431` images; **25.0% (`130` pairs)** are same-class overlaps plus `123` `Car`–`MPV` overlaps.
- **DMP CCTV Domain Shift:** Severe visual shift between `ODS_New` and DMP CCTV (`Contrast PSI = 9.62`, `Saturation PSI = 8.01`, $p < 10^{-28}$), motivating CCTV-adapted HSV/erasing YOLO augmentation.
- **Dhaka Audio (`NoisySoundBD` + `ESC-50`):** `775` valid Dhaka `.m4a` clips (`287` construction, `261` misc, `227` traffic) split by temporal recording blocks (`PSI <= 0.00014`). Mel-spectrogram inspection revealed a ~4.5 kHz narrowband cutoff in traffic clips, motivating a 4 kHz Butterworth low-pass filter.

### 2. Dhaka Acoustic Context Classifier (`docs/Audio_Training_Summary.md`)
- **5-Fold Temporal-Block CV (5 Models, 4 kHz Filtered, 95 features):**
  - **RandomForest (Winner):** `0.9203` Macro-F1 (`95% CI [0.8794, 0.9611]`), `92.26%` Accuracy, `0.9823` Macro ROC-AUC, `0.78 ms/clip`. Statistically outperformed Logistic Regression (`+4.18%` Macro-F1, paired *t*-test `p = 0.0151`).
- **Untouched 15% Dhaka Test (`n = 116`):** `85.34%` Accuracy, `0.8536` Macro-F1, `0.9585` Macro ROC-AUC (`traffic` F1 = `0.9014`, AUC = `0.989`).
- **Controlled 4 kHz vs. 11 kHz Ablation on Unseen `ESC-50` (`n = 240`):**
  - 4 kHz Low-Pass Filtered: Traffic-vs-Misc AUC **`0.7308`** `[0.6698, 0.7892]`, F1 **`0.5641`**
  - Unfiltered Full-Band (11 kHz): Traffic-vs-Misc AUC `0.6899`, F1 `0.4941` (`+4.09 pp` AUC, `+7.00 pp` F1 gain from filtering).
- **XAI:** Global SHAP + local LIME verified broadband flatness (`spec_flatness_mean`) for construction, upper MFCC peaks for horns/traffic, and low energy (`rms_db_mean` / `mfcc_1`) for ambient clips.

### 3. Dhaka Vehicle Detector (`docs/YOLO_Training_Summary.md`, `notebooks/CSE713_YOLO_Results_Executed.ipynb`)
- **Stage A Fold-0 Benchmark (15 epochs, RTX 3070):**
  - `YOLO26s` (Default): **`0.7787` mAP@50**, **`0.5922` mAP@50:95**, `302.8 FPS` (`2.68 ms`), `19.4 MB`
  - `YOLO12s` (Default): `0.7706` mAP@50, `0.5789` mAP@50:95, `255.0 FPS` (`3.33 ms`)
  - `YOLO11s` (Default): `0.7663` mAP@50, `0.5760` mAP@50:95, `329.3 FPS` (`2.43 ms`)
  - `YOLO26s` (CCTV-Aug): `0.7651` mAP@50, `0.5644` mAP@50:95, `327.4 FPS` (`2.45 ms`) — no statistically significant drop on clean `ODS_New` (paired *t*-test `p = 0.1027`) while regularizing for shifted DMP CCTV.
- **Stage B 5-Fold Sequence-Grouped CV (`YOLO26s` CCTV-Adapted):**
  - **mAP@50:** **`0.8078 ± 0.0243`** (`95% CI [0.7777, 0.8380]`)
  - **mAP@50:95:** **`0.5828 ± 0.0118`** (`95% CI [0.5681, 0.5975]`)
  - **F1:** **`0.7640 ± 0.0226`** (`95% CI [0.7360, 0.7921]`) | **`328.5 FPS`** (`2.46 ms`)
- **Stage C Untouched 15% Held-Out Test (`2,601` images):**
  - Overall: **`0.7806` mAP@50**, **`0.5606` mAP@50:95**, **`0.7454` F1** (`PowerTiller 0.969`, `Leguna 0.926`, `CNG 0.913`, `Rickshaw 0.902`, `Car 0.891`, `Bus 0.878`).
  - Weather breakdown: Clear (`numeric`, `n=2,319`) `0.7903` mAP@50 vs. `Foggy Taton` (`n=70`) `0.6780` vs. `rainy` (`n=211`) `0.6004`.
- **Stage D Visual XAI:** Eigen-CAM overlays across clear crowded, rainy, and foggy test frames (`yolo_outputs/figures/fig04_yolo26s_eigencam_xai_grid.svg`).

### 4. Human-Verified Dhaka CCTV MOT & 4-Fold Leave-One-Camera-Out CV (`docs/PCFG_LOCO_CV_Summary.md`)
- **Ground Truth:** `6` sequences across all `4` DMP CCTV cameras (`ch091`, `ch092`, `ch093` center pole, `ch095` yellow-box junction; `9,870` boxes, `107` manually verified occlusion pairs).
- **4-Fold Leave-One-Camera-Out CV (`LOCO-CV`, all MLE probabilities & thresholds fit strictly on the 3 training cameras):**
  - **Multimodal PCFG (LOCO-CV MLE, Ours):** Highest overall **`IDF1 = 94.97%`** (`95% CI [89.48, 100.46]`) and highest **`Stitch F1 = 47.4%`**, reducing total ID switches from **`32 → 17` (`-46.9%`)** and same-class multi-impersonation ID switches from **`17 → 9` (`-47.1%`)** (`119.8 ms` per 250-frame clip).
  - **Heavy Occlusion Camera (`ch093` center metal pole):** On `ch093_win5`, improved `HOTA` `89.33% → 90.80%` (`+1.47 pp`), `AssA` `79.80% → 82.44%` (`+2.64 pp`), `IDF1` `83.65% → 87.27%` (`+3.62 pp`), cutting `IDSW` `10 → 5`; across both `ch093` clips, cut `IDSW` `21 → 10` (`-52.4%`).
  - **Ablations:** Outperformed both **Prior Unfitted PCFG** (`+1.06 pp IDF1`, `+0.82 pp HOTA`, `-66%` false merges) and **Visual-Only PCFG** (`+0.29 pp IDF1`, `+0.13 pp HOTA`, `+3.8 pp Stitch F1`), while providing explicit CKY parse trees for every stitch decision.

---

## Quick Start on Your RTX 3070 PC

Clone the repository and run the one-command launcher (auto-installs PyTorch CUDA `cu124` + Ultralytics, auto-downloads public BNVD images via `kagglehub` if not supplied locally, uses 8 GB VRAM-safe batch sizes `16` / `12`, and runs Stage A 4-model benchmark + Stage B 5-fold CV with Fold-0 reuse + Held-Out Test + Eigen-CAM in ~1.0–1.4 hours):

**Linux (Bash):**
```bash
git clone https://github.com/tanvir-dev2000/multimodal-pcfg-mot.git
cd multimodal-pcfg-mot
chmod +x run_3070.sh
./run_3070.sh
```
*(Pass `--images /path/to/ODS_New/images` if you already have the images locally, or override `--epochs 20 --cv-epochs 20`.)*

**Windows (PowerShell):**
```powershell
git clone https://github.com/tanvir-dev2000/multimodal-pcfg-mot.git
cd multimodal-pcfg-mot
.\run_3070.ps1
```
*(Pass `-ImagesPath "D:\path\to\ODS_New\images"` if already on disk.)*

All outputs are saved under `yolo_outputs/`:
- `yolo_outputs/best_weights/yolo26s_dhaka_best.pt`
- `yolo_outputs/tables/*.csv`
- `yolo_outputs/figures/*.svg` / `.pdf` / `.png`
- `yolo_outputs/YOLO_Training_Summary.md`

---

## Running the CVAT MOT Draft Generator & PCFG Prototype

1. **Run unit tests and synthetic Dhaka occlusion benchmark (no GPU or external packages required):**
   ```powershell
   python tests/test_pcfg_prototype.py
   ```
2. **Generate 10 FPS trimmed clips & CVAT `MOT 1.1` draft zips using your trained Dhaka YOLO26s checkpoint:**
   ```powershell
   python scripts/generate_cvat_mot_drafts.py `
     --weights yolo_outputs/best_weights/yolo26s_dhaka_best.pt `
     --videos-dir path/to/DMP_Videos `
     --shortlist docs/eda_tables/12_dmp_candidate_cvat_clips.csv `
     --out-dir prototype_outputs/cvat_drafts
   ```
3. **Run Multimodal PCFG stitching, baseline comparisons, SVG parse trees & side-by-side comparison video:**
   ```powershell
   python scripts/run_pcfg_prototype.py `
     --raw-mot prototype_outputs/cvat_drafts/<seq>/<seq>_bytetrack_raw.txt `
     --video prototype_outputs/cvat_drafts/<seq>/<seq>_10fps.mp4 `
     --audio-dir path/to/NoisySoundBD/traffic `
     --audio-model models/audio/dhaka_audio_symbolizer.joblib `
     --out-dir prototype_outputs/pcfg_run `
     --interpolate
   ```
   Pass `--gt-mot path/to/cvat_verified_gt.txt` to compute `HOTA`, `AssA`, `IDF1`, `MOTA`, `IDSW`, `SameClass_IDSW`, and `Frag` across all 7 tracking/stitching methods.
