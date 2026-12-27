# CSE713 Master Study & Defense Guide
**Multimodal PCFG Tracklet Stitching for Occlusion-Robust CCTV Multi-Object Tracking**  
*Prepared as a professor-led walkthrough for Tanvir Rahman (`1000065114`, Group 11) — CSE713: Advanced Syntactic Pattern Recognition*

*(Workspace copy of the complete study handbook — covers the 60-second elevator pitch, all 5 phases from EDA to Zero-Shot MOT17, screen-by-screen Web UI walkthrough + 2-minute live demo script, A–Z jargon cheat-sheet, and 15 faculty viva Q&As.)*

---

## Quick Study Checklist (30 Minutes Before Meeting Your Faculty)
1. **The 60-Second Story:** Standard ByteTrack breaks vehicle IDs behind poles/buses (`ID:21 -> ID:32`) and swaps same-class vehicles (**multi-impersonation**). Our system converts each occlusion gap into an **8-token sentence** combining **YOLO26s vision + 4 kHz Dhaka street sound**, parses `TRACK_STITCH` vs. `FALSE_LINK` using a **Chomsky Normal Form PCFG (CKY Viterbi)**, resolves multi-impersonation globally via **Hungarian assignment**, and draws a readable **SVG parse tree** explaining every decision.
2. **EDA Highlights (`CSE713_EDA.ipynb`):**
   - Cleaned `1,324` out-of-bounds boxes & `'Pickup\t'` typo in `ODS_New` (`17,326` images, `81,542` boxes, 17 classes, `10.69x` imbalance).
   - Prevented scene leakage via **pHash** scene-grouped 5-fold CV (`0` shared scenes, `PSI <= 0.0108`).
   - Proved massive visual domain shift to DMP CCTV (`Contrast PSI = 9.62`, `Saturation PSI = 8.01`) → motivated CCTV-aug.
   - Found `25.0%` (`130/520`) of `IoU > 0.3` overlaps are same-class (**multi-impersonation**) + `123` `Car <-> MPV` overlaps.
   - Caught silent DMP audio (`-160 dBFS`) & Dhaka `NoisySoundBD` **4.5 kHz traffic cutoff trap** → motivated 4 kHz Butterworth low-pass filter.
3. **Audio Classifier (`dhaka_audio_symbolizer.joblib`, 2.8 MB):**
   - 4 kHz low-pass + 95 features (`MFCC`, `RMS`, `Spectral Flatness`), 5-fold temporal-block CV across 5 models → **`RandomForest`** won (`0.9203` Macro-F1, `92.26%` Acc, `0.78 ms/clip`, beat Logistic Regression `p = 0.0151`).
   - Untouched Dhaka test (`n=116`): `85.34%` Acc, `0.8536` Macro-F1 (`traffic` F1 `0.9014`).
   - External unseen **`ESC-50` (`n=240`) ablation**: 4 kHz filter boosted AUC **`+4.09 pp`** (`0.6899 -> 0.7308`) & F1 **`+7.00 pp`** (`0.4941 -> 0.5641`).
   - XAI: **SHAP** (global) + **LIME** (local). Emits `A_TRAFFIC_HIGH` (`>= -20.06 dBFS`), `A_TRAFFIC_MOD`, `A_CONSTRUCTION`, `A_AMBIENT`.
4. **Vehicle Detector (`yolo26s_dhaka_best.pt`, 19.37 MB; `.onnx` for CPU):**
   - Stage A (Fold 0): `YOLO26s` (`0.7787`) beat `YOLO12s` (`0.7706`) & `YOLO11s` (`0.7663`); CCTV-aug had no significant clean drop (`p = 0.1027`).
   - Stage B (5-fold CV, CCTV-aug): **`0.8078 ± 0.0243` mAP@50**, **`0.5828` mAP@50:95**, **`328.5 FPS`** (RTX 3070).
   - Stage C (Untouched 15% test, `2,601` imgs): **`0.7806` mAP@50** (`CNG 0.913`, `Rickshaw 0.902`, `Car 0.891`, `Bus 0.878`; Clear `0.790` vs Foggy `0.678` vs Rainy `0.600`).
   - XAI: **Eigen-CAM** (Layer 22 weather grid).
5. **Multimodal PCFG & Tracking Benchmarks (`models/pcfg/dhaka_multimodal_pcfg.json`):**
   - **Dhaka 4-Fold LOCO-CV** (6 human-verified clips, 4 cameras, `9,870` boxes, `107` reviewed pairs): **#1 `IDF1 = 94.97%`**, **#1 `Stitch F1 = 47.4%`**, cut IDSW **`32 -> 17` (`-46.9%`)** & SameClass IDSW **`17 -> 9` (`-47.1%`)** in `119.8 ms/clip`. Beat Prior Unfitted (`-66%` false merges) & Visual-Only PCFG (`+0.29 pp IDF1`, `+3.8 pp Stitch F1`).
   - **Zero-Shot External `MOT17` (`7` unseen sequences, `39,539` boxes, 100% same-class multi-impersonation, ZERO retraining):** **ONLY** stitcher to improve HOTA (**`48.53% -> 50.65%`, `+2.12 pp`, `p = 0.00178`**) & IDF1 (**`55.00% -> 59.56%`, `+4.56 pp`, `p = 0.00131`**), improving **7/7 sequences** (`Wilcoxon p = 0.01562`), while Kalman/Markov/Trigram/HMM all degraded HOTA via over-merging!
6. **Live Web UI (`http://127.0.0.1:8765`):**
   - Start anytime with: `.\.venv_cpu\Scripts\python.exe app\server.py --port 8765`
   - Tab 1: Pause `ch093_win5_pole_occlusion_showcase` at `0:10` (Frame 110) → show `ID:32` restored to `ID:21` + cyan `[OCC-STITCH]` boxes + red `TRAFFIC_HIGH` audio timeline + SVG CKY parse tree (`83.7 ms` PCFG latency, `HOTA 89.33% -> 90.94%`, `IDF1 83.65% -> 87.27%`).
   - Tab 2: Run live on any clip or switch audio to `Silent CCTV` to show automatic Visual-Only fallback.
   - Tab 3: Show ANSI/ISO Methodology Flowchart + LOCO-CV + External MOT17 + Eigen-CAM vector SVGs.
