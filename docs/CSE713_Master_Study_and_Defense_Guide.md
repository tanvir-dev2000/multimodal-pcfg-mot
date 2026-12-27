# CSE713 Master Study & Defense Guide
**Multimodal PCFG Tracklet Stitching for Occlusion-Robust CCTV Multi-Object Tracking**  
*Prepared as a professor-led walkthrough for Tanvir Rahman (`1000065114`, Group 11) — CSE713: Advanced Syntactic Pattern Recognition*

---

> [!TIP]
> **How to study this guide in 30 minutes before meeting your faculty:**
> 1. Read **Part 1 (The 60-Second Story)** so you understand the entire project in plain English.
> 2. Open **`http://127.0.0.1:8765`** beside **Part 6 (Web UI Walkthrough)** and click through each panel as you read what every number means.
> 3. Skim **Parts 2–5** to connect each step (`EDA → Audio → YOLO → PCFG → External MOT17`) into one logical chain.
> 4. Practice **Part 8 (15 Tough Faculty Viva Questions)** out loud once — those are the exact questions professors ask.

---

## Part 1 — The Big Picture (The 60-Second Explanation)

### What problem are we solving?
Imagine watching a real Dhaka traffic CCTV camera (`ch093`). A bicycle or CNG drives down the road, passes behind a huge metal street pole or a green bus, disappears for 2 to 4 seconds, and comes out the other side.

A standard modern tracker (**YOLO + ByteTrack**) works frame-by-frame. While the vehicle is visible, it labels it **`ID: 21`**. The moment the vehicle hides behind the pole for 2–3 seconds, ByteTrack forgets it. When the same vehicle reappears on the other side, ByteTrack thinks it is a brand-new vehicle and gives it **`ID: 32`**. That mistake is called an **ID Switch (`IDSW`)**.

Even worse in Dhaka: **multi-impersonation**. Suppose **two identical bicycles** (or two green CNGs) enter the same occlusion zone at the same time. When they emerge, a simple math rule like "connect the closest box" frequently swaps their identities!

### What is OUR solution? (And why does it belong in *Syntactic Pattern Recognition*?)
Instead of trying to train a giant black-box deep neural network to guess which broken track fragments ("tracklets") belong together, we treat an occlusion event like a **sentence in a formal grammar** — specifically a **Multimodal Probabilistic Context-Free Grammar (PCFG)**.

1. **The "Eyes" (`YOLO26s` + `ByteTrack`):** Detect 17 Bangladeshi vehicle classes (`CNG`, `Rickshaw`, `Leguna`, `Bus`, `Car`, `Motorbike`, `Bicycle`, etc.) and produce initial tracklets.
2. **The "Ears" (`4 kHz Dhaka RandomForest`):** Listen to Dhaka street audio and output a discrete acoustic context symbol — e.g., **`A_TRAFFIC_HIGH`** (loud honking/jam), **`A_TRAFFIC_MOD`**, **`A_CONSTRUCTION`** (roadside bottleneck), or **`A_AMBIENT`** (quiet).
   - *Why does sound help vision?* If the street sounds like a loud traffic jam (`A_TRAFFIC_HIGH`) or construction zone (`A_CONSTRUCTION`), a slow vehicle staying hidden for 3–4 seconds is **physically normal**, so our grammar allows a wider congested-queue occlusion rule (`EP_CONGESTED`). If the road is quiet and fast-flowing, a 4-second stalled disappearance is suspicious!
3. **The "Brain" (Multimodal CNF `PCFG` + `CKY` Parser + `Hungarian` Guard):**
   - For every pair of broken tracklets `(Track A -> Track B)`, we convert the event into an **8-word symbolic sentence** describing: motion, gap length, occlusion cause, street sound, kinematic prediction error, heading direction, box size match, and vehicle class match.
   - Our **CKY parser** parses that 8-word sentence under two competing grammars: **`TRACK_STITCH`** (same vehicle) vs. **`FALSE_LINK`** (two unrelated vehicles or an impostor).
   - If `TRACK_STITCH` wins cleanly, **Hungarian global assignment** matches all vehicles simultaneously so two identical vehicles never steal each other's identity (**resolving multi-impersonation**).
   - Best of all: unlike a black-box neural network, our PCFG draws a **human-readable CKY derivation parse tree** explaining *exactly why* it stitched `ID: 21 -> ID: 32`!

```mermaid
flowchart LR
    A["1. Multimodal EDA & Cleaning<br/>(ODS_New, DMP CCTV, NoisySoundBD, ESC-50)"] --> B["2. Dhaka Audio Classifier<br/>(4 kHz Filter + RandomForest -> Sound Symbols)"]
    A --> C["3. Dhaka Vehicle Detector<br/>(YOLO26s 5-Fold CV + CCTV-Aug)"]
    C --> D["4. ByteTrack + Human-Verified MOT GT<br/>(4 Cameras, 6 Clips, 107 Pairs Reviewed)"]
    B --> E["5. Multimodal PCFG Stitcher<br/>(CKY Parser + Hungarian Guard + SVG Trees)"]
    D --> E
    E --> F["6. Rigorous Proof<br/>(4-Fold Dhaka LOCO-CV + Zero-Shot External MOT17)"]
```

---

## Part 2 — Chapter 1: Multimodal EDA (What We Did & Why It Mattered)

If your professor asks, **"What did you actually find in your EDA, and how did it change your modeling?"**, do **NOT** just say "we plotted bar charts." In research, good EDA discovers **data bugs, leakage traps, and domain shifts** that directly drive your engineering decisions. Here are the **6 concrete findings** from our EDA (`CSE713_EDA.ipynb`):

### Finding 1: Dataset Hygiene & Cleaning (`ODS_New` / BNVD — Bangladeshi Vehicle Dataset)
- **What it is:** `17,326` real Bangladeshi road images containing `81,542` labeled bounding boxes across `17` classes (`Bicycle`, `Bus`, `Bhotbhoti`, `Car`, `CNG`, `Easybike`, `Leguna`, `Motorbike`, `MPV`, `Pedestrian`, `Pickup`, `PowerTiller`, `Rickshaw`, `ShoppingVan`, `Truck`, `Van`, `Wheelbarrow`).
- **What we caught & fixed before training:**
  - `1,324` bounding boxes went **out-of-bounds** (coordinates `< 0` or `> 1`) across `1,230` label files, plus `20` corrupt rows. We clipped/cleaned them down to **`0` invalid boxes**.
  - A hidden tab character bug in `classes.txt` (`'Pickup\t'`).
  - Severe class imbalance (**`10.69x`** ratio between the most common and rarest vehicle types), plus 4 weather/source groups (`83.81%` clear `numeric`, `8.43%` `rainy`, `4.07%` `Foggy_Image`, `3.69%` `Foggy Taton`).

### Finding 2: Preventing Data Leakage Using `pHash` (Perceptual Hashing)
- **What is data leakage?** In road datasets, consecutive photos taken 0.5 seconds apart look almost identical. If you do a normal random 80/20 train/test split, Frame 100 goes into Training and Frame 101 (same road, same car!) goes into Testing — giving fake inflated accuracy!
- **What we did:** We computed a **Perceptual Hash (`pHash`)** — a compact visual fingerprint of each image — and grouped near-duplicate consecutive scenes together (`6,862` scene groups). Then we split by **scene group** into 1 untouched `15%` test set (`2,601` images) + `5` cross-validation folds (`~2,945` images each).
- **Proof of zero leakage:** `0` shared scenes between train and test, AND every fold has nearly identical class balance (**`PSI <= 0.0108`**, **`JSD <= 0.0019`**).

### Finding 3: Quantifying Real-World Domain Shift (`ODS_New` vs. `DMP_Videos`) with `PSI` & `JSD`
- **What are `PSI` and `JSD`?**
  - **PSI (Population Stability Index):** Measures how much a feature's distribution shifted between two datasets. Rule of thumb: `< 0.10` = virtually identical, `0.10–0.25` = moderate shift, **`> 0.25` = major shift**.
  - **JSD (Jensen-Shannon Divergence):** A smooth symmetric distance between two probability distributions (`0` = identical, `1` = completely disjoint).
- **What we proved:** Comparing our training photos (`ODS_New`) against real Dhaka Metropolitan Police CCTV (`DMP_Videos`: `ch091`, `ch092`, `ch093`, `ch095`) showed a **massive visual shift**:
  - `Contrast PSI = 9.62` (`JSD = 0.596`), `Saturation PSI = 8.01` (`JSD = 0.580`), `Brightness PSI = 4.02` (all Kolmogorov-Smirnov $p < 10^{-28}$).
- **How this changed our design:** CCTV cameras are washed-out, compressed, and high-angle compared to street-level photos. That exact EDA discovery motivated us to test **CCTV-adapted augmentation** (stronger HSV jitter + random erasing) in YOLO training!

### Finding 4: Visualizing Structure with Linear (`PCA`) vs. Non-Linear (`t-SNE`, `UMAP`) Reduction
- **Why both?** Your project checklist requires both linear and non-linear dimensionality reduction.
  - **PCA (Principal Component Analysis):** Finds straight-line axes of maximum variance (fast, preserves global distances).
  - **t-SNE & UMAP:** Non-linear manifold projections that uncover tight local clusters.
- **What they showed:** `ODS_New` images and `DMP_Videos` CCTV frames form clearly separated clouds in feature space, visually confirming the `PSI = 9.62` shift.

### Finding 5: Quantifying Occlusion & "Multi-Impersonation" Risk
- We measured every pair of bounding boxes in `ODS_New` that overlapped with **IoU (Intersection over Union) > 0.3**.
- Found **`520` heavy-overlap pairs** across `431` images — and **exactly `25.0%` (`130` pairs) were same-class overlaps** (e.g., two `Car`s or two `Rickshaw`s overlapping), plus `123` `Car ↔ MPV` overlaps!
- **How this changed our design:** This directly gave us our **class-confusion groups** (`{Car, MPV, Pickup}`, `{Bicycle, Motorbike}`, `{Bus, Truck, Leguna}`, `{CNG, Easybike}`) inside our PCFG grammar, AND proved why we needed a **multi-impersonation guard**!

### Finding 6: The Two Huge Audio Discoveries (DMP Silence + 4.5 kHz Cutoff Trap)
1. **DMP CCTV Audio Audit:** All 5 DMP CCTV videos have an audio track technically listed in the MP4 header (`8 kHz AAC`), **but** `ch093` and `ch095` are **`-160 dBFS` pure digital silence**, and `ch091`/`ch092` are just **`-47` to `-53 dBFS` electrical noise floor**.
   - *Design decision (approved by your faculty):* Use real Bangladeshi urban audio (**`NoisySoundBD`**, `775` Dhaka `.m4a` clips: `287` construction, `261` misc, `227` traffic) to build a genuine functional multimodal acoustic pipeline, plus **`ESC-50`** (global public audio dataset, `240` unseen clips) for external generalizability testing.
2. **The 4.5 kHz Narrowband Cutoff Trap (Our Best EDA Catch!):**
   - When we plotted mel-spectrograms of `NoisySoundBD`, we noticed Dhaka `traffic` clips were recorded with a hardware/codec cutoff around **~4.5 kHz**, whereas `construction` clips had energy up to **11 kHz**!
   - *Why is that dangerous?* A lazy ML model would cheat by saying "anything missing frequencies above 4.5 kHz must be traffic!" — which would fail miserably on normal full-band microphones!
   - *Our fix:* We applied a **4th-order Butterworth 4 kHz low-pass filter** to **every single audio clip** before feature extraction, forcing the model to learn real traffic/horn/engine patterns below 4 kHz instead of cheating on microphone bandwidth!

---

## Part 3 — Chapter 2: Training the Dhaka Audio Classifier ("The Ears")

*Notebook: `CSE713_Audio_Train.ipynb` | Saved model: `models/audio/dhaka_audio_symbolizer.joblib` (`2.8 MB`)*

### How did we train it?
1. **Signal Preprocessing:** Resample every clip to `22,050 Hz` mono → apply the **4 kHz 4th-order Butterworth low-pass filter** → extract **95 acoustic features**:
   - **MFCCs (1–13) & Delta-MFCCs:** Capture timbre / vocal-tract-like spectral shape (great for honking, engine rumble, jackhammers).
   - **RMS (dB) & Silence Ratio:** Loudness / energy level.
   - **Spectral Flatness, Centroid, Bandwidth, Rolloff, Contrast, Zero-Crossing Rate (ZCR):** Separate noisy broadband grinding (construction) from tonal horns (traffic) and quiet ambient scenes.
2. **Leak-Free 5-Fold Temporal-Block CV:** Grouped clips recorded in the same Dhaka street session together so no two clips from the same recording session could leak between train and validation (`PSI <= 0.00014`).
3. **Benchmarked 5 Model Families:**

| Model Family | 5-Fold Macro-F1 | 95% CI | Accuracy | ROC-AUC | Latency |
| :--- | ---: | :---: | ---: | ---: | ---: |
| **RandomForest (Winner)** | **0.9203** | `[0.8794, 0.9611]` | **92.26%** | 0.9823 | `0.78 ms/clip` |
| MLP Neural Net | 0.9132 | `[0.8650, 0.9614]` | 91.64% | 0.9702 | `0.01 ms/clip` |
| XGBoost | 0.9109 | `[0.8681, 0.9538]` | 91.34% | 0.9831 | `0.04 ms/clip` |
| SVM (RBF) | 0.8972 | `[0.8289, 0.9656]` | 89.83% | 0.9772 | `0.05 ms/clip` |
| Logistic Regression | 0.8785 | `[0.8528, 0.9042]` | 88.31% | 0.9634 | `0.02 ms/clip` |

- RandomForest beat Logistic Regression by **`+4.18%` Macro-F1** (paired *t*-test `p = 0.0151`, statistically significant!).
- **Untouched 15% Dhaka Test (`n = 116`):** `85.34%` Accuracy, `0.8536` Macro-F1, `0.9585` ROC-AUC (`traffic` F1 = **`0.9014`**, AUC = `0.989`).

### Controlled Ablation on Unseen External `ESC-50` (`n = 240` clips)
Remember the 4 kHz filter we added because of EDA? We proved it worked on **completely unseen international audio (`ESC-50`)**:
- **With 4 kHz Low-Pass Filter:** Traffic-vs-Misc AUC = **`0.7308`** (`[0.6698, 0.7892]`), F1 = **`0.5641`**
- **Without Filter (Full 11 kHz):** Traffic-vs-Misc AUC = `0.6899`, F1 = `0.4941`
- **Net generalizability gain from our EDA catch:** **`+4.09 pp` AUC and `+7.00 pp` F1** on unseen external audio!

### Explainability (XAI #1 & #2): SHAP & LIME
- **SHAP (Global Explainability):** Shows which features mattered most across the entire dataset — `mfcc_1` and `rms_db_mean` separated quiet `misc` ambient clips; `spec_flatness_mean` identified broadband `construction_industry` noise; upper MFCCs (`mfcc_10_p90`, `mfcc_6_p90`) captured tonal Dhaka traffic horns.
- **LIME (Local Explainability):** Explains individual clip predictions one by one (e.g., why Clip X was predicted `traffic`).

### How Audio Feeds the PCFG (Symbolization)
For each 5-second audio window, `RandomForest` predicts a class + loudness (`RMS dB`). We split `traffic` at the median training loudness **`-20.06 dBFS`**:
- `traffic` & `RMS >= -20.06 dB` → **`A_TRAFFIC_HIGH`** (heavy jam / horns)
- `traffic` & `RMS < -20.06 dB` → **`A_TRAFFIC_MOD`** (steady street flow)
- `construction_industry` → **`A_CONSTRUCTION`** (roadside bottleneck)
- `misc` → **`A_AMBIENT`** (quiet street)
- Missing / silent CCTV video → graceful automatic fallback to **`A_NEUTRAL`** (Visual-Only PCFG).

---

## Part 4 — Chapter 3: Training the Dhaka Vehicle Detector ("The Eyes")

*Trained on your Linux RTX 3070 (`3h 34m`, `Ultralytics 8.4.260`) | Saved model: `yolo_outputs/best_weights/yolo26s_dhaka_best.pt` (`19.37 MB`)*

### First: Understand the Detection Metrics in Plain English
- **IoU (Intersection over Union):** Overlap area divided by combined area of predicted box vs. true box (`1.0` = perfect match, `>= 0.50` = counted as a hit).
- **Precision:** Out of all vehicles YOLO predicted, what % were actually real vehicles? (Avoids false alarms.)
- **Recall:** Out of all real vehicles in the image, what % did YOLO find? (Avoids missed vehicles.)
- **F1-Score:** Harmonic mean balancing Precision and Recall.
- **mAP@50:** Mean Average Precision across all 17 vehicle classes requiring at least `50%` box overlap (`IoU >= 0.50`).
- **mAP@50:95:** Stricter average across 10 overlap thresholds from `50%` up to `95%` (measures how tight the boxes are).

### Our 4-Stage YOLO Experiment
1. **Stage A — Model & Augmentation Benchmark (Fold 0, 15 epochs):**
   - `YOLO26s` (default): **`0.7787`** mAP@50, `0.5922` mAP@50:95, `302.8 FPS` (beat `YOLO12s` `0.7706` and `YOLO11s` `0.7663`!).
   - `YOLO26s` (CCTV-Aug): `0.7651` mAP@50, `327.4 FPS` — paired *t*-test vs. default gave `p = 0.1027` (**no statistically significant drop** on clean `ODS_New`, while adding HSV/erasing robustness for shifted DMP CCTV!).
2. **Stage B — Full 5-Fold Sequence-Grouped CV (`YOLO26s` CCTV-Aug):**
   - **mAP@50:** **`0.8078 ± 0.0243`** (`95% CI [0.7777, 0.8380]`)
   - **mAP@50:95:** **`0.5828 ± 0.0118`** (`95% CI [0.5681, 0.5975]`)
   - **F1:** **`0.7640`**, **`328.5 FPS`** (`2.46 ms/image` on RTX 3070).
3. **Stage C — Untouched 15% Held-Out Test (`2,601` images):**
   - Overall: **`0.7806` mAP@50**, **`0.5606` mAP@50:95**, **`0.7454` F1**.
   - Strongest Bangladeshi classes: `PowerTiller` (`0.969`), `Leguna` (`0.926`), `CNG` (`0.913`), `Rickshaw` (`0.902`), `Car` (`0.891`), `Bus` (`0.878`).
   - Hardest classes: `Truck` (`0.420`) and `Pickup` (`0.600`) — visually confused with `Bus`/`Van`/`Car`.
   - Weather breakdown: Clear (`0.7903`) > `Foggy Taton` (`0.6780`) > `rainy` (`0.6004`), honestly quantifying weather degradation.
4. **Stage D — Visual Explainability (XAI #3: Eigen-CAM):**
   - **Eigen-CAM** takes the principal component of YOLO's last backbone feature maps (Layer 22) and draws a heatmap showing *where* the CNN is looking. Our 4-weather grid (`fig04_yolo26s_eigencam_xai_grid.svg`) confirms YOLO focuses cleanly on vehicle bodies even in rain and fog — not random sky or buildings.
5. **How Your Laptop Runs YOLO Without a GPU (`ONNX Runtime`):**
   - Training needs a GPU because backpropagation updates 9.47 million weights thousands of times.
   - **Inference** (just running predictions) only does a single forward pass. We exported `yolo26s_dhaka_best.pt` to **ONNX** (`yolo26s_dhaka_best.onnx`), an optimized CPU runtime graph, so your 8-core Ryzen 7 7735HS runs `251` CCTV frames in **`35.4 seconds`** (`~7.1 FPS`) with sub-pixel identical boxes!

---

## Part 5 — Chapter 4: Tracklets, Human Verification & The Multimodal PCFG ("The Brain")

> [!IMPORTANT]
> **This is the centerpiece of CSE713 (Advanced Syntactic Pattern Recognition).** Understand this section thoroughly — it is what makes your project original!

### Step A: From YOLO Boxes → Raw ByteTrack Tracklets → Your Human-Verified Ground Truth
1. We ran our trained `YOLO26s` + **ByteTrack** (an online multi-object tracker that matches high- and low-confidence boxes frame-to-frame using IoU + Kalman motion) on **6 real 10-FPS clips spanning all 4 Dhaka DMP CCTV cameras**:
   - `ch091_win1_21s` (arterial road)
   - `ch092_win2_0s` & `ch092_win3_11s` (busy intersection)
   - `ch093_win4_361s` & `ch093_win5_666s` (heavy **center metal pole** occlusion!)
   - `part_1` / `ch095` (yellow-box junction)
2. Because real DMP CCTV has NO ground-truth tracking labels, **you manually verified `107` candidate occlusion pairs** across all 6 visual review sheets (`33` confirmed same vehicle, `74` rejected as different vehicles/impostors).
3. We compiled your verified merges into official **MOT 1.1 ground truth (`gt.txt`, `9,870` boxes)** with a strict disjoint-frame check (zero duplicate `(frame, gt_id)` errors!).

### Step B: How the Multimodal PCFG Works (Think of It Like English Grammar!)
In English, a sentence is built hierarchically:
- `Sentence -> Noun_Phrase + Verb_Phrase`
- Every rule in a **Probabilistic Context-Free Grammar (PCFG)** has a probability (e.g., `0.42`).
- **Chomsky Normal Form (CNF)** simply means every grammar rule has either **2 non-terminals** (`A -> B C`) or **1 terminal word** (`A -> word`). Why CNF? Because CNF allows the exact, optimal dynamic-programming **CKY (Cocke-Kasami-Younger) Viterbi parser** to find the highest-probability parse tree in milliseconds!

In our project, every candidate stitch `(Pre-Occlusion Tracklet A -> Post-Occlusion Tracklet B)` is translated into an **8-word multimodal sentence**:

| Position | Slot | Example Tokens | What It Captures |
| :---: | :--- | :--- | :--- |
| 1 | `pre_motion` | `M_STOP`, `M_SLOW`, `M_MED`, `M_FAST` | Speed before disappearing (normalized by box size & FPS) |
| 2 | `gap_dur` | `G_SHORT` (<=0.8s), `G_MED` (<=3s), `G_LONG` (>3s) | How long the vehicle stayed hidden |
| 3 | `occ_type` | `OCC_POLE`, `OCC_VEHICLE`, `OCC_CONGESTION`, `OCC_DET_DROP` | *Why* it disappeared (near `ch093` pole? behind a bus? queue?) |
| 4 | `audio_ctx` | `A_TRAFFIC_HIGH`, `A_TRAFFIC_MOD`, `A_CONSTRUCTION`, `A_AMBIENT`, `A_NEUTRAL` | **Dhaka acoustic context from our 4 kHz RandomForest!** |
| 5 | `kin_fit` | `K_TIGHT` (<=0.38), `K_MODERATE`, `K_LOOSE`, `K_IMPLAUSIBLE` | How closely exit position matches constant/damped velocity prediction |
| 6 | `dir_fit` | `D_ALIGNED`, `D_TURN`, `D_OPPOSITE` | Did it re-emerge in the direction it was driving? |
| 7 | `scale_fit` | `S_MATCH`, `S_SHIFT`, `S_MISMATCH` | Does the bounding box size & aspect ratio match? |
| 8 | `cls_fit` | `C_EXACT`, `C_CONFUSABLE` (e.g., `Car <-> MPV`), `C_MISMATCH` | Same vehicle class or EDA-verified confusable pair? |

**How the PCFG Makes a Decision:**
1. The **CKY Viterbi parser** builds two competing parse trees over the exact same 8 tokens:
   - **`TRACK_STITCH`** — chooses among **3 domain occlusion regimes**:
     - `EP_TRANSIT` (flowing vehicle passing behind a pole or bus → requires `REID_STRONG`)
     - `EP_CONGESTED` (slow/stopped vehicle in loud Dhaka traffic `A_TRAFFIC_HIGH` or `A_CONSTRUCTION` → licenses longer `G_LONG` gaps + `REID_QUEUE`)
     - `EP_FLICKER` (brief `G_SHORT` detector drop)
   - **`FALSE_LINK`** — the competing null hypothesis, which **explicitly includes a Multi-Impersonation rule** (`REID_NULL -> KIN_PHRASE_NULL + APP_PHRASE_GOOD`, i.e., *same class & same box size, but drifted kinematics!*).
2. We compute the **Log-Likelihood Ratio (`LLR`)**:
   $$\text{LLR} = \log P(\text{TRACK\_STITCH} \mid \text{tokens}) - \log P(\text{FALSE\_LINK} \mid \text{tokens})$$
   - Positive `LLR >= threshold` (`1.5` multimodal, `2.0` visual-only) means the evidence strongly favors **same vehicle**.
3. **Worked Whiteboard Example — How the Cocke–Kasami–Younger (`CKY`) Pyramid Parses Stitch `#1` (`Track 21 → Track 32`):**
   - **Row 1 (Leaf rules — 1 token at a time):** `M_SLOW → MOT_QUEUE (-0.87)`, `G_LONG → GAP_QUEUE (-1.07)`, `OCC_CONGESTION → OCC_JAM (-0.80)`, `A_TRAFFIC_HIGH → AUD_CONGESTED (-0.60)`, `K_TIGHT → KIN_RELAXED (-0.42)`, `D_ALIGNED → DIR_QUEUE (-0.44)`, `S_MATCH → SCL_GOOD (-0.42)`, `C_EXACT → CLS_GOOD (-0.23)`.
   - **Row 2 (Binary rules — pairs of 2 tokens):** `PRE_QUEUE (-1.94)`, `CTX_QUEUE (-1.41)`, `KIN_PHRASE_QUEUE (-0.86)`, `APP_PHRASE_GOOD (-0.65)`.
   - **Row 3 (Binary rules — pairs of 4 tokens):** Left half `EP_CONGESTED (-3.35)` (*"slow vehicle hidden in loud congested Dhaka traffic"*) + Right half `REID_QUEUE (-1.51)` (*"physics, direction, size, and class match"*).
   - **Row 4 (Top of pyramid — all 8 tokens):** `TRACK_STITCH` (`log P = -5.88`) vs. competing `FALSE_LINK` (`log P = -7.99`) → `LLR = (-5.88) - (-7.99) = +2.11 >= 1.5` → **STITCH ACCEPTED!** That exact 4-level pyramid *is* the SVG Parse Tree shown in the Web UI.
4. **Resolving "Multi-Impersonation" — Worked Hungarian (`Kuhn–Munkres`) Global Assignment Example:**
   - Suppose two identical bicycles (`Bike A`, `Bike B`) hide behind the pole at the same time and two emerge (`Bike X`, `Bike Y`), with CKY `LLR` scores:

| Pre-Occlusion | Emerged `Bike X` | Emerged `Bike Y` |
| :--- | :---: | :---: |
| **Hidden `Bike A`** | `+3.2` (good match) | `-1.0` (wrong lane) |
| **Hidden `Bike B`** | `+3.5` (slightly higher) | `+2.8` (good match) |

   - **Naive greedy matching** picks the single largest cell first (`Bike B → Bike X = +3.5`), leaving `Bike A` stuck with `-1.0` (broken/lost track, total `+3.5`).
   - **Hungarian (`Kuhn–Munkres`) global assignment** solves the entire matrix at once (with a zero-cost *"don't stitch"* dummy column so bad merges are never forced) and chooses **`Bike A → Bike X (+3.2)` AND `Bike B → Bike Y (+2.8)` = total `+6.0`**, preserving both identities and flagging **`[Multi-Impersonation Resolved]`**!
5. **Learning Grammar Probabilities Without Cheating (Laplace-Smoothed `MLE` + `LOCO-CV`):**
   - Instead of hand-guessing probabilities, we count how often each token appeared in true stitches vs. false links on training cameras using **Maximum Likelihood Estimation (`MLE`)** with **Laplace smoothing (`+0.5`)** so zero-count tokens never produce $\log(0) = -\infty$ (blended `65%` MLE / `35%` domain prior).
   - **4-Fold Leave-One-Camera-Out Cross-Validation (`LOCO-CV`):** Train grammar & threshold on 3 Dhaka cameras → test strictly on the **completely unseen 4th camera**, rotating across all 4 cameras (`ch091`, `ch092`, `ch093`, `ch095`).

### Step C: Understanding Every MOT Evaluation Metric in Plain English
- **IDSW (ID Switches):** Number of times a real vehicle's assigned track ID changed mid-trajectory. **Lower = better.**
- **SameClass_IDSW:** ID switches specifically between vehicles of the same class (our direct "multi-impersonation" metric). **Lower = better.**
- **DetA (Detection Accuracy):** How accurately vehicles were detected frame-by-frame (doesn't change when stitching existing boxes).
- **AssA (Association Accuracy):** How consistently each vehicle kept the **same** ID over its whole lifetime (penalizes BOTH split IDs and wrongful merges!). **Higher = better.**
- **HOTA (Higher Order Tracking Accuracy):** The gold-standard modern MOT metric: $\text{HOTA} = \sqrt{\text{DetA} \times \text{AssA}}$. Balances detection AND identity tracking equally. **Higher = better.**
- **IDF1:** F1-score of identity matching over the full video (how long the tracker stayed locked onto the right ID). **Higher = better.**
- **MOTA:** Classic older metric (`1 - (FN + FP + IDSW)/GT`) — dominated by detection errors, less sensitive to long-term identity swaps than HOTA/IDF1.
- **Stitch F1:** Precision/Recall F1 directly on whether each tracklet merge was a True Positive (`TP`) or a False Merge (`FP`).

### Step D: Our Two Headline Tracking Results (Dhaka LOCO-CV + Zero-Shot External MOT17)

#### Result 1 — Dhaka 4-Fold Leave-One-Camera-Out CV (`6` held-out sequences, `9,870` boxes)
| Method | HOTA (%) | IDF1 (%) | Total IDSW | SameClass IDSW | Stitch TP / FP | Stitch F1 (%) | Runtime |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| Raw ByteTrack (Unstitched) | 96.42 | 94.68 | 32 | 17 | `0 / 0` | 0.0 | `0.1 ms` |
| Kalman Extrapolation | 96.43 | 94.88 | 16 | 8 | `17 / 30` | 39.1 | `7.6 ms` |
| 1st-Order Markov | 96.59 | 94.80 | 21 | 9 | `12 / 6` | 43.6 | `30.2 ms` |
| Trigram (N-Gram) | 96.56 | 94.77 | 20 | 10 | `15 / 14` | 45.5 | `33.1 ms` |
| 3-State HMM (Viterbi) | 96.56 | 94.80 | 21 | 10 | `13 / 10` | 41.9 | `46.1 ms` |
| Multimodal PCFG (Prior Unfitted) | 95.46 | 93.91 | 20 | 11 | `15 / 56` | 27.0 | `135.4 ms` |
| Visual-Only PCFG (LOCO-CV MLE) | 96.15 | 94.68 | 18 | 10 | `17 / 22` | 43.6 | `119.0 ms` |
| **Multimodal PCFG (Ours, LOCO-CV)** | **96.28** | **94.97** | **17** | **9** | **`18 / 19`** | **47.4** | `119.8 ms` |

- **Takeaways to say out loud:**
  1. Our Multimodal PCFG achieved the **#1 highest `IDF1` (`94.97%`)** and **#1 highest `Stitch F1` (`47.4%`)**, cutting total ID switches by **`46.9%` (`32 → 17`)** and same-class ID switches by **`47.1%` (`17 → 9`)**.
  2. **Ablations prove every component mattered:** Learning MLE weights cut false merges by **`66%` (`56 → 19`)** over unfitted priors (`+1.06 pp IDF1`); adding Dhaka audio beat Visual-Only PCFG (`+0.29 pp IDF1`, `+3.8 pp Stitch F1`).
  3. On the hardest heavy-occlusion camera (`ch093` center pole), `ch093_win5` jumped **`HOTA 89.33% → 90.80%`**, **`AssA 79.80% → 82.44%`**, **`IDF1 83.65% → 87.27%`**, cutting IDSW in half (`10 → 5`)!

#### Result 2 — Zero-Shot External Unseen MOT17 Validation (`7` public sequences, `39,539` GT boxes)
To prove generalizability on a dataset our model **never saw during training**, we loaded our Dhaka vehicle PCFG (`dhaka_visual_only_pcfg.json`) **with ZERO retraining and ZERO threshold changes** and ran it on all 7 official public `MOT17-SDP` pedestrian sequences (where **100% of targets have the exact same class** — the ultimate multi-impersonation stress test!):

| Method | HOTA (%) | AssA (%) | IDF1 (%) | Total IDSW | Total Merges |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Raw Base Tracker (Unstitched) | 48.53 | 41.48 | 55.00 | 1,641 | 0 |
| Kalman Extrapolation | 45.03 | 35.98 | 50.73 | 1,456 | 946 |
| 1st-Order Markov | 48.01 | 40.60 | 55.84 | 1,431 | 867 |
| Trigram (N-Gram) | 48.38 | 41.17 | 56.18 | 1,441 | 823 |
| 3-State HMM (Viterbi) | 47.52 | 39.70 | 54.84 | 1,442 | 908 |
| **Dhaka PCFG (Ours, Zero-Shot)** | **50.65** | **45.08** | **59.56** | **1,471** | **431** |

- **Why this result is a slam dunk:**
  - Every flat baseline (`Kalman`, `Markov`, `Trigram`, `HMM`) **hurt HOTA** because they over-merged dense same-class pedestrians (`823–946` merges!).
  - Our Dhaka-trained PCFG was the **ONLY stitcher to improve HOTA (`+2.12 pp`, paired *t*-test `p = 0.00178`)** and **IDF1 (`+4.56 pp`, `p = 0.00131`)**, improving on **7 out of 7 unseen sequences** (exact Wilcoxon `p = 0.01562`), beating Kalman by **`+5.62 pp HOTA` (`p = 0.0216`)** and HMM by **`+3.13 pp HOTA` (`p = 0.0295`)**!

---

## Part 6 — Screen-by-Screen Walkthrough of the Web UI (`http://127.0.0.1:8765`)

Open **`http://127.0.0.1:8765`** right now and read along with every element on screen:

### Top Bar & 3 Tabs
- **Tab 1 (`1. Live Demo & XAI Inspector`):** Inspect finished runs, watch the side-by-side comparison video, inspect acoustic context, and click CKY parse trees.
- **Tab 2 (`2. Run Pipeline Live`):** Run the system live on any Dhaka CCTV clip (or upload a new video + audio), switch between Dhaka Traffic / Construction / Ambient / **Silent CCTV (Visual-Only Fallback)**, and watch live stage-by-stage logs.
- **Tab 3 (`3. Flowchart & Benchmarks`):** Full-resolution scalable vector SVG figures (Methodology Flowchart, 4-Fold Dhaka LOCO-CV, Per-Camera IDSW, Zero-Shot External MOT17, YOLO26s Eigen-CAM).

### Explaining Every Element on Tab 1 (`ch093_win5_pole_occlusion_showcase`)
1. **The 4 KPI Cards at the Top:**
   - **Track Consolidation `48 → 45` (`3 calibrated PCFG stitches`):** Raw ByteTrack created `48` separate track IDs across this 25-second clip because vehicles broke behind the pole/bus. Our calibrated PCFG merged `3` high-confidence broken pairs back together, reducing fragmented IDs to `45`.
   - **Multi-Impersonation (`0 Resolved` on showcase / `1 Resolved` on `ch093_win5_aligned_cpu_verify`):** Counts how many stitches faced $\ge 2$ competing same-class candidates simultaneously and had to be disambiguated by Hungarian global assignment.
   - **MOT Quality (HOTA) `89.33% → 90.94%`:** Shows exact quantitative tracking gain against your human-verified ground truth (`Δ HOTA +1.61 pp`, `IDF1 83.65% → 87.27%`, `IDSW 10 → 8`).
   - **PCFG Stitch Latency `83.7 ms`:** Our entire CKY grammar parsing + Hungarian global assignment took **less than 0.09 seconds** for the whole 25-second video! (The rest of the `27.4 s` was decoding `.m4a` audio + transcoding H.264 video for the browser.)
2. **The Side-by-Side Video (`BEFORE` vs. `AFTER`):**
   - **Left half (`BEFORE: Raw ByteTrack`):** Plain detector + tracker with NO stitching. Pause at **`0:10` (Frame 110)**: notice the top-right bicycle has already lost its original ID and is labeled **`ID:32 Bicycle`**, while the white MPV and bicycle next to the bus completely vanished!
   - **Right half (`AFTER: Calibrated PCFG | Audio: A_TRAFFIC_HIGH (0.94) | Stitches: 3`):** Look at the exact same Frame 110:
     - The top-right bicycle is **restored to its original `ID:21 Bicycle`** (stitch `#1: ID 21 -> ID 32`)!
     - Bright **cyan boxes labeled `[OCC-STITCH]`** (like `ID:70 MPV [OCC-STITCH]`, `ID:68 Bicycle [OCC-STITCH]`, `ID:5 Motorbike [OCC-STITCH]`) show **linearly bridged occlusion frames** where the object was temporarily hidden/dropped but kept continuously tracked across the gap!
   - Use **`0.5x Slow-Mo`** during your live demo so your faculty can easily see vehicles keep their IDs across the pole!
3. **The Red Bar Underneath (`4 kHz Dhaka Acoustic Context Timeline`):**
   - Shows the live predictions of our trained `RandomForest` audio model on real Dhaka `.m4a` traffic recordings every 5 seconds (`TRAFFIC_HIGH`, `94%–98%` confidence). Clicking any block jumps the video right to that timestamp!
4. **Syntactic XAI Section (`CKY Derivation Parse Trees`):**
   - On the left are the **3 Stitch Cards** (e.g., `#1: ID 21 (Bicycle) -> ID 32 | LLR +2.11 | EP_CONGESTED`). Clicking **`Jump 4.3s`** jumps the video straight to the exact moment that bicycle got occluded!
   - On the right is the **SVG CKY Parse Tree** — how to read it from **bottom to top**:
     - **Yellow/Purple leaves at bottom:** The 8 observed multimodal tokens (e.g., `M_SLOW`, `G_LONG`, `OCC_CONGESTION`, purple **`A_TRAFFIC_HIGH`**, `K_TIGHT`, `D_ALIGNED`, `S_MATCH`, `C_EXACT`).
     - **Green left branch (`EP_CONGESTED`):** Groups motion + gap + occlusion cause + Dhaka audio into a recognized occlusion episode ("slow vehicle hidden in loud congested Dhaka traffic").
     - **Orange right branch (`REID_QUEUE`):** Groups kinematic fit + heading alignment + box scale + class match into re-identification proof ("re-emerged where physics expected, same direction, same size, exact same class").
     - **Blue root (`TRACK_STITCH`):** Combines both branches into a verified stitch with `LLR > +1.5`, proving why `TRACK_STITCH` mathematically beat `FALSE_LINK`!
5. **Bottom Tables (MOT Ground Truth & Stage Telemetry):**
   - Left table compares Raw ByteTrack, Calibrated PCFG, Kalman, Markov, N-Gram, and HMM on this exact clip.
   - Right table proves where every millisecond of runtime was spent (`Stage 3 PCFG` is ~`84 ms`, proving our syntactic layer adds virtually zero overhead!).

### Your Ready-to-Use 2-Minute Live Demo Script
> *"Sir, this is our live web studio running completely offline on my laptop CPU with no GPU. On Tab 1, the left video is standard YOLO26s + ByteTrack on real Dhaka `ch093` CCTV with a large metal pole blocking traffic; the right video is our calibrated Multimodal PCFG. If I pause at 10 seconds, ByteTrack drops the white MPV and breaks the top-right bicycle from ID 21 into ID 32. Our system sees loud Dhaka traffic audio (`A_TRAFFIC_HIGH`, 94% confidence from our 4 kHz RandomForest), parses the 8-token occlusion sentence using CKY Viterbi parsing, and stitches ID 21 back together — lifting HOTA from 89.33% to 90.94% and IDF1 from 83.65% to 87.27% in just 84 milliseconds. Clicking any stitch card renders its exact vector CKY parse tree so every tracking decision is fully explainable. And in Tab 2, I can switch audio to Silent CCTV to demonstrate automatic Visual-Only fallback, or run the full YOLO + ONNX + PCFG pipeline on any clip live."*

---

## Part 7 — Complete Jargon Cheat-Sheet (One-Line Plain-English Definitions)

| Term / Acronym | Plain-English Meaning |
| :--- | :--- |
| **EDA** | Exploratory Data Analysis — auditing data quality, distributions, leakage, and domain shift *before* training models. |
| **pHash** | Perceptual Hash — a visual fingerprint of an image used to group near-duplicate frames so they don't leak across train/test splits. |
| **PSI / JSD** | Population Stability Index / Jensen-Shannon Divergence — statistical measures of how much two datasets differ (`PSI > 0.25` = big shift). |
| **PCA / t-SNE / UMAP** | Dimensionality reduction tools that compress high-dimensional image/audio features into 2D plots (PCA = linear; t-SNE/UMAP = non-linear). |
| **Butterworth 4 kHz Low-Pass** | A smooth audio filter that cuts off frequencies above 4,000 Hz so our classifier cannot cheat using Dhaka's 4.5 kHz recording artifact. |
| **MFCC** | Mel-Frequency Cepstral Coefficients — standard audio features mimicking how the human ear hears sound texture/timbre. |
| **SHAP / LIME** | Explainable AI (XAI) methods showing which features drove a model's prediction (SHAP = whole dataset; LIME = one single clip). |
| **YOLO26s** | You Only Look Once v26 (small) — fast real-time object detector (`19.4 MB`, 17 Dhaka vehicle classes). |
| **ONNX Runtime** | Cross-platform optimized inference engine allowing our trained PyTorch YOLO model to run fast on CPU without a GPU. |
| **Eigen-CAM** | Visual XAI heatmap using the principal component of CNN activations to show which pixels YOLO looked at. |
| **ByteTrack** | Fast frame-by-frame tracker that associates both high- and low-confidence YOLO detections into tracklets. |
| **Tracklet** | A short, unbroken track fragment of a vehicle before or after an occlusion causes its ID to break. |
| **MOT 1.1 / CVAT** | Standard comma-separated tracking file format (`frame, id, x, y, w, h, conf, class, vis`) used by the CVAT annotation tool. |
| **Multi-Impersonation** | When $\ge 2$ visually identical same-class vehicles occlude near each other and risk swapping identities. |
| **PCFG / CNF** | Probabilistic Context-Free Grammar in Chomsky Normal Form — formal hierarchical rules with probabilities (`A -> B C` or `A -> token`). |
| **CKY Viterbi Parsing** | Bottom-up dynamic programming algorithm that finds the single highest-probability parse tree for a token sequence under a CNF PCFG. |
| **LLR** | Log-Likelihood Ratio: $\log P(\text{TRACK\_STITCH}) - \log P(\text{FALSE\_LINK})$. Positive = same vehicle; negative = unrelated. |
| **Laplace-Smoothed MLE** | Learning rule probabilities by counting occurrences in training data + adding a small smoothing constant (`0.5`) so unseen tokens never have 0 probability. |
| **Hungarian Assignment** | Exact Kuhn-Munkres bipartite matching algorithm ensuring global conflict-free 1-to-1 stitching (stops two vehicles stealing one ID). |
| **HOTA / DetA / AssA / IDF1 / IDSW** | Multi-object tracking metrics: `HOTA` = overall balanced score ($\sqrt{\text{DetA}\times\text{AssA}}$), `AssA` & `IDF1` = identity consistency, `IDSW` = ID switches (lower is better). |
| **LOCO-CV** | Leave-One-Camera-Out Cross-Validation — train on 3 cameras, test on the unseen 4th camera, rotate across all 4 cameras. |
| **Zero-Shot External Validation** | Taking a model trained ONLY on Dhaka data and testing it untouched on a brand-new external dataset (`ESC-50` audio, `MOT17` tracking). |
| **95% CI & *p*-value** | 95% Confidence Interval (uncertainty range around a mean) and *p*-value (`< 0.05` = unlikely to be random luck). |

---

## Part 8 — 15 Tough Faculty Viva Questions & Model Answers

### Q1. "Wait — why is this a *Syntactic Pattern Recognition* project and not just another YOLO deep learning project?"
> **Model Answer:** YOLO and our audio RandomForest are only the *front-end symbolizers* that extract noisy detections and sound context. The actual core contribution is a **formal Chomsky Normal Form Probabilistic Context-Free Grammar (PCFG)** parsed via **bottom-up CKY Viterbi parsing**, which models occlusions hierarchically (`Episode + Re-ID Evidence`) instead of as flat pairwise heuristics, and outputs an explicit syntactic derivation tree for every tracking decision.

### Q2. "On the sheet I wrote *'multi impersonation?'* — what does that mean and how did your system solve it?"
> **Model Answer:** Multi-impersonation happens when two or more vehicles of the **same class** (e.g., two bicycles or two green CNGs) enter an occlusion zone together and risk swapping identities when they emerge. First, our EDA quantified that `25.0%` of overlapping vehicle pairs in Bangladesh are same-class overlaps. Second, our PCFG's `FALSE_LINK` grammar explicitly models impostors (`KIN_PHRASE_NULL + APP_PHRASE_GOOD` — identical class & size, wrong kinematics). Third, we solve all candidate matches simultaneously with **exact Hungarian (Kuhn-Munkres) bipartite assignment** instead of greedy matching. Finally, we stress-tested this zero-shot on **MOT17** where **100% of targets share one class (`pedestrian`)**: every flat baseline degraded HOTA from same-class over-merging, while our PCFG was the only method to improve HOTA (`+2.12 pp, p = 0.0018`) and IDF1 (`+4.56 pp, p = 0.0013`).

### Q3. "Wait — in your Web UI on `ch093_win5`, Kalman got `94.29%` HOTA while your PCFG got `90.94%`. Doesn't that mean Kalman is better?"
> **Model Answer:** Great catch, Sir — that actually illustrates the exact precision-vs-aggression trade-off! On one single clip with mostly straight-line motion (`ch093_win5`), aggressive Kalman extrapolation happened to score well. **However**, across all 6 Dhaka LOCO-CV clips, Kalman made **`30` false merges** (`Stitch F1 = 39.1%`) vs. our PCFG's **`19` false merges** (`#1 Stitch F1 = 47.4%`, `#1 IDF1 = 94.97%`). And when we tested zero-shot on crowded **MOT17**, Kalman's reckless merging (`946` merges) **crashed HOTA by `-3.50 pp`** (`48.53% -> 45.03%`), whereas our PCFG beat Kalman by **`+5.62 pp HOTA` (`p = 0.0216`)** and **`+8.83 pp IDF1` (`p = 0.0446`)**!

### Q4. "Your DMP CCTV videos had silent audio! Isn't pairing `NoisySoundBD` audio with them artificial?"
> **Model Answer:** We explicitly audited the DMP MP4 streams in EDA (`-160 dBFS` digital silence on `ch093`/`ch095`, `-53 dBFS` noise floor on `ch091`/`ch092`) and documented this transparently as a dataset limitation. Because our goal was a functional end-to-end multimodal methodology for Bangladeshi streets, we trained the acoustic branch on real Dhaka street audio (`NoisySoundBD`), validated it zero-shot on `ESC-50`, demonstrated graceful **Visual-Only fallback** when a camera is silent, and proved via ablation that adding Dhaka acoustic context improves LOCO-CV `IDF1` (`+0.29 pp`) and `Stitch F1` (`+3.8 pp`) over Visual-Only PCFG. On real CCTV setups with working roadside microphones, the exact same pipeline decodes embedded video audio automatically.

### Q5. "Why did you put a 4 kHz low-pass filter on the audio? Doesn't throwing away frequencies above 4 kHz hurt accuracy?"
> **Model Answer:** On Dhaka `NoisySoundBD` alone, unfiltered 11 kHz actually looked slightly higher (`0.865` vs `0.854` test F1) — **because it was cheating!** Our EDA mel-spectrograms revealed that Dhaka traffic recordings had a hardware bandwidth cutoff around 4.5 kHz while construction clips went up to 11 kHz. When we tested both models on unseen external **`ESC-50`**, the 4 kHz filtered model beat the unfiltered model by **`+4.09 pp` AUC (`0.7308` vs `0.6899`)** and **`+7.00 pp` F1 (`0.5641` vs `0.4941`)**, proving the filter eliminated shortcut learning and improved true generalizability.

### Q6. "How did you prevent data leakage across your 3 different training stages?"
> **Model Answer:** Every stage used domain-appropriate grouped splitting:
> 1. **YOLO (`ODS_New`):** Grouped near-duplicate scenes using **pHash** (`6,862` groups, `0` shared scenes across splits, `PSI <= 0.0108`).
> 2. **Audio (`NoisySoundBD`):** Grouped clips by **temporal recording session blocks** (`PSI <= 0.00014`).
> 3. **PCFG (`DMP_Videos`):** Strict **4-Fold Leave-One-Camera-Out CV (`LOCO-CV`)** — MLE probabilities and LLR thresholds were fit strictly on 3 cameras and tested on the unseen 4th camera.

### Q7. "Why didn't you just use DeepSORT or a deep Re-ID CNN instead of PCFG?"
> **Model Answer:** Appearance-based Re-ID CNNs struggle heavily on compressed low-angle/high-angle Dhaka CCTV where many CNGs, rickshaws, and buses look visually identical (same green/yellow paint) and shift dramatically across weather/lighting (`Contrast PSI = 9.62`). Moreover, a Re-ID CNN is a black box. Our PCFG requires only `~100 ms` on CPU (no second GPU network), explicitly handles same-class multi-impersonation via hierarchical kinematic + acoustic syntax, and gives full human-auditable parse trees. Even better, in future work a Re-ID similarity token (`APP_SIM_HIGH/LOW`) can plug straight into our PCFG as a 9th terminal!

### Q8. "Why did YOLO's performance drop in rain (`0.600`) and fog (`0.678`) compared to clear weather (`0.790`)?"
> **Model Answer:** First, clear images make up `83.8%` of `ODS_New`, whereas rain (`8.4%`) and fog (`7.8%`) are minority subsets with low contrast, motion blur, and windshield droplets. Stratifying our untouched held-out test set by weather (`2,319` clear, `211` rainy, `70` foggy) lets us report honest failure modes rather than hiding them inside an overall average — and confirms why weather-aware augmentation and temporal PCFG stitching (which bridges missed rainy/foggy frames!) are necessary.

### Q9. "Why did you choose `YOLO26s` CCTV-aug for 5-fold CV when `YOLO26s` default scored slightly higher on Fold 0 (`0.7787` vs `0.7651`)?"
> **Model Answer:** Two reasons: (1) A paired *t*-test across the 17 classes showed `p = 0.1027` — no statistically significant drop on clean `ODS_New`; and (2) our EDA proved massive visual shift between `ODS_New` and real `DMP_Videos` CCTV (`Contrast PSI = 9.62`, `Saturation PSI = 8.01`). CCTV-adapted HSV/erasing augmentation acts as domain regularization so the detector transfers cleanly onto washed-out Dhaka CCTV frames.

### Q10. "Explain how you got tracking ground truth for Dhaka CCTV if DMP videos had no labels."
> **Model Answer:** We ran our trained `YOLO26s + ByteTrack` on 6 high-activity 25–30s clips nominated by EDA across all 4 cameras (`ch091`, `ch092`, `ch093`, `ch095`), generated interactive visual side-by-side crop review sheets of all `107` candidate occlusion breaks, manually inspected and labeled every pair (`33` true re-IDs, `74` false links), and compiled them into disjoint-frame-verified **CVAT `MOT 1.1` ground truth (`9,870` boxes)**.

### Q11. "Why did `Prior Unfitted PCFG` perform worse (`93.91%` IDF1, `56` false merges) than your calibrated PCFG (`94.97%` IDF1, `19` false merges)?"
> **Model Answer:** Hand-crafted prior probabilities were too optimistic on ambiguous distractors, causing `56` false merges. Adding full-vocabulary **Laplace-smoothed MLE learning** over hard-negative occlusion distractors (`norm_err <= 2.5`) inside the 3 training cameras taught the `FALSE_LINK` branch what real Dhaka false links look like, cutting false merges by **66%** (`56 → 19`) and boosting HOTA (`+0.82 pp`) and IDF1 (`+1.06 pp`) on unseen cameras.

### Q12. "Wait — why were your Dhaka LOCO-CV *p*-values (e.g., `p = 0.08` for IDSW) not `< 0.05`, while your MOT17 *p*-values were `p = 0.001`?"
> **Model Answer:** Pure statistical power (`n` sample size and baseline ceiling)! On Dhaka, we had `6` clips where `ch091` had only `1` total IDSW and `ch095` had `2` (Raw ByteTrack was already at `96.4%` HOTA), leaving very small variance across 6 sequences. On the larger, much harder external **MOT17** benchmark (`7` sequences, `39,539` boxes, `1,641` raw ID switches), the exact same Dhaka-trained PCFG improved **7 out of 7 sequences**, achieving high statistical significance (`HOTA p = 0.00178`, `IDF1 p = 0.00131`, `IDSW t-test p = 0.00108`, `Wilcoxon p = 0.01562`).

### Q13. "How many Explainable AI (XAI) methods do you have, and what does each explain?"
> **Model Answer:** **Four distinct XAI methods** spanning all three modalities:
> 1. **SHAP** — Global feature attribution for the 4 kHz audio RandomForest.
> 2. **LIME** — Local per-clip explanation for individual Dhaka audio predictions.
> 3. **Eigen-CAM** — Pixel-level visual saliency heatmaps for `YOLO26s` across clear, rainy, and foggy scenes.
> 4. **CKY Derivation Parse Trees (Vector SVG)** — Formal syntactic proof explaining every accepted occlusion stitch.

### Q14. "What happens if a real CCTV camera has no microphone or drops corrupt frames?"
> **Model Answer:** Our unified pipeline (`pipeline/engine.py`, shown in our ANSI/ISO Methodology Flowchart) has explicit error handling and zero dead ends: corrupt/EOF frames cleanly exit the tracking loop and finalize collected tracklets, and silent/missing audio streams automatically trigger a logged fallback to **`dhaka_visual_only_pcfg.json`** (`A_NEUTRAL`) without crashing.

### Q15. "What are the honest limitations and ethical considerations (FAIR / CARE / EU AI Ethics) of your work?"
> **Model Answer:**
> - **Limitations:** DMP videos lacked native synchronized street audio; 6 Dhaka clips is a compact annotated benchmark (mitigated by 4-fold LOCO-CV + 7-sequence external MOT17 validation); rainy/foggy detection recall needs dedicated adverse-weather data; PCFG currently uses bounding-box kinematics + class rather than appearance embeddings.
> - **Ethics & Privacy:** Public traffic CCTV can capture faces and license plates; our system only outputs **anonymous vehicle class IDs and bounding-box coordinates** (zero facial recognition, zero license-plate OCR, zero biometric tracking) and respects **FAIR** (versioned public GitHub code, standard MOT 1.1 / JSON / SVG formats, documented provenance) and **CARE** (community-beneficial Dhaka traffic management without surveillance misuse).
