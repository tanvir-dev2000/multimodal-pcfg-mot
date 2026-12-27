# Spoken Presentation Script + "How We Did It" Guide — Canva EDA Deck (`DAHe0QU5tv8`)
**Deck:** *Exploratory Data Analysis — Dhaka Traffic Images, CCTV & Audio (CSE713)*  
**Presenter:** Tanvir Rahman (`1000065114`, Group 11)  
**Target Delivery Time:** ~8–9 minutes (~40 seconds per slide, natural academic tone)

> **How to use this sheet on your phone:**  
> - Read the **Spoken Script** (quoted text) while presenting each slide.  
> - Check the **How we did it** box directly underneath each slide so if your faculty interrupts and asks *"Wait — how did you actually compute/do that?"*, you have the exact step-by-step method ready immediately.

---

### Slide 1 — Title Slide: *Dhaka Traffic Data: Exploratory Data Analysis* (~30 sec)
> "Assalamu Alaikum / Good afternoon everyone, and thank you Sir. I am Tanvir Rahman from Group 11. Today I will walk you through the Exploratory Data Analysis for our CSE713 project on Dhaka traffic tracking using Probabilistic Context-Free Grammars.
>
> Before building any machine learning model, we audited three distinct datasets side by side: 17,326 Bangladeshi road images containing over 81,000 labeled vehicles across 17 classes, 5 Full-HD Dhaka Metropolitan Police CCTV videos totaling 87 minutes across 4 cameras, and 775 Dhaka street audio clips paired with 240 global audio clips from ESC-50 for external comparison."

- **How we did it:** We built a single reproducible Python notebook (`CSE713_EDA.ipynb`) and ran it end-to-end on Google Colab (T4 GPU), loading raw `ODS_New` images and YOLO `.txt` labels, raw `DMP_Videos` MP4s, `NoisySoundBD` `.m4a` audio + `.json` metadata, and external `ESC-50` `.wav` files directly from Google Drive, exporting all 13 vector SVG/PDF figures and 20 CSV audit tables automatically.

---

### Slide 2 — Project Overview: *Data Inspection* (~40 sec)
> "So why did we spend time on Exploratory Data Analysis before jumping straight into training? Think of it like checking a textbook for typos and missing pages before studying from it. If your raw labels are broken or your training and test photos overlap, your accuracy numbers cannot be trusted.
>
> Here is how our three data sources connect to our project goal:
> First, `ODS_New` gives us Bangladeshi road vehicles — like Rickshaws, CNGs, and Easybikes — that standard pretrained foreign models miss.
> Second, the DMP CCTV videos show real Dhaka intersections where trackers lose vehicles behind buses or poles.
> And third, `NoisySoundBD` adds local street sound — traffic, construction, and ambient noise.
>
> Our goal is to convert vehicle motion and street sound into discrete symbols, and then use formal grammar rules — a Probabilistic Context-Free Grammar — to reconnect broken vehicle tracks after occlusions."

- **How we did it:** We structured the EDA into three synchronized tracks — Vision (`ODS_New`), Target CCTV (`DMP_Videos`), and Audio (`NoisySoundBD` + `ESC-50`) — performing auditing **before, during, and after cleaning**, then cross-comparing datasets quantitatively so every downstream training choice was backed by data rather than guesswork.

---

### Slide 3 — Label Cleaning (`ODS_New`): *Before and After* (~40 sec)
> "Starting with the road image dataset `ODS_New`, we wrote an automated Python audit script to inspect every single photo and bounding-box file before touching any model.
>
> Good thing we did, because we caught three concrete bugs immediately. First, 1,324 bounding boxes actually spilled outside the edges of the image — some by over 23 percent. Second, there were 20 invalid coordinate rows. And third, the class list had a hidden tab character right after the word `Pickup`, which would have caused string-matching errors later.
>
> After clipping out-of-bounds boxes back inside the image frame and dropping the 20 malformed rows, we verified 81,542 clean boxes, zero out-of-bounds errors, and zero corrupt photos across all 17,326 images."

- **How we did it:**
  1. Opened every image with OpenCV (`cv2.imread`) to verify valid pixel dimensions (`0` corrupt images).
  2. Parsed every YOLO label line (`class_id, cx, cy, w, h`), converted center-width-height to corners `(x1, y1, x2, y2)`, and flagged any coordinate `< 0.0` or `> 1.0`.
  3. Clipped valid spilled boxes to `[0.0, 1.0]`, recomputed `(cx, cy, w, h)`, removed the `20` degenerate rows (zero/negative width or height), stripped whitespace from `classes.txt` (`'Pickup\t'` → `'Pickup'`), saved `labels_cleaned.zip`, and re-ran the exact same audit script to prove `0` remaining errors.

---

### Slide 4 — Class Balance & Weather Subsets: *Vehicles in Our Data* (~45 sec)
> "Next, we checked *what* is actually inside those 17,326 images.
>
> First, the dataset is heavily imbalanced — a 10.7-to-1 ratio between the most common and rarest vehicle types. Just four classes — Rickshaw, Car, Pedestrian, and CNG — make up 53 percent of all boxes, while Wheelbarrow is only 1.3 percent. That tells us we must report per-class metrics, not just one overall score, and stratify every split so rare vehicles appear fairly in both training and testing.
>
> Second, by parsing the original dataset filenames, we discovered four distinct weather and source subsets: clear numeric photos, rainy scenes, and two foggy sets (`Foggy_Image` and `Foggy Taton`). Notice the heavy skew — `Foggy_Image` is 66.3 percent trucks compared to 2.9 percent normally, and measuring Laplacian blur showed fog drops image sharpness three to five times. Knowing this upfront keeps us from misreading weather results later."

- **How we did it:**
  1. Grouped all `17,326` image stems using a regular expression (`classify_source_group`) on the original Kaggle filenames: plain digits (`1.jpg`…`14521.jpg` → `numeric`), `rainy*.jpg`, `Foggy_Image*.jpg`, and `Foggy Taton (*.jpg)`.
  2. Tabulated class frequencies across all `81,542` cleaned boxes (ratio = `max class / min class = 10.69x`).
  3. Measured per-image sharpness using **Laplacian variance** (`cv2.Laplacian(gray, cv2.CV_64F).var()`) — lower variance means blurrier/foggier images, confirming fog drops sharpness `3x–5x`.

---

### Slide 5 — Occlusion Analysis: *Vehicle Overlap & Same-Class Ambiguity* (~45 sec)
> "Since our project focuses on occlusion-robust tracking, we measured how often vehicles overlap on Bangladeshi roads by computing pairwise Intersection over Union — or IoU — between every pair of bounding boxes inside each image.
>
> Across 431 crowded images, we found 520 heavily overlapping pairs with IoU above 0.3.
>
> The key finding is that exactly 25 percent — 130 pairs — are *same-class* overlaps: two cars overlapping, two motorbikes, two rickshaws, or two buses. That creates what we call 'multi-impersonation': when two identical-looking vehicles cross behind an obstacle, a tracker easily mixes up their IDs. We also saw 123 Car-versus-MPV overlaps, showing human label ambiguity between similar body shapes.
>
> This directly motivates our motion grammar — when identical CNGs or rickshaws cross, their motion sequence and kinematics help tell them apart."

- **How we did it:**
  1. For each of the `17,326` images, looped over all pairs of ground-truth boxes `(box_i, box_j)` and computed exact **Intersection over Union (`IoU = intersection_area / union_area`)**.
  2. Filtered every pair with `IoU > 0.30` (`520` pairs across `431` images).
  3. Aggregated those pairs into a **17×17 class-by-class occlusion matrix**: summing the main diagonal gave the `130` (`25.0%`) same-class overlaps (`Car–Car 26`, `Motorbike–Motorbike 20`, `Rickshaw–Rickshaw 15`, `Bus–Bus 15`), and checking the largest off-diagonal cell uncovered `123` `Car–MPV` overlaps — which we later encoded directly as confusable-class groups in our PCFG.

---

### Slide 6 — Dataset Splitting: *Preventing Frame Leakage* (~45 sec)
> "One of the biggest hidden traps in road datasets is frame leakage. Consecutive images from the same road recording look almost identical. With a random split, Frame 100 goes into training and Frame 101 goes into testing, giving fake inflated accuracy.
>
> To prevent that completely, we computed a 64-bit Perceptual Hash — `pHash` — for every photo, giving each image a short visual fingerprint. Measuring Hamming distances between consecutive photos showed a natural valley at distance 26, which grouped all 17,326 photos into 6,862 distinct scene groups.
>
> We then split strictly by scene group — keeping every burst of similar frames together — into a 15 percent untouched held-out test set of 2,601 images, and 5 balanced cross-validation folds of about 2,945 images each. That gave us zero shared fingerprints between train and test while keeping the class mix nearly identical across every fold, with Population Stability Index under 0.011."

- **How we did it:**
  1. Computed a **64-bit Discrete Cosine Transform (DCT) Perceptual Hash (`pHash`)** for every grayscale image (`compute_phash_64`, stored as a 16-character hex fingerprint).
  2. Sorted images by index within each source group (`numeric`, `rainy`, `Foggy_Image`, `Foggy Taton`) and computed the **bit-level Hamming distance** between consecutive frames.
  3. Plotted the distance histogram, saw a clean valley at `distance = 26` separating continuous frames from scene cuts, and merged connected/consecutive similar images into `6,862` leak-free scene groups.
  4. Assigned whole scene groups via **stratified group partitioning** into `test` (`15.01%`) + `fold_0..fold_4` (`17.00%` each), then verified `0` overlapping pHashes between test and train/val and class `PSI <= 0.0108` / `JSD <= 0.00194`.

---

### Slide 7 — DMP CCTV Footage: *Overview of the 5 Clips* (~40 sec)
> "Now let's look at our real-world testing footage: the 5 Dhaka Metropolitan Police CCTV videos. We scanned all five with OpenCV and FFprobe — they are Full HD 1920 by 1080 H.264, totaling 87.3 minutes across 4 street cameras.
>
> Each camera tests a different challenge:
> - `ch091` is a crowded bus stop.
> - `ch092` has heavy sun glare and haze washing out colors.
> - `ch093` runs at 50 frames per second and has a large vertical metal pole cutting across moving traffic — making it an ideal real-world occlusion test case.
> - And `ch095` is a 71-minute wide yellow-box intersection with the highest motion energy at 26.5.
>
> By scoring motion activity across sliding 25-second windows, we automatically shortlisted 7 busy 25-second clips across all four cameras for manual track verification."

- **How we did it:**
  1. Extracted technical metadata (resolution, FPS, codec, total frames, duration) using `cv2.VideoCapture` and `ffprobe`.
  2. Sampled frames across every video to compute mean brightness, background stability (median frame-to-median-background correlation), and **motion energy** (mean absolute pixel difference between consecutive sampled frames).
  3. Ran a sliding 25-second window over the motion-energy timeline of each video to pick the busiest non-overlapping traffic segments (`12_dmp_candidate_cvat_clips.csv`) objectively, instead of hand-picking cherry-picked moments.

---

### Slide 8 — Visual Domain Shift: *Measuring the Domain Gap* (~50 sec)
> "A natural question is: if we train our detector on `ODS_New` road photos, how different is it from real DMP CCTV? To test that mathematically, we extracted 8 visual statistics — brightness, contrast, HSV saturation, RGB means, sharpness, and edge density — from both datasets and compared them using two distribution-shift metrics.
>
> First, Population Stability Index — PSI — where anything over 0.25 signals a major shift. Second, Jensen-Shannon Divergence — JSD — which runs from 0 for identical distributions to 1 for completely different ones.
>
> *(Point to chart)* The domain gap is huge, with every Kolmogorov-Smirnov p-value below 10 to the minus 28. Contrast has a PSI of 9.62 and Color Saturation has a PSI of 8.01. Sun-glare camera `ch092` shifts the most at a mean PSI of 8.36.
>
> Practically, this tells us to add stronger HSV saturation, brightness, and contrast data augmentation during YOLO training so the detector adapts to hazy, washed-out CCTV lighting."

- **How we did it:**
  1. Computed 8 image-quality statistics for every `ODS_New` image and 581 sampled `DMP_Videos` frames (OpenCV grayscale brightness/contrast std, HSV saturation mean, R/G/B channel means, Laplacian sharpness, and Canny edge density).
  2. Binned each feature into 10 quantile bins defined on `ODS_New` to compute **PSI** ($\sum (p_i - q_i) \ln(p_i / q_i)$) and **JSD** (`scipy.spatial.distance.jensenshannon`), plus ran two-sample **Kolmogorov–Smirnov (`KS`) tests** (`scipy.stats.ks_2samp`) and **bootstrap resampling** for 95% confidence intervals.

---

### Slide 9 — 2D Feature Embeddings: *PCA, t-SNE & UMAP Maps* (~40 sec)
> "To verify that domain gap visually, we passed sampled images from both datasets through a pretrained ResNet-18 neural network to get a 512-number visual embedding for each frame, then projected those 512 numbers down to 2D using one linear method — PCA — and two non-linear methods — t-SNE and UMAP.
>
> Each dot is one image; nearby dots look visually similar. In t-SNE and UMAP, each DMP CCTV camera — `ch091`, `ch092`, `ch093`, and `ch095` — forms its own tight island separated from `ODS_New`. `ch095` sits closest to clear training frames, while `ODS:Foggy_Image` floats on its own because of its 66 percent truck skew. This visually confirms the domain shift we measured with PSI."

- **How we did it:**
  1. Loaded a pretrained PyTorch **`ResNet-18`** model, removed its final classification layer so it outputs a 512-dimensional visual feature vector per resized `224×224` image/frame.
  2. Standardized the 512-D embeddings (`StandardScaler`) and reduced them to 2D using **`scikit-learn` `PCA(n_components=2)`** (linear projection), **`TSNE`** (non-linear neighborhood projection), and **`umap-learn` `UMAP`** (non-linear manifold projection), coloring points by dataset/camera source.

---

### Slide 10 — Audio Modality: *CCTV Audio Check & Dhaka Recordings* (~45 sec)
> "Next, we audited the audio modality.
>
> First, we probed the embedded audio tracks inside all 5 DMP CCTV MP4 files using FFmpeg and computed their Root Mean Square loudness in decibels relative to full scale — `dBFS`, where 0 is maximum loudness. It turned out `ch093` and `ch095` are pure digital silence at minus 160 dBFS, while `ch091` and `ch092` have only quiet static noise around minus 50 dBFS.
>
> To build a functional Dhaka multimodal pipeline, we brought in `NoisySoundBD` — 775 geotagged Dhaka street clips across construction, traffic, and miscellaneous ambient sound. Decoding every clip with Librosa showed clean separation right away: traffic and construction are about 13 decibels louder than misc, and construction noise has roughly twice the average pitch of traffic — 3,320 Hertz versus 1,633 Hertz."

- **How we did it:**
  1. Used `ffprobe` to verify stream metadata (`8 kHz mono AAC`) inside all 5 DMP MP4s, then decoded audio tracks via `ffmpeg` into raw float32 waveforms and calculated loudness as $\text{RMS}_{\text{dBFS}} = 20 \log_{10}(\sqrt{\text{mean}(y^2)})$ (confirming peak amplitude `0.0` / `-160 dBFS` on `ch093`/`ch095`).
  2. Decoded all `775` Dhaka `NoisySoundBD` `.m4a` files via `ffmpeg` → `librosa` at `22,050 Hz` mono, parsed their companion `.json` sidecars for GPS and severity tags, and computed RMS loudness (dB), spectral centroid (Hz), and zero-crossing rate per class.

---

### Slide 11 — Audio Signal Analysis: *Waveforms, Spectrograms & Shift* (~50 sec)
> "Looking closely at the audio signals gave us arguably our most valuable EDA catch.
>
> *(Point to the Mel-spectrogram)* Using Librosa, we plotted raw waveforms and Mel-spectrograms — heatmaps of pitch over time, where brighter means louder. Notice the sharp black cutoff above 4.5 kilohertz in the Dhaka traffic clip — meaning the traffic clips had a narrower recording bandwidth than construction clips. If we trained a model without catching that, it would cheat by looking at the 4.5 kilohertz cutoff instead of real traffic sounds.
>
> So we decided to apply a 4-kilohertz low-pass filter and cap all MFCC acoustic features at 4,000 Hertz. We also grouped a long 222-chunk continuous construction recording into 25-clip temporal blocks using recording timestamps so our 5-fold audio split has zero time leakage, with PSI under 0.00014. Finally, comparing against 240 global clips from `ESC-50` shows Dhaka is louder and denser, yet Dhaka traffic still overlaps right next to ESC-50 traffic in UMAP — giving us a clean external generalization benchmark."

- **How we did it:**
  1. Computed **Mel-spectrograms** (`librosa.feature.melspectrogram` converted to dB via `power_to_db`) on representative clips from each class, visually catching the ~4.5 kHz black band on Dhaka traffic recordings.
  2. Extracted 7 summary acoustic features (`rms_db`, `zcr`, `spectral_centroid`, `spectral_bandwidth`, `spectral_rolloff`, `spectral_flatness`, `silence_ratio`) across both `NoisySoundBD` (`775` clips) and external `ESC-50` (`240` clips mapped to traffic/construction/misc) and compared them with `PSI`, `JSD`, `KS`, and `UMAP`.
  3. Parsed session timestamps from `NoisySoundBD` filenames/JSONs, sliced the 222-clip continuous construction session into contiguous ~25-clip **temporal blocks**, and performed stratified group 5-fold splitting (`0` shared recording sessions across train/val/test, `PSI <= 0.00014`).

---

### Slide 12 — Next Steps Based on These Findings (~45 sec)
> "To wrap up, every modeling choice in our pipeline comes directly from what we just proved in EDA:
> 1. Train our YOLO vehicle detector using the cleaned labels, leak-free pHash 5-fold splits, and stronger HSV and contrast augmentation for CCTV lighting.
> 2. Run ByteTrack on the shortlisted Dhaka CCTV clips — including `ch093`'s center pole — verify real ground-truth IDs, and test externally on a public tracking benchmark.
> 3. Train our 4-kilohertz MFCC acoustic classifier on `NoisySoundBD` to emit discrete street-sound symbols, verified zero-shot on `ESC-50`.
> 4. And stitch broken occlusion tracklets with our Multimodal PCFG — benchmarked against Kalman, Markov, N-Gram, and HMM — with full explainability via Parse Trees, SHAP, LIME, and visual activation maps.
>
> *(Optional 1-sentence closer if presenting after finishing the full system:)* Since this EDA, we have completed all four stages end-to-end — including our live local tracking web studio and zero-shot external validation on MOT17 — which I can demonstrate next. Thank you, and I am ready for your questions."

- **How we did it (Handoff to Pipeline):** Every EDA output was saved as a versioned artifact consumed directly by downstream code — `labels_cleaned.zip` & `5-fold pHash splits` fed `train_yolo_3070.py`, `12_dmp_candidate_cvat_clips.csv` fed `generate_cvat_mot_drafts.py`, `5-fold temporal audio splits` + `4 kHz filter` fed `CSE713_Audio_Train.ipynb`, and the `17×17 occlusion matrix` defined the confusable-class groups inside `prototype/symbolizer.py` & `pcfg_stitcher.py`.
