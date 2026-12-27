# Spoken Presentation Script — Canva EDA Deck (`DAHe0QU5tv8`)
**Deck:** *Exploratory Data Analysis — Dhaka Traffic Images, CCTV & Audio (CSE713)*  
**Presenter:** Tanvir Rahman (`1000065114`, Group 11)  
**Target Delivery Time:** ~8–9 minutes (roughly 35–50 seconds per slide, conversational academic tone)

---

### Slide 1 — Title Slide: *Dhaka Traffic Data: Exploratory Data Analysis* (~30 sec)
> "Assalamu Alaikum / Good afternoon everyone, and thank you Sir. I am Tanvir Rahman from Group 11. Today I will walk you through the Exploratory Data Analysis for our CSE713 project on Dhaka traffic tracking using Probabilistic Context-Free Grammars.
>
> Before building any machine learning model, we audited three distinct datasets side by side: 17,326 Bangladeshi road images containing over 81,000 labeled vehicles across 17 classes, 5 Full-HD Dhaka Metropolitan Police CCTV videos totaling 87 minutes across 4 cameras, and 775 Dhaka street audio clips paired with 240 global audio clips from ESC-50 for external comparison."

---

### Slide 2 — Project Overview: *Data Inspection* (~40 sec)
> "So why did we spend time on Exploratory Data Analysis before jumping straight into training? Think of it like checking a textbook for typos and missing pages before you study from it. If your raw labels are broken or your training and test photos overlap, your accuracy numbers cannot be trusted.
>
> Here is how our three data sources connect to our project goal:
> First, `ODS_New` gives us Bangladeshi road vehicles—like Rickshaws, CNGs, and Easybikes—that standard foreign pretrained models do not know.
> Second, the DMP CCTV videos show real Dhaka intersections where trackers lose vehicles behind buses or poles.
> And third, `NoisySoundBD` adds local street sound—traffic, construction, and ambient noise.
>
> Our overall goal is to turn vehicle motion and street sound into discrete symbols, and then use formal grammar rules—a Probabilistic Context-Free Grammar—to reconnect broken vehicle tracks after occlusions."

---

### Slide 3 — Label Cleaning (`ODS_New`): *Before and After* (~40 sec)
> "Starting with the road image dataset `ODS_New`, we ran an automated integrity check on every single image and bounding-box file before touching any model.
>
> Good thing we did, because we caught three concrete bugs right away. First, 1,324 bounding boxes actually spilled outside the edges of the image—some by over 23 percent. Second, there were 20 invalid or malformed coordinate rows. And third, the class list had a hidden tab character right after the word `Pickup`, which would have caused string-matching bugs later.
>
> After clipping out-of-bounds boxes and removing invalid rows, we ended up with 81,542 clean, verified boxes, zero out-of-bounds errors, and zero corrupt images across all 17,326 photos."

---

### Slide 4 — Class Balance & Weather Subsets: *Vehicles in Our Data* (~45 sec)
> "Next, we looked at *what* is inside those 17,326 images.
>
> First, the dataset is heavily imbalanced—a 10.7-to-1 ratio between the most frequent and rarest vehicle types. Just four classes—Rickshaw, Car, Pedestrian, and CNG—make up over half of all boxes, while Wheelbarrow is only 1.3 percent. That tells us two things: we cannot rely on one overall accuracy number, we have to report per-class metrics, and we must stratify every split so rare vehicles appear fairly in both training and testing.
>
> Second, looking at the original filenames revealed four weather and source subsets: clear numeric photos, rainy scenes, and two foggy sets (`Foggy_Image` and `Foggy Taton`). Notice how skewed the foggy subsets are—`Foggy_Image` is 66.3 percent trucks compared to 2.9 percent normally, and fog drops image sharpness three to five times. Knowing this upfront keeps us from misinterpreting weather accuracy later."

---

### Slide 5 — Occlusion Analysis: *Vehicle Overlap & Same-Class Ambiguity* (~45 sec)
> "Since our project focuses on occlusion-robust tracking, we wanted to measure how often vehicles overlap on Bangladeshi roads.
>
> We checked every pair of bounding boxes with an Intersection over Union—or IoU—above 0.3, meaning substantial visual overlap. Across 431 crowded images, we found 520 heavily overlapping pairs.
>
> The key finding here is that exactly 25 percent of those overlaps—130 pairs—are *same-class* overlaps: two cars overlapping, two motorbikes, two rickshaws, or two buses. That creates what we call 'multi-impersonation': when two identical-looking vehicles cross behind an obstacle, an appearance-only tracker easily swaps their IDs. We also saw 123 Car-versus-MPV overlaps, showing human label ambiguity between similar body shapes.
>
> This directly motivates our motion grammar—when two identical CNGs or rickshaws cross, their motion sequence and kinematics help tell them apart."

---

### Slide 6 — Dataset Splitting: *Preventing Frame Leakage* (~45 sec)
> "One of the biggest hidden traps in road datasets is data leakage. Consecutive images from the same road recording look almost identical. If you do a normal random split, Frame 100 lands in training and Frame 101 lands in testing, giving artificially inflated accuracy.
>
> To prevent that completely, we used Perceptual Hashing—or `pHash`—which gives every photo a compact visual fingerprint. Plotting pairwise distances showed a clear natural separation at distance 26, which grouped the 17,326 images into 6,862 distinct scenes.
>
> We then split strictly by scene group—never splitting one scene across buckets—into a 15 percent untouched held-out test set of 2,601 images, and 5 balanced cross-validation folds of about 2,945 images each. The result: zero shared fingerprints between train and test, while keeping the class mix virtually identical across every fold, with Population Stability Index below 0.011."

---

### Slide 7 — DMP CCTV Footage: *Overview of the 5 Clips* (~40 sec)
> "Now let's look at our real-world testing domain: the 5 Dhaka Metropolitan Police CCTV videos. All five are Full HD 1920 by 1080, totaling 87.3 minutes across 4 distinct street cameras.
>
> Each camera challenges a tracker differently:
> - `ch091` is a crowded bus stop.
> - `ch092` has strong sun glare and haze that washes out vehicle colors.
> - `ch093` runs at 50 frames per second and has a large vertical metal pole right across the center of the road—moving buses and motorbikes disappear behind it constantly, making it a realistic occlusion stress test.
> - And `ch095` is a 71-minute wide yellow-box intersection with the highest traffic motion energy.
>
> From these four cameras, we shortlisted the busiest 25-second activity windows for manual track verification."

---

### Slide 8 — Visual Domain Shift: *Measuring the Domain Gap* (~50 sec)
> "A fair question is: if we train our detector on `ODS_New` road photos, will it work directly on DMP CCTV? To test that mathematically, we compared both datasets using two distribution-shift metrics.
>
> First, Population Stability Index—or PSI—where anything above 0.25 signals a significant shift. Second, Jensen-Shannon Divergence—or JSD—which runs from 0 for identical distributions to 1 for completely different ones.
>
> *[Point to the bars]* As you can see, the domain gap is massive, with all p-values below 10 to the minus 28. Contrast has a PSI of 9.62 and Color Saturation has a PSI of 8.01. Among the cameras, sun-glare camera `ch092` shifts the most at a mean PSI of 8.36.
>
> Practically, this tells us we cannot just train YOLO with default settings—we need stronger HSV saturation, brightness, and contrast data augmentation during training so the detector adapts to hazy, washed-out CCTV lighting."

---

### Slide 9 — 2D Feature Embeddings: *PCA, t-SNE & UMAP Maps* (~40 sec)
> "To verify that statistical shift visually, we passed images from both datasets through a pretrained ResNet-18 network to get a 512-number visual summary for each frame, and projected them into 2D using both a linear method—PCA—and two non-linear methods—t-SNE and UMAP.
>
> Each dot is one image, so dots close together look visually similar. In t-SNE and UMAP, each DMP CCTV camera—`ch091`, `ch092`, `ch093`, and `ch095`—forms its own tight island separated from the `ODS_New` training cloud. `ch095` sits closest to clear training frames, while `ODS:Foggy_Image` floats off by itself because of that 66 percent truck skew we caught earlier. This visually confirms the domain gap we measured with PSI."

---

### Slide 10 — Audio Modality: *CCTV Audio Check & Dhaka Recordings* (~45 sec)
> "Next, we audited the audio modality.
>
> First, we inspected the embedded audio tracks inside all 5 DMP CCTV MP4 files using decibels relative to full scale—or `dBFS`, where 0 is maximum loudness. It turned out `ch093` and `ch095` are pure digital silence at minus 160 dBFS, and `ch091` and `ch092` contain only quiet static around minus 50 dBFS.
>
> Because we wanted a functional multimodal methodology grounded in Dhaka acoustics, we incorporated `NoisySoundBD`—775 geotagged Dhaka street recordings across construction, traffic, and miscellaneous ambient sound. Right away in EDA, the classes separate cleanly: traffic and construction are roughly 13 decibels louder than ambient scenes, and construction noise has about twice the spectral pitch of traffic—3,320 Hertz versus 1,633 Hertz."

---

### Slide 11 — Audio Signal Analysis: *Waveforms, Spectrograms & Shift* (~50 sec)
> "Digging deeper into the audio signals gave us arguably our most important EDA catch.
>
> *[Point to the Mel-spectrogram]* A Mel-spectrogram is a heatmap of pitch over time, where brighter means louder. When we looked closely at the Dhaka traffic clip, we noticed a sharp black cutoff above 4.5 kilohertz—meaning the traffic recordings had a narrower microphone or codec bandwidth than construction clips. If we trained a classifier without fixing that, it would cheat by memorizing the microphone cutoff instead of learning real traffic sounds!
>
> So we decided to low-pass filter and cap all audio features—MFCCs—at 4,000 Hertz. We also grouped a long 222-chunk continuous construction recording into 25-clip temporal blocks so our 5-fold audio split has zero time leakage, with PSI under 0.00014. Finally, comparing Dhaka audio against 240 global clips from `ESC-50` showed Dhaka is louder and denser, yet Dhaka traffic still lands right next to ESC-50 traffic in UMAP—giving us a solid external generalizability test."

---

### Slide 12 — Next Steps Based on These Findings (~45 sec)
> "To wrap up, every single modeling choice in our pipeline comes directly from what we just proved in EDA:
> 1. First, train our YOLO vehicle detector using the cleaned labels, leak-free pHash 5-fold splits, and stronger HSV/contrast augmentation for CCTV lighting.
> 2. Second, run ByteTrack on the shortlisted Dhaka CCTV clips—including `ch093`'s center pole—verify real ground-truth IDs, and evaluate externally on an unseen public tracking benchmark.
> 3. Third, train our 4-kilohertz MFCC acoustic classifier on `NoisySoundBD` to emit discrete street-sound symbols, verified zero-shot on `ESC-50`.
> 4. And finally, stitch broken occlusion tracklets with our Multimodal PCFG—comparing against Kalman, Markov, N-Gram, and HMM baselines—with full explainability through CKY Parse Trees, SHAP, LIME, and visual activation maps.
>
> *[Optional 1-sentence update if presenting after completing training/prototype:]* And in fact, we have now completed all four of these stages end-to-end—including our live local tracking studio—which I would be glad to demonstrate next. Thank you, and I am happy to take any questions."
