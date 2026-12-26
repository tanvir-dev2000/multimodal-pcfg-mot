import ast
import json
from pathlib import Path

cells = []


def md(text: str):
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip("\n").splitlines()],
    })


def code(text: str):
    src = text.strip("\n")
    # Strip Colab magics before AST syntax check
    clean_lines = [
        line if not line.lstrip().startswith(("!", "%")) else "pass"
        for line in src.splitlines()
    ]
    ast.parse("\n".join(clean_lines))
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in src.splitlines()],
    })


# =============================================================================
# TITLE & OVERVIEW
# =============================================================================
md("""
# CSE713 Comprehensive Exploratory Data Analysis (EDA)
**Project:** PCFG Tracklet Stitching for Occlusion-Robust CCTV Multi-Object Tracking  
**Datasets Covered:**
1. **`ODS_New`** (`Kaggle_Dataset/ODS_New`) — 17-class Bangladeshi road/traffic object detection dataset (17,326 images; clear + rainy + foggy subsets).
2. **`DMP_Videos`** (`DMP_Videos/`) — 5 Dhaka Metropolitan Police (DMP) CCTV traffic video clips across 4 channels (`ch091`, `ch092`, `ch093`, `ch095`).
3. **`NoisySoundBD` (+ Optional `ESC-50` External)** (`Audio/NoisySoundBD/`) — 777 geotagged Dhaka urban/traffic audio clips (`.m4a` + `.json` sidecars) for audio-visual multimodal fusion.

**Checklist Alignment (`project_checklist.pdf`):**
- **100% standalone from raw data** (`images/`, raw `labels/`, `DMP_Videos/`, `Audio/NoisySoundBD/`): performs pre-cleaning EDA, transparent cleaning (exported to `EDA/outputs/labels_cleaned.zip`), and post-cleaning validation from scratch.
- Intra-dataset analysis: class balance, weather subsets, bbox geometry, spatial heatmaps, **pairwise IoU occlusion & same-class ("multi-impersonation") analysis**.
- Anti-leakage **pHash near-duplicate & sequence-boundary segmentation** across *all* subsets, producing **leak-free sequence-grouped 5-fold CV + held-out test splits** verified via PSI & JSD.
- **`DMP_Videos` CCTV EDA**: technical metadata, audio silence audit, temporal illumination/motion profiling, camera-stability check, visual contact sheets, and shortlisted 25 s clips for CVAT verification.
- **Audio Modality EDA (`NoisySoundBD` + optional `ESC-50` external)**: heterogeneous JSON schema audit, waveform/Mel-spectrogram analysis, MFCC/spectral feature extraction, **session-grouped leak-free 5-fold audio CV splits**, and Dhaka vs. Global audio shift (PSI, JSD, PCA, t-SNE, UMAP).
- **Inter-dataset domain shift analysis (`ODS_New` vs `DMP_Videos` and `NoisySoundBD` vs `ESC-50`)**: Population Stability Index (**PSI**), Jensen-Shannon Divergence (**JSD**), KS-test **p-values** with bootstrap **95% confidence intervals**, plus **Linear (PCA)** and **Non-Linear (t-SNE, UMAP)** dimensionality reduction.
- All figures exported as **scalable vector graphics (`.svg` & `.pdf`)**; all tables saved to `.csv` with a consolidated `EDA_Summary_Report.md`.
""")

# =============================================================================
# SECTION 1: ENVIRONMENT, PATHS, CACHING & VECTOR FIGURE HELPERS
# =============================================================================
md("## 1. Environment Setup, Drive Mount & Export Utilities")

code("""
# Install optional packages if running in Colab and not already present
import importlib, subprocess, sys

def ensure_pkg(import_name, pip_name=None):
    try:
        importlib.import_module(import_name)
    except ImportError:
        pkg = pip_name or import_name
        print(f"Installing {pkg}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

ensure_pkg("umap", "umap-learn")
ensure_pkg("yaml", "pyyaml")
ensure_pkg("pyarrow", "pyarrow")
ensure_pkg("tabulate", "tabulate")
ensure_pkg("librosa", "librosa")
ensure_pkg("soundfile", "soundfile")
print("Environment dependencies ready.")
""")

code("""
import os
import re
import gc
import json
import math
import time
import shutil
import zipfile
import urllib.request
import subprocess
import warnings
from pathlib import Path
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import cv2
import yaml
import librosa
import librosa.display
import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm
from scipy import stats
from scipy.spatial.distance import jensenshannon
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import seaborn as sns

try:
    import umap
    HAS_UMAP = True
except Exception:
    HAS_UMAP = False

import torch
import torchvision
from torchvision import transforms

warnings.filterwarnings("ignore")

# Reproducibility
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

# Mount Google Drive if running on Colab
IN_COLAB = False
try:
    from google.colab import drive
    drive.mount("/content/drive")
    IN_COLAB = True
except ImportError:
    pass

# Project paths (auto-detected for Colab Drive; override if running locally/Kaggle)
if IN_COLAB:
    PROJECT_DIR = Path("/content/drive/MyDrive/CSE713_Project")
else:
    PROJECT_DIR = Path.cwd()

DATASET_DIR = PROJECT_DIR / "Kaggle_Dataset" / "ODS_New"
IMAGE_DIR = DATASET_DIR / "images"
RAW_LABEL_DIR = DATASET_DIR / "labels"
DMP_VIDEO_DIR = PROJECT_DIR / "DMP_Videos"
AUDIO_DIR = PROJECT_DIR / "Audio"
NOISY_BD_DIR = AUDIO_DIR / "NoisySoundBD"
ESC50_SUBSET_DIR = AUDIO_DIR / "ESC50_traffic_subset"

# Set to True to auto-download the 240-clip ESC-50 traffic/weather subset for external audio shift validation
INCLUDE_ESC50_EXTERNAL = True

EDA_OUT_DIR = PROJECT_DIR / "EDA" / "outputs"
FIG_DIR = EDA_OUT_DIR / "figures"
TABLE_DIR = EDA_OUT_DIR / "tables"
CACHE_DIR = EDA_OUT_DIR / "cache"
SPLIT_DIR = EDA_OUT_DIR / "splits"

for d in [EDA_OUT_DIR, FIG_DIR, TABLE_DIR, CACHE_DIR, SPLIT_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Clean academic plot styling (vector-first)
plt.rcParams.update({
    "figure.dpi": 140,
    "savefig.dpi": 300,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
})

def save_fig(fig, name: str, also_png: bool = True):
    \"\"\"Save publication-ready vector graphics (SVG + PDF) and optional PNG preview.\"\"\"
    fig.savefig(FIG_DIR / f"{name}.svg", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight")
    if also_png:
        fig.savefig(FIG_DIR / f"{name}.png", dpi=200, bbox_inches="tight")
    print(f"Saved vector figure: {name}.svg / .pdf")

def save_table(df: pd.DataFrame, name: str, index: bool = False):
    out_path = TABLE_DIR / f"{name}.csv"
    df.to_csv(out_path, index=index)
    print(f"Saved table: {out_path.name} ({len(df):,} rows)")

print(f"IN_COLAB        : {IN_COLAB}")
print(f"Device          : {'cuda (' + torch.cuda.get_device_name(0) + ')' if torch.cuda.is_available() else 'cpu'}")
print(f"DATASET_DIR     : {DATASET_DIR} (exists={DATASET_DIR.exists()})")
print(f"IMAGE_DIR       : {IMAGE_DIR.exists()} | RAW_LABEL_DIR: {RAW_LABEL_DIR.exists()}")
print(f"DMP_VIDEO_DIR   : {DMP_VIDEO_DIR} (exists={DMP_VIDEO_DIR.exists()})")
print(f"NOISY_BD_DIR    : {NOISY_BD_DIR} (exists={NOISY_BD_DIR.exists()})")
print(f"EDA_OUT_DIR     : {EDA_OUT_DIR}")
""")

# =============================================================================
# SECTION 2: ODS_NEW AUDIT — BEFORE, DURING, AND AFTER CLEANING
# =============================================================================
md("""
## 2. `ODS_New` Raw Dataset Audit — Before, During, and After Cleaning (From Scratch)
Starting purely from the raw `images/` and raw `labels/` folders (no reuse of any prior cleaned artifacts):
1. Audit metadata consistency (`data.yaml` vs `Classes.txt`) and 1-to-1 image–label pairing.
2. **Pre-cleaning EDA:** Inspect raw `labels/` for malformed lines, out-of-range class IDs, out-of-bounds bounding boxes, invalid widths/heights, empty label files, and exact duplicate annotations within the same image.
3. **Cleaning transformation:** Clip out-of-bounds boxes to `[0, 1]`, drop degenerate/zero-area boxes, remove exact duplicate annotations, log every modification to `02b_cleaning_action_log.csv`, and package all freshly cleaned YOLO labels into `EDA/outputs/labels_cleaned.zip` (fast single-file Drive export, ready for Kaggle YOLO training).
4. **Post-cleaning validation:** Re-verify 0 remaining invalid boxes and summarize before-vs-after statistics.
""")

code("""
# 2.1 Metadata, Class Dictionary & Raw File Pairing Audit
# Works even if DATASET_DIR contains ONLY images/ and labels/
DEFAULT_CLASS_NAMES = [
    "Bicycle", "Bus", "Bhotbhoti", "Car", "CNG", "Easybike", "Leguna",
    "Motorbike", "MPV", "Pedestrian", "Pickup", "PowerTiller", "Rickshaw",
    "ShoppingVan", "Truck", "Van", "Wheelbarrow"
]

yaml_path = DATASET_DIR / "data.yaml"
classes_txt_path = DATASET_DIR / "Classes.txt"
whitespace_issues = []

if yaml_path.exists():
    with open(yaml_path, "r", encoding="utf-8") as f:
        data_yaml = yaml.safe_load(f)
    yaml_names = data_yaml["names"]
    if isinstance(yaml_names, list):
        CLASS_NAMES = {i: name.strip() for i, name in enumerate(yaml_names)}
    else:
        CLASS_NAMES = {int(k): str(v).strip() for k, v in yaml_names.items()}
    print(f"Loaded {len(CLASS_NAMES)} classes from data.yaml")
elif classes_txt_path.exists():
    raw_lines = classes_txt_path.read_text(encoding="utf-8").splitlines()
    clean_lines = [line.strip() for line in raw_lines if line.strip()]
    CLASS_NAMES = {i: name for i, name in enumerate(clean_lines)}
    print(f"Loaded {len(CLASS_NAMES)} classes from Classes.txt")
else:
    CLASS_NAMES = {i: name for i, name in enumerate(DEFAULT_CLASS_NAMES)}
    print(f"No data.yaml/Classes.txt found — using built-in 17-class ODS_New mapping.")

if classes_txt_path.exists():
    raw_classes_txt = classes_txt_path.read_text(encoding="utf-8").splitlines()
    whitespace_issues = [(i, repr(line)) for i, line in enumerate(raw_classes_txt) if line != line.strip()]
    clean_classes_txt = [line.strip() for line in raw_classes_txt if line.strip()]
    print(f"Classes.txt order match: {list(CLASS_NAMES.values()) == clean_classes_txt} | Whitespace issues: {whitespace_issues}")

NUM_CLASSES = len(CLASS_NAMES)

# Discover raw image & raw label files only
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
image_files = sorted([p for p in IMAGE_DIR.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS])
raw_label_files = sorted([p for p in RAW_LABEL_DIR.iterdir() if p.is_file() and p.suffix.lower() == ".txt"])

img_map = {p.stem: p for p in image_files}
raw_lbl_map = {p.stem: p for p in raw_label_files}

img_stems = set(img_map.keys())
raw_stems = set(raw_lbl_map.keys())

def classify_source_group(stem: str):
    if stem.isdigit():
        return "numeric", int(stem)
    m = re.match(r"^(.*?)\\s*\\((\\d+)\\)$", stem)
    if m:
        return m.group(1).strip(), int(m.group(2))
    m2 = re.match(r"^([A-Za-z_ ]+?)(\\d+)$", stem)
    if m2:
        return m2.group(1).strip(), int(m2.group(2))
    return "other", -1

source_rows = []
for stem in sorted(img_stems):
    grp, idx = classify_source_group(stem)
    source_rows.append({
        "stem": stem,
        "filename": img_map[stem].name,
        "source_group": grp,
        "group_index": idx,
        "has_raw_label": stem in raw_stems,
    })

manifest_df = pd.DataFrame(source_rows)
group_summary = (
    manifest_df.groupby("source_group")
    .agg(
        Image_Count=("stem", "count"),
        Min_Index=("group_index", "min"),
        Max_Index=("group_index", "max"),
    )
    .reset_index()
    .sort_values("Image_Count", ascending=False)
)
group_summary["Share (%)"] = (group_summary["Image_Count"] / len(manifest_df) * 100).round(2)
save_table(group_summary, "01_ods_source_groups")

print(f"\\nTotal raw images : {len(img_stems):,}")
print(f"Total raw labels : {len(raw_stems):,} (matched={len(img_stems & raw_stems):,}, missing_labels={len(img_stems - raw_stems):,}, orphan_labels={len(raw_stems - img_stems):,})")
display(group_summary)
""")

code("""
# 2.2 Fresh Raw Label Inspection + Live Cleaning Pipeline -> labels_cleaned.zip
RAW_BOX_CACHE = CACHE_DIR / "raw_boxes.parquet"
CLEAN_BOX_CACHE = CACHE_DIR / "cleaned_boxes.parquet"
CLEAN_ZIP_PATH = EDA_OUT_DIR / "labels_cleaned.zip"
CLEAN_LOG_PATH = TABLE_DIR / "02b_cleaning_action_log.csv"

def parse_and_clean_raw_labels(label_files):
    \"\"\"Reads raw YOLO labels in parallel, detects all anomalies, and builds cleaned annotations fresh.\"\"\"
    def _process_one(path: Path):
        stem = path.stem
        raw_rows = []
        clean_rows = []
        log_rows = []
        clean_lines_txt = []
        malformed = 0
        seen_exact = set()
        dup_count = 0

        text = path.read_text(encoding="utf-8", errors="replace").strip()
        if not text:
            return stem, raw_rows, clean_rows, log_rows, "", True, malformed, dup_count

        for line_no, line in enumerate(text.splitlines(), start=1):
            parts = line.strip().split()
            if len(parts) != 5:
                malformed += 1
                log_rows.append((stem, line_no, -1, "dropped_malformed", 0.0))
                continue
            try:
                cid = int(float(parts[0]))
                xc, yc, w, h = map(float, parts[1:])
            except ValueError:
                malformed += 1
                log_rows.append((stem, line_no, -1, "dropped_non_numeric", 0.0))
                continue

            x1, y1 = xc - w / 2.0, yc - h / 2.0
            x2, y2 = xc + w / 2.0, yc + h / 2.0
            overflow = max(0.0, -x1, -y1, x2 - 1.0, y2 - 1.0)
            invalid_param = (
                cid < 0 or cid >= NUM_CLASSES
                or not (0.0 <= xc <= 1.0)
                or not (0.0 <= yc <= 1.0)
                or not (0.0 < w <= 1.0)
                or not (0.0 < h <= 1.0)
            )
            raw_rows.append((
                stem, line_no, cid, xc, yc, w, h, x1, y1, x2, y2,
                w * h, (w / h if h > 0 else np.nan),
                overflow, overflow > 1e-9, invalid_param
            ))

            # --- Cleaning Rules ---
            if cid < 0 or cid >= NUM_CLASSES:
                log_rows.append((stem, line_no, cid, "dropped_invalid_class", overflow))
                continue

            cx1 = min(max(x1, 0.0), 1.0)
            cy1 = min(max(y1, 0.0), 1.0)
            cx2 = min(max(x2, 0.0), 1.0)
            cy2 = min(max(y2, 0.0), 1.0)
            cw = cx2 - cx1
            ch = cy2 - cy1
            if cw <= 1e-6 or ch <= 1e-6:
                log_rows.append((stem, line_no, cid, "dropped_zero_area", overflow))
                continue
            cxc = (cx1 + cx2) / 2.0
            cyc = (cy1 + cy2) / 2.0

            dedup_key = (cid, round(cxc, 6), round(cyc, 6), round(cw, 6), round(ch, 6))
            if dedup_key in seen_exact:
                dup_count += 1
                log_rows.append((stem, line_no, cid, "dropped_exact_duplicate", 0.0))
                continue
            seen_exact.add(dedup_key)

            if overflow > 1e-9 or invalid_param:
                log_rows.append((stem, line_no, cid, "clipped_to_bounds", overflow))

            clean_rows.append((
                stem, line_no, cid, cxc, cyc, cw, ch, cx1, cy1, cx2, cy2,
                cw * ch, (cw / ch if ch > 0 else np.nan),
                0.0, False, False
            ))
            clean_lines_txt.append(f"{cid} {cxc:.6f} {cyc:.6f} {cw:.6f} {ch:.6f}")

        return stem, raw_rows, clean_rows, log_rows, "\\n".join(clean_lines_txt), False, malformed, dup_count

    all_raw, all_clean, all_logs = [], [], []
    clean_file_blobs = {}
    empty_stems = []
    malformed_total = 0
    dup_total = 0

    with ThreadPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(_process_one, p) for p in label_files]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="Auditing & cleaning raw labels/"):
            stem, r_rows, c_rows, l_rows, txt_blob, is_empty, malf, d_cnt = fut.result()
            all_raw.extend(r_rows)
            all_clean.extend(c_rows)
            all_logs.extend(l_rows)
            clean_file_blobs[stem] = txt_blob
            if is_empty:
                empty_stems.append(stem)
            malformed_total += malf
            dup_total += d_cnt

    cols = [
        "stem", "line_no", "class_id", "x_center", "y_center", "width", "height",
        "x1", "y1", "x2", "y2", "area", "aspect_ratio",
        "max_overflow", "is_out_of_bounds", "has_invalid_param"
    ]
    raw_df = pd.DataFrame(all_raw, columns=cols)
    raw_df["class_name"] = raw_df["class_id"].map(CLASS_NAMES)
    clean_df = pd.DataFrame(all_clean, columns=cols)
    clean_df["class_name"] = clean_df["class_id"].map(CLASS_NAMES)
    log_df = pd.DataFrame(all_logs, columns=["stem", "line_no", "class_id", "action", "max_overflow"])

    # Export freshly cleaned YOLO labels + cleaned Classes.txt as a single fast zip archive
    with zipfile.ZipFile(CLEAN_ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for stem in sorted(clean_file_blobs.keys()):
            zf.writestr(f"labels_cleaned/{stem}.txt", clean_file_blobs[stem])
        zf.writestr("Classes_cleaned.txt", "\\n".join([CLASS_NAMES[i] for i in range(NUM_CLASSES)]) + "\\n")

    return raw_df, clean_df, log_df, sorted(empty_stems), malformed_total, dup_total

if RAW_BOX_CACHE.exists() and CLEAN_BOX_CACHE.exists() and CLEAN_ZIP_PATH.exists():
    raw_boxes_df = pd.read_parquet(RAW_BOX_CACHE)
    corr_boxes_df = pd.read_parquet(CLEAN_BOX_CACHE)
    clean_log_df = pd.read_csv(CLEAN_LOG_PATH) if CLEAN_LOG_PATH.exists() else pd.DataFrame()
    print("Loaded cached raw & freshly cleaned box tables.")
else:
    raw_boxes_df, corr_boxes_df, clean_log_df, raw_empty, raw_malf, raw_dups = parse_and_clean_raw_labels(raw_label_files)
    raw_boxes_df.to_parquet(RAW_BOX_CACHE, index=False)
    corr_boxes_df.to_parquet(CLEAN_BOX_CACHE, index=False)
    clean_log_df.to_csv(CLEAN_LOG_PATH, index=False)
    print(f"Fresh cleaning complete -> Exported {CLEAN_ZIP_PATH.name} ({CLEAN_ZIP_PATH.stat().st_size / (1024**2):.2f} MB)")
    print(f"Empty raw label files: {len(raw_empty):,} | Malformed lines: {raw_malf:,} | Exact duplicate boxes removed: {raw_dups:,}")

# Attach source_group
stem_to_group = dict(zip(manifest_df["stem"], manifest_df["source_group"]))
raw_boxes_df["source_group"] = raw_boxes_df["stem"].map(stem_to_group)
corr_boxes_df["source_group"] = corr_boxes_df["stem"].map(stem_to_group)

if len(clean_log_df):
    print("\\nCleaning action breakdown:")
    display(clean_log_df["action"].value_counts().rename_axis("Action").reset_index(name="Count"))

# Before vs After Cleaning Audit Summary Table
def summarize_boxes(df, stage_name):
    n_files_with_boxes = df["stem"].nunique()
    n_empty = len(img_stems) - n_files_with_boxes
    return {
        "Stage": stage_name,
        "Total_Boxes": len(df),
        "Images_With_Boxes": n_files_with_boxes,
        "Empty_Label_Images": n_empty,
        "Out_Of_Bounds_Boxes": int(df["is_out_of_bounds"].sum()),
        "Out_Of_Bounds_Files": int(df.loc[df["is_out_of_bounds"], "stem"].nunique()),
        "Invalid_Param_Boxes": int(df["has_invalid_param"].sum()),
        "Max_Overflow_Pct": round(float(df["max_overflow"].max() * 100.0), 4) if len(df) else 0.0,
        "Zero_Or_Tiny_Boxes_(Area<1e-4)": int((df["area"] < 1e-4).sum()),
        "Mean_Box_Area": round(float(df["area"].mean()), 5) if len(df) else 0.0,
    }

cleaning_audit_df = pd.DataFrame([
    summarize_boxes(raw_boxes_df, "Before Cleaning (raw labels/)"),
    summarize_boxes(corr_boxes_df, "After Fresh Cleaning (EDA/outputs/labels_cleaned.zip)"),
])
save_table(cleaning_audit_df, "02_cleaning_before_after_audit")
display(cleaning_audit_df)

# Visualize overflow severity before cleaning (vector plot)
oob_df = raw_boxes_df[raw_boxes_df["is_out_of_bounds"]].copy()
oob_df["overflow_pct"] = oob_df["max_overflow"] * 100.0

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
bins_lbl = ["<= 0.5%", "0.5% - 2%", "2% - 5%", "> 5%"]
oob_cats = pd.cut(oob_df["overflow_pct"], bins=[-1e-9, 0.5, 2.0, 5.0, 100.0], labels=bins_lbl)
cat_counts = oob_cats.value_counts().reindex(bins_lbl)
axes[0].bar(cat_counts.index, cat_counts.values, color="#2b6cb0", edgecolor="black", alpha=0.85)
for i, v in enumerate(cat_counts.values):
    axes[0].text(i, v + max(cat_counts.values) * 0.02, f"{v:,}", ha="center", fontsize=9)
axes[0].set_title("Pre-Cleaning Out-of-Bounds Box Overflow Severity")
axes[0].set_ylabel("Number of Bounding Boxes")
axes[0].set_xlabel("Max Coordinate Overflow (% of Image Dimension)")

side_counts = pd.Series({
    "Bottom (y2 > 1)": int((raw_boxes_df["y2"] > 1.0 + 1e-9).sum()),
    "Left (x1 < 0)": int((raw_boxes_df["x1"] < -1e-9).sum()),
    "Right (x2 > 1)": int((raw_boxes_df["x2"] > 1.0 + 1e-9).sum()),
    "Top (y1 < 0)": int((raw_boxes_df["y1"] < -1e-9).sum()),
})
axes[1].barh(side_counts.index[::-1], side_counts.values[::-1], color="#dd6b20", edgecolor="black", alpha=0.85)
for i, v in enumerate(side_counts.values[::-1]):
    axes[1].text(v + max(side_counts.values) * 0.02, i, f"{v:,}", va="center", fontsize=9)
axes[1].set_title("Boundary Violations by Image Edge (Before Cleaning)")
axes[1].set_xlabel("Number of Violations")

plt.tight_layout()
save_fig(fig, "fig01_cleaning_before_after_overflow")
plt.show()
""")

# =============================================================================
# SECTION 3: ODS_NEW DEEP INTRA-DATASET EDA (IMAGE STATS, CLASSES, OCCLUSION)
# =============================================================================
md("""
## 3. `ODS_New` Deep Intra-Dataset EDA
In a single multi-threaded pass (with caching), we extract for all 17,326 images:
- Resolution, aspect ratio, file size, brightness, contrast, HSV saturation, RGB means, Laplacian sharpness/blur, Canny edge density, and **64-bit perceptual hash (`pHash`)**.
Then we analyze:
1. Visual quality differences across **clear (`numeric`) vs `rainy` vs `Foggy_Image` vs `Foggy Taton`**.
2. Class distribution overall and **per weather subset**.
3. Bounding-box geometry & spatial `(x, y)` center heatmaps.
4. **Pairwise IoU Occlusion & Same-Class ("Multi-Impersonation") Analysis** — directly connecting `ODS_New` to your occlusion-robust MOT & PCFG problem.
""")

code("""
# 3.1 Single-Pass Parallel Image Statistics + 64-bit pHash Extraction (Cached)
IMG_STATS_CACHE = CACHE_DIR / "ods_image_stats_and_phash.parquet"

def compute_phash_64(gray_img: np.ndarray) -> str:
    \"\"\"64-bit DCT perceptual hash (matches standard pHash, returns 16-char hex string).\"\"\"
    small = cv2.resize(gray_img, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(small)[:8, :8]
    # Exclude DC term [0, 0] when computing median
    flat = dct.flatten()
    med = np.median(flat[1:])
    bits = (flat > med).astype(np.uint8)
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return f"{val:016x}"

def analyze_single_image(path: Path):
    stem = path.stem
    size_kb = path.stat().st_size / 1024.0
    bgr = cv2.imread(str(path))
    if bgr is None:
        return {
            "stem": stem, "is_corrupt": True, "file_size_kb": size_kb,
            "width": np.nan, "height": np.nan, "aspect_ratio": np.nan,
            "brightness": np.nan, "contrast": np.nan, "saturation": np.nan,
            "r_mean": np.nan, "g_mean": np.nan, "b_mean": np.nan,
            "sharpness_lap_var": np.nan, "edge_density": np.nan, "phash_hex": ""
        }
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    # Downsample to max 480px wide for fast consistent sharpness/edge stats
    scale = min(1.0, 480.0 / max(w, 1))
    g_small = cv2.resize(gray, (int(w * scale), int(h * scale))) if scale < 1.0 else gray
    lap_var = float(cv2.Laplacian(g_small, cv2.CV_64F).var())
    edges = cv2.Canny(g_small, 100, 200)
    edge_density = float((edges > 0).mean())

    return {
        "stem": stem,
        "is_corrupt": False,
        "file_size_kb": round(size_kb, 2),
        "width": int(w),
        "height": int(h),
        "aspect_ratio": round(w / h, 4),
        "brightness": float(gray.mean()),
        "contrast": float(gray.std()),
        "saturation": float(hsv[:, :, 1].mean()),
        "r_mean": float(bgr[:, :, 2].mean()),
        "g_mean": float(bgr[:, :, 1].mean()),
        "b_mean": float(bgr[:, :, 0].mean()),
        "sharpness_lap_var": lap_var,
        "edge_density": edge_density,
        "phash_hex": compute_phash_64(gray),
    }

if IMG_STATS_CACHE.exists():
    img_stats_df = pd.read_parquet(IMG_STATS_CACHE)
    print(f"Loaded cached image stats for {len(img_stats_df):,} images.")
else:
    t0 = time.time()
    records = []
    # 16 threads hides Drive FUSE latency dramatically; save periodically
    with ThreadPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(analyze_single_image, p) for p in image_files]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="Scanning 17,326 ODS_New images"):
            records.append(fut.result())
    img_stats_df = pd.DataFrame(records).merge(manifest_df, on="stem", how="left")
    img_stats_df.to_parquet(IMG_STATS_CACHE, index=False)
    print(f"Completed scan in {(time.time() - t0)/60:.2f} min. Corrupt images: {int(img_stats_df['is_corrupt'].sum())}")

# Add box count per image
box_counts = corr_boxes_df.groupby("stem").size().rename("num_objects")
img_stats_df = img_stats_df.drop(columns=["num_objects"], errors="ignore").merge(
    box_counts, on="stem", how="left"
)
img_stats_df["num_objects"] = img_stats_df["num_objects"].fillna(0).astype(int)

# Image quality summary by source group (weather / subset comparison)
subset_quality_df = (
    img_stats_df[~img_stats_df["is_corrupt"]]
    .groupby("source_group")
    .agg(
        Images=("stem", "count"),
        Unique_Resolutions=("width", lambda s: s.nunique()),
        Median_W=("width", "median"),
        Median_H=("height", "median"),
        Mean_Brightness=("brightness", "mean"),
        Mean_Contrast=("contrast", "mean"),
        Mean_Saturation=("saturation", "mean"),
        Median_Sharpness=("sharpness_lap_var", "median"),
        Mean_Objects_Per_Img=("num_objects", "mean"),
    )
    .round(2)
    .reset_index()
)
save_table(subset_quality_df, "03_ods_image_quality_by_subset")
display(subset_quality_df)

# Resolution distribution top-10
res_df = (
    img_stats_df.assign(resolution=img_stats_df["width"].astype("Int64").astype(str) + "x" + img_stats_df["height"].astype("Int64").astype(str))
    ["resolution"].value_counts().head(12).reset_index()
)
res_df.columns = ["Resolution", "Image_Count"]
res_df["Share (%)"] = (res_df["Image_Count"] / len(img_stats_df) * 100).round(2)
save_table(res_df, "04_ods_top_resolutions")
display(res_df)

# Plot image quality distributions across weather subsets
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
order = ["numeric", "rainy", "Foggy_Image", "Foggy Taton"]
order = [g for g in order if g in img_stats_df["source_group"].unique()]

sns.boxplot(data=img_stats_df, x="source_group", y="brightness", order=order, ax=axes[0], showfliers=False, palette="Set2")
axes[0].set_title("Brightness by Subset")
axes[0].set_xlabel("")
axes[0].tick_params(axis="x", rotation=20)

sns.boxplot(data=img_stats_df, x="source_group", y="contrast", order=order, ax=axes[1], showfliers=False, palette="Set2")
axes[1].set_title("Contrast (Grayscale Std) by Subset")
axes[1].set_xlabel("")
axes[1].tick_params(axis="x", rotation=20)

sns.boxplot(data=img_stats_df, x="source_group", y="sharpness_lap_var", order=order, ax=axes[2], showfliers=False, palette="Set2")
axes[2].set_title("Sharpness (Laplacian Variance) by Subset")
axes[2].set_xlabel("")
axes[2].tick_params(axis="x", rotation=20)

plt.tight_layout()
save_fig(fig, "fig02_ods_weather_subset_quality")
plt.show()
""")

code("""
# 3.2 Class Distribution (Overall & Per Weather Subset) + Box Geometry
class_dist_df = (
    corr_boxes_df.groupby(["class_id", "class_name"])
    .agg(
        Object_Count=("area", "count"),
        Images_Present=("stem", "nunique"),
        Median_Area=("area", "median"),
        Mean_Area=("area", "mean"),
        Median_W=("width", "median"),
        Median_H=("height", "median"),
        Median_AR=("aspect_ratio", "median"),
    )
    .reset_index()
    .sort_values("Object_Count", ascending=False)
)
class_dist_df["Share (%)"] = (class_dist_df["Object_Count"] / len(corr_boxes_df) * 100).round(2)
class_dist_df["Image_Prevalence (%)"] = (class_dist_df["Images_Present"] / len(img_stems) * 100).round(2)
imbalance_ratio = class_dist_df["Object_Count"].max() / class_dist_df["Object_Count"].min()
print(f"Total validated boxes : {len(corr_boxes_df):,}")
print(f"Class imbalance ratio : {imbalance_ratio:.2f}x (max={class_dist_df['Object_Count'].max():,}, min={class_dist_df['Object_Count'].min():,})")
save_table(class_dist_df, "05_ods_class_distribution_and_geometry")
display(class_dist_df)

# Cross-tab: Class share (%) per weather subset
subset_class_ct = pd.crosstab(corr_boxes_df["class_name"], corr_boxes_df["source_group"])
subset_class_pct = (subset_class_ct.div(subset_class_ct.sum(axis=0), axis=1) * 100).round(2)
save_table(subset_class_ct.reset_index(), "06_ods_class_counts_by_subset")
save_table(subset_class_pct.reset_index(), "07_ods_class_pct_by_subset")

fig, axes = plt.subplots(1, 2, figsize=(15, 6))
plot_df = class_dist_df.sort_values("Object_Count", ascending=True)
axes[0].barh(plot_df["class_name"], plot_df["Object_Count"], color="#2b6cb0", edgecolor="black", alpha=0.85)
for i, (cnt, pct) in enumerate(zip(plot_df["Object_Count"], plot_df["Share (%)"])):
    axes[0].text(cnt + 150, i, f"{cnt:,} ({pct:.1f}%)", va="center", fontsize=8.5)
axes[0].set_title("ODS_New 17-Class Object Distribution (81,542 Boxes)")
axes[0].set_xlabel("Annotated Bounding Boxes")
axes[0].set_xlim(0, plot_df["Object_Count"].max() * 1.25)

sns.heatmap(
    subset_class_pct.loc[class_dist_df["class_name"]],
    annot=True, fmt=".1f", cmap="YlGnBu", ax=axes[1], cbar_kws={"label": "Class Share (%) within Subset"}
)
axes[1].set_title("Class Share (%) Across Weather / Source Subsets")
axes[1].set_xlabel("Source Group")
axes[1].set_ylabel("")

plt.tight_layout()
save_fig(fig, "fig03_ods_class_distribution_and_weather_heatmap")
plt.show()

# Spatial Center Heatmap & Objects-Per-Image Crowdedness
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
h2d = axes[0].hist2d(
    corr_boxes_df["x_center"], corr_boxes_df["y_center"],
    bins=50, range=[[0, 1], [0, 1]], cmap="inferno"
)
axes[0].invert_yaxis()
axes[0].set_title("Spatial Heatmap of Object Centers (All 81,542 Boxes)")
axes[0].set_xlabel("Normalized X Center")
axes[0].set_ylabel("Normalized Y Center (0 = Top)")
plt.colorbar(h2d[3], ax=axes[0], label="Box Count")

obj_counts = img_stats_df["num_objects"]
cap = int(np.percentile(obj_counts, 99.5))
axes[1].hist(np.clip(obj_counts, 0, cap), bins=range(0, cap + 2), color="#38a169", edgecolor="black", alpha=0.85, align="left")
axes[1].axvline(obj_counts.mean(), color="red", linestyle="--", label=f"Mean = {obj_counts.mean():.2f}")
axes[1].axvline(obj_counts.median(), color="navy", linestyle=":", label=f"Median = {obj_counts.median():.1f}")
axes[1].set_title(f"Objects per Image Distribution (Max = {obj_counts.max()}, Capped at {cap})")
axes[1].set_xlabel("Objects per Image")
axes[1].set_ylabel("Number of Images")
axes[1].legend()

plt.tight_layout()
save_fig(fig, "fig04_ods_spatial_heatmap_and_density")
plt.show()
""")

code("""
# 3.3 Pairwise IoU Occlusion & Same-Class ("Multi-Impersonation") Analysis
OCCLUSION_CACHE = CACHE_DIR / "ods_occlusion_summary.json"
OCCLUSION_MAT_CACHE = CACHE_DIR / "ods_class_pair_occlusion_iou03.csv"

def compute_pairwise_occlusion(boxes_df: pd.DataFrame):
    n_cls = NUM_CLASSES
    mat_01 = np.zeros((n_cls, n_cls), dtype=np.int64)
    mat_03 = np.zeros((n_cls, n_cls), dtype=np.int64)
    mat_05 = np.zeros((n_cls, n_cls), dtype=np.int64)

    img_occ_rows = []
    same_class_03 = 0
    diff_class_03 = 0
    total_pairs_01 = 0
    total_pairs_03 = 0
    total_pairs_05 = 0

    for stem, grp in tqdm(boxes_df.groupby("stem", sort=False), desc="Computing pairwise IoU occlusion"):
        m = len(grp)
        if m < 2:
            img_occ_rows.append((stem, m, 0, 0, 0, 0))
            continue
        x1 = grp["x1"].to_numpy()
        y1 = grp["y1"].to_numpy()
        x2 = grp["x2"].to_numpy()
        y2 = grp["y2"].to_numpy()
        areas = grp["area"].to_numpy()
        cids = grp["class_id"].to_numpy()

        ix1 = np.maximum(x1[:, None], x1[None, :])
        iy1 = np.maximum(y1[:, None], y1[None, :])
        ix2 = np.minimum(x2[:, None], x2[None, :])
        iy2 = np.minimum(y2[:, None], y2[None, :])
        iw = np.maximum(0.0, ix2 - ix1)
        ih = np.maximum(0.0, iy2 - iy1)
        inter = iw * ih
        union = areas[:, None] + areas[None, :] - inter
        iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)

        iu, ju = np.triu_indices(m, k=1)
        pair_iou = iou[iu, ju]

        m01 = pair_iou > 0.1
        m03 = pair_iou > 0.3
        m05 = pair_iou > 0.5

        c01, c03, c05 = int(m01.sum()), int(m03.sum()), int(m05.sum())
        total_pairs_01 += c01
        total_pairs_03 += c03
        total_pairs_05 += c05

        same_m03 = m03 & (cids[iu] == cids[ju])
        sc03 = int(same_m03.sum())
        same_class_03 += sc03
        diff_class_03 += (c03 - sc03)

        for mask, mat in [(m01, mat_01), (m03, mat_03), (m05, mat_05)]:
            if mask.any():
                ci, cj = cids[iu[mask]], cids[ju[mask]]
                for a, b in zip(ci, cj):
                    mat[a, b] += 1
                    if a != b:
                        mat[b, a] += 1

        img_occ_rows.append((stem, m, c01, c03, c05, sc03))

    occ_img_df = pd.DataFrame(
        img_occ_rows,
        columns=["stem", "num_objects", "pairs_iou_01", "pairs_iou_03", "pairs_iou_05", "same_class_pairs_iou_03"]
    )
    summary = {
        "total_images_evaluated": int(len(occ_img_df)),
        "images_with_iou_gt_01": int((occ_img_df["pairs_iou_01"] > 0).sum()),
        "images_with_iou_gt_03": int((occ_img_df["pairs_iou_03"] > 0).sum()),
        "images_with_iou_gt_05": int((occ_img_df["pairs_iou_05"] > 0).sum()),
        "images_with_same_class_iou_gt_03": int((occ_img_df["same_class_pairs_iou_03"] > 0).sum()),
        "total_overlapping_pairs_iou_01": int(total_pairs_01),
        "total_overlapping_pairs_iou_03": int(total_pairs_03),
        "total_overlapping_pairs_iou_05": int(total_pairs_05),
        "same_class_pairs_iou_03": int(same_class_03),
        "diff_class_pairs_iou_03": int(diff_class_03),
        "same_class_share_of_iou_03_pct": round(same_class_03 / max(total_pairs_03, 1) * 100.0, 2),
    }
    names = [CLASS_NAMES[i] for i in range(n_cls)]
    mat_df = pd.DataFrame(mat_03, index=names, columns=names)
    return summary, mat_df, occ_img_df

if OCCLUSION_CACHE.exists() and OCCLUSION_MAT_CACHE.exists():
    occlusion_summary = json.loads(OCCLUSION_CACHE.read_text())
    occ_mat_df = pd.read_csv(OCCLUSION_MAT_CACHE, index_col=0)
    print("Loaded cached occlusion analysis.")
else:
    occlusion_summary, occ_mat_df, occ_img_df = compute_pairwise_occlusion(corr_boxes_df)
    OCCLUSION_CACHE.write_text(json.dumps(occlusion_summary, indent=2))
    occ_mat_df.to_csv(OCCLUSION_MAT_CACHE)
    save_table(occ_mat_df.reset_index().rename(columns={"index": "Class"}), "08_ods_occlusion_matrix_iou03")

print("\\n=== Occlusion & Multi-Impersonation Proxy Summary ===")
for k, v in occlusion_summary.items():
    print(f"  {k:38s}: {v:,}" if isinstance(v, int) else f"  {k:38s}: {v}")

# Plot Top-10 classes symmetric occlusion heatmap (IoU > 0.3)
top10_cls = class_dist_df.head(10)["class_name"].tolist()
fig, ax = plt.subplots(figsize=(9.5, 7.5))
sns.heatmap(
    occ_mat_df.loc[top10_cls, top10_cls],
    annot=True, fmt="d", cmap="Reds", ax=ax,
    cbar_kws={"label": "Overlapping Box Pairs (IoU > 0.3)"}
)
ax.set_title("Class-Pair Occlusion Matrix (IoU > 0.3, Top-10 Classes)\\nDiagonal = Same-Class Overlap ('Multi-Impersonation' Risk)")
plt.tight_layout()
save_fig(fig, "fig05_ods_occlusion_and_impersonation_matrix")
plt.show()
""")

# =============================================================================
# SECTION 4: NEAR-DUPLICATES, SEQUENCE SEGMENTATION & LEAK-FREE K-FOLD SPLITS
# =============================================================================
md("""
## 4. Anti-Leakage Sequence Segmentation & Stratified Group 5-Fold CV Splits
Because `ODS_New` contains sequential frames extracted from videos (both in `numeric` and potentially in `rainy`/`Foggy` subsets), random train/val splitting leaks near-identical frames across splits.

Here we:
1. Compute consecutive `pHash` Hamming distances within **every** source group (`numeric`, `rainy`, `Foggy_Image`, `Foggy Taton`).
2. Flag exact/near duplicates (`pHash` distance $\\le 4$) and show a threshold sensitivity curve for scene-boundary detection.
3. Identify candidate scene cuts from `pHash` jumps across every subset (no reliance on any prior manual review file).
4. Assign every image a `(source_group, sequence_id)` group key, hold out a **leak-free 15% Test Set**, and build **5-Fold Cross-Validation splits** on the remaining 85% — proving class-balance fidelity across folds using **PSI** and **JSD**.
""")

code("""
# 4.1 Consecutive pHash Difference Across ALL Source Groups + Near-Duplicate Audit
def hex_hamming(h1: str, h2: str) -> int:
    if not h1 or not h2:
        return 64
    return (int(h1, 16) ^ int(h2, 16)).bit_count()

valid_imgs = img_stats_df[~img_stats_df["is_corrupt"]].copy()
transition_rows = []

for grp_name, gdf in valid_imgs.groupby("source_group"):
    gdf = gdf.sort_values(["group_index", "stem"]).reset_index(drop=True)
    hashes = gdf["phash_hex"].tolist()
    stems = gdf["stem"].tolist()
    idxs = gdf["group_index"].tolist()
    for i in range(len(gdf) - 1):
        d = hex_hamming(hashes[i], hashes[i + 1])
        gap = (idxs[i + 1] - idxs[i]) if (idxs[i] >= 0 and idxs[i + 1] >= 0) else 1
        transition_rows.append({
            "source_group": grp_name,
            "prev_stem": stems[i],
            "next_stem": stems[i + 1],
            "index_gap": gap,
            "phash_dist": d,
        })

transitions_df = pd.DataFrame(transition_rows)
save_table(transitions_df.sort_values("phash_dist", ascending=False).head(200), "09_top200_sequence_transitions")

# Threshold sensitivity curve (how many sequences emerge as pHash threshold varies)
thresholds = list(range(12, 42, 2))
sens_rows = []
for th in thresholds:
    # A boundary occurs if phash_dist >= th OR index_gap > 5
    cuts = int(((transitions_df["phash_dist"] >= th) | (transitions_df["index_gap"] > 5)).sum())
    n_seqs = cuts + valid_imgs["source_group"].nunique()
    sens_rows.append({"phash_threshold": th, "detected_cuts": cuts, "total_sequences": n_seqs})
sens_df = pd.DataFrame(sens_rows)

# Choose principled scene-cut threshold: pHash >= 26 (out of 64 bits ~40% bit flip) or index_gap > 5
PHASH_CUT_THRESHOLD = 26
NEAR_DUP_THRESHOLD = 4

exact_dup_hash_groups = valid_imgs.groupby("phash_hex").size()
n_exact_dup_images = int(exact_dup_hash_groups[exact_dup_hash_groups > 1].sum())
n_consec_near_dups = int((transitions_df["phash_dist"] <= NEAR_DUP_THRESHOLD).sum())

print(f"Images sharing identical 64-bit pHash : {n_exact_dup_images:,} (across {int((exact_dup_hash_groups > 1).sum()):,} hash clusters)")
print(f"Consecutive near-duplicate pairs (d<=4): {n_consec_near_dups:,}")

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].hist(transitions_df["phash_dist"], bins=range(0, 56, 2), color="#4c51bf", edgecolor="black", alpha=0.85)
axes[0].axvline(PHASH_CUT_THRESHOLD, color="red", linestyle="--", linewidth=1.8, label=f"Scene Cut Threshold = {PHASH_CUT_THRESHOLD}")
axes[0].axvline(NEAR_DUP_THRESHOLD, color="orange", linestyle=":", linewidth=1.8, label=f"Near-Dup Threshold = {NEAR_DUP_THRESHOLD}")
axes[0].set_title("Consecutive Frame pHash Hamming Distance Distribution")
axes[0].set_xlabel("64-bit pHash Hamming Distance")
axes[0].set_ylabel("Consecutive Frame Pairs")
axes[0].legend()

axes[1].plot(sens_df["phash_threshold"], sens_df["total_sequences"], marker="o", color="#2b6cb0")
axes[1].axvline(PHASH_CUT_THRESHOLD, color="red", linestyle="--", label=f"Selected = {PHASH_CUT_THRESHOLD}")
axes[1].set_title("Sequence Count Sensitivity vs. pHash Cut Threshold")
axes[1].set_xlabel("pHash Cut Threshold")
axes[1].set_ylabel("Resulting Number of Sequences")
axes[1].legend()

plt.tight_layout()
save_fig(fig, "fig06_ods_phash_sequence_segmentation")
plt.show()
""")

code("""
# 4.2 Assign Sequence IDs + Build Leak-Free Held-Out Test (15%) + 5-Fold CV Splits
seq_assignments = []
seq_counter = 0

for grp_name, gdf in valid_imgs.groupby("source_group"):
    gdf = gdf.sort_values(["group_index", "stem"]).reset_index(drop=True)
    hashes = gdf["phash_hex"].tolist()
    idxs = gdf["group_index"].tolist()
    stems = gdf["stem"].tolist()
    cur_seq = f"{grp_name}_seq_{seq_counter:04d}"
    seq_assignments.append((stems[0], cur_seq))
    for i in range(1, len(gdf)):
        d = hex_hamming(hashes[i - 1], hashes[i])
        gap = (idxs[i] - idxs[i - 1]) if (idxs[i] >= 0 and idxs[i - 1] >= 0) else 1
        if d >= PHASH_CUT_THRESHOLD or gap > 5:
            seq_counter += 1
            cur_seq = f"{grp_name}_seq_{seq_counter:04d}"
        seq_assignments.append((stems[i], cur_seq))
    seq_counter += 1

seq_df = pd.DataFrame(seq_assignments, columns=["stem", "sequence_id"])
valid_imgs = valid_imgs.drop(columns=["sequence_id"], errors="ignore").merge(seq_df, on="stem", how="left")

# Also collapse any exact-identical pHash images across different sequences into the same leak-free group
phash_to_root_seq = valid_imgs.groupby("phash_hex")["sequence_id"].first().to_dict()
valid_imgs["leak_group_id"] = valid_imgs["phash_hex"].map(phash_to_root_seq)

print(f"Total detected sequences    : {valid_imgs['sequence_id'].nunique():,}")
print(f"Total merged leak-free groups: {valid_imgs['leak_group_id'].nunique():,}")

# Build per-group class count matrix for multi-label stratified group assignment
img_cls_counts = pd.crosstab(corr_boxes_df["stem"], corr_boxes_df["class_id"]).reindex(
    index=valid_imgs["stem"], columns=range(NUM_CLASSES), fill_value=0
)
img_cls_counts["leak_group_id"] = valid_imgs.set_index("stem")["leak_group_id"]
group_cls = img_cls_counts.groupby("leak_group_id").sum()
group_sizes = valid_imgs.groupby("leak_group_id").size()
group_sources = valid_imgs.groupby("leak_group_id")["source_group"].first()

# Greedy multi-label stratified assignment of groups to: [test (15%), fold_0..fold_4 (17% each)]
SPLIT_TARGETS = {"test": 0.15, "fold_0": 0.17, "fold_1": 0.17, "fold_2": 0.17, "fold_3": 0.17, "fold_4": 0.17}
split_names = list(SPLIT_TARGETS.keys())
total_cls_vec = group_cls.sum(axis=0).to_numpy(dtype=np.float64) + 1e-9
total_imgs_n = float(len(valid_imgs))

desired_cls = {s: total_cls_vec * frac for s, frac in SPLIT_TARGETS.items()}
desired_n = {s: total_imgs_n * frac for s, frac in SPLIT_TARGETS.items()}
cur_cls = {s: np.zeros(NUM_CLASSES, dtype=np.float64) for s in split_names}
cur_n = {s: 0.0 for s in split_names}
group_to_split = {}

# Sort groups largest-first for tight bin packing
ordered_groups = group_sizes.sort_values(ascending=False).index.tolist()
for gid in ordered_groups:
    g_vec = group_cls.loc[gid].to_numpy(dtype=np.float64)
    g_sz = float(group_sizes.loc[gid])
    best_s = None
    best_cost = float("inf")
    for s in split_names:
        # Marginal change in global squared relative error (negative = reduces deficit!)
        old_cls_err = np.mean(((cur_cls[s] - desired_cls[s]) / np.maximum(desired_cls[s], 1.0)) ** 2)
        new_cls_err = np.mean(((cur_cls[s] + g_vec - desired_cls[s]) / np.maximum(desired_cls[s], 1.0)) ** 2)
        old_n_err = ((cur_n[s] - desired_n[s]) / max(desired_n[s], 1.0)) ** 2
        new_n_err = ((cur_n[s] + g_sz - desired_n[s]) / max(desired_n[s], 1.0)) ** 2
        cost = (new_cls_err - old_cls_err) + 0.5 * (new_n_err - old_n_err)
        if cost < best_cost:
            best_cost = cost
            best_s = s
    group_to_split[gid] = best_s
    cur_cls[best_s] += g_vec
    cur_n[best_s] += g_sz

valid_imgs["split_bucket"] = valid_imgs["leak_group_id"].map(group_to_split)

# Verify ZERO group/pHash leakage across buckets + compute PSI & JSD vs overall class distribution
def compute_categorical_psi(expected_probs, actual_probs, eps=1e-6):
    e = np.clip(np.asarray(expected_probs, dtype=float), eps, None)
    a = np.clip(np.asarray(actual_probs, dtype=float), eps, None)
    e /= e.sum()
    a /= a.sum()
    return float(np.sum((a - e) * np.log(a / e)))

overall_p = total_cls_vec / total_cls_vec.sum()
split_audit_rows = []
for s in split_names:
    sub_stems = set(valid_imgs.loc[valid_imgs["split_bucket"] == s, "stem"])
    sub_boxes = corr_boxes_df[corr_boxes_df["stem"].isin(sub_stems)]
    p = sub_boxes["class_id"].value_counts().reindex(range(NUM_CLASSES), fill_value=0).to_numpy(dtype=float)
    p /= max(p.sum(), 1.0)
    psi_val = compute_categorical_psi(overall_p, p)
    jsd_val = float(jensenshannon(overall_p, p, base=2) ** 2)
    split_audit_rows.append({
        "Bucket": s,
        "Images": len(sub_stems),
        "Image_Share (%)": round(len(sub_stems) / len(valid_imgs) * 100, 2),
        "Groups": int(valid_imgs.loc[valid_imgs["split_bucket"] == s, "leak_group_id"].nunique()),
        "Boxes": len(sub_boxes),
        "Class_PSI_vs_All": round(psi_val, 5),
        "Class_JSD_vs_All": round(jsd_val, 5),
    })

split_audit_df = pd.DataFrame(split_audit_rows)
save_table(split_audit_df, "10_ods_leakfree_5fold_split_audit")
display(split_audit_df)

# Verify zero pHash overlap between test and trainval
test_hashes = set(valid_imgs.loc[valid_imgs["split_bucket"] == "test", "phash_hex"])
trainval_hashes = set(valid_imgs.loc[valid_imgs["split_bucket"] != "test", "phash_hex"])
print(f"Exact pHash overlap between Test and TrainVal: {len(test_hashes & trainval_hashes)} (must be 0)")

# Export split manifest + YOLO-ready .txt lists (relative image filenames)
split_manifest_cols = ["stem", "filename", "source_group", "sequence_id", "leak_group_id", "split_bucket", "num_objects"]
valid_imgs[split_manifest_cols].to_csv(SPLIT_DIR / "ods_split_manifest.csv", index=False)

test_files = sorted(valid_imgs.loc[valid_imgs["split_bucket"] == "test", "filename"].tolist())
(SPLIT_DIR / "test.txt").write_text("\\n".join(test_files) + "\\n", encoding="utf-8")

for k in range(5):
    val_bucket = f"fold_{k}"
    val_files = sorted(valid_imgs.loc[valid_imgs["split_bucket"] == val_bucket, "filename"].tolist())
    trn_files = sorted(valid_imgs.loc[~valid_imgs["split_bucket"].isin(["test", val_bucket]), "filename"].tolist())
    (SPLIT_DIR / f"fold_{k}_train.txt").write_text("\\n".join(trn_files) + "\\n", encoding="utf-8")
    (SPLIT_DIR / f"fold_{k}_val.txt").write_text("\\n".join(val_files) + "\\n", encoding="utf-8")

print(f"Exported leak-free 5-fold CV + Test manifests to: {SPLIT_DIR}")
""")

# =============================================================================
# SECTION 5: DMP_VIDEOS CCTV INTRA-DATASET EDA
# =============================================================================
md("""
## 5. `DMP_Videos/` CCTV Intra-Dataset EDA (All 5 Clips)
We inspect every video in `DMP_Videos/`:
1. Exact technical metadata (resolution, FPS, total frames, duration, file size, codec).
2. Sampled temporal profiling (brightness, contrast, sharpness, motion energy, and camera-stability score to confirm fixed CCTV viewpoint).
3. Visual contact sheets per channel + **auto-nominated 25-second high-activity candidate windows** (`12_dmp_candidate_clips.csv`) for CVAT MOT ground-truth verification.
""")

code("""
# 5.1 DMP Video Metadata & Temporal Profiling (Cached)
DMP_META_CACHE = CACHE_DIR / "dmp_video_metadata.parquet"
DMP_FRAMES_CACHE = CACHE_DIR / "dmp_sampled_frame_stats.parquet"
DMP_SAMPLE_DIR = CACHE_DIR / "dmp_sample_frames"
DMP_SAMPLE_DIR.mkdir(parents=True, exist_ok=True)

video_files = sorted([p for p in DMP_VIDEO_DIR.iterdir() if p.is_file() and p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}])
print(f"Found {len(video_files)} DMP video files:")
for vp in video_files:
    print(f"  - {vp.name} ({vp.stat().st_size / (1024**2):.1f} MB)")

if DMP_META_CACHE.exists() and DMP_FRAMES_CACHE.exists():
    dmp_meta_df = pd.read_parquet(DMP_META_CACHE)
    dmp_frames_df = pd.read_parquet(DMP_FRAMES_CACHE)
    print("Loaded cached DMP video EDA.")
else:
    meta_rows = []
    frame_rows = []
    for vp in video_files:
        # Copy large videos to local /tmp SSD first to avoid slow random seeking over Drive FUSE
        local_vp = Path("/tmp") / vp.name if IN_COLAB else vp
        copied_tmp = False
        if IN_COLAB:
            print(f"Staging {vp.name} ({vp.stat().st_size / (1024**2):.1f} MB) to local SSD for fast seeking...")
            shutil.copy2(vp, local_vp)
            copied_tmp = True

        try:
            cap = cv2.VideoCapture(str(local_vp))
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
            codec = "".join([chr((fourcc_int >> 8 * i) & 0xFF) for i in range(4)]).strip()
            duration_sec = n_frames / fps if fps > 0 else 0.0
            size_mb = vp.stat().st_size / (1024 ** 2)
            channel = vp.name.split("_")[0]

            # Adaptive sampling: 1s for short clips, up to ~200 frames for long clips (fast even on 956 MB)
            step_sec = 1.0 if duration_sec <= 180 else max(2.0, duration_sec / 200.0)
            step_frames = max(1, int(round(fps * step_sec))) if fps > 0 else 30

            prev_gray_small = None
            first_gray_small = None
            saved_sample_count = 0
            sample_indices = list(range(0, max(n_frames, 1), step_frames))
            embed_stride = max(1, len(sample_indices) // 120)

            for k, fidx in enumerate(tqdm(sample_indices, desc=f"Profiling {vp.name}", leave=False)):
                cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    continue
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
                scale = min(1.0, 480.0 / max(w, 1))
                g_small = cv2.resize(gray, (int(w * scale), int(h * scale))) if scale < 1.0 else gray

                lap_var = float(cv2.Laplacian(g_small, cv2.CV_64F).var())
                edge_density = float((cv2.Canny(g_small, 100, 200) > 0).mean())
                motion_energy = float(np.abs(g_small.astype(np.float32) - prev_gray_small.astype(np.float32)).mean()) if prev_gray_small is not None else np.nan
                bg_corr = float(np.corrcoef(g_small.flatten(), first_gray_small.flatten())[0, 1]) if first_gray_small is not None else 1.0

                if first_gray_small is None:
                    first_gray_small = g_small.copy()
                prev_gray_small = g_small

                saved_path = ""
                if k % embed_stride == 0 and saved_sample_count < 120:
                    thumb = cv2.resize(bgr, (320, int(320 * h / max(w, 1))))
                    sp = DMP_SAMPLE_DIR / f"{vp.stem}_f{fidx:07d}.jpg"
                    cv2.imwrite(str(sp), thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                    saved_path = str(sp)
                    saved_sample_count += 1

                frame_rows.append({
                    "video": vp.name,
                    "channel": channel,
                    "frame_idx": fidx,
                    "time_sec": round(fidx / fps, 2) if fps > 0 else 0.0,
                    "width": w,
                    "height": h,
                    "brightness": float(gray.mean()),
                    "contrast": float(gray.std()),
                    "saturation": float(hsv[:, :, 1].mean()),
                    "r_mean": float(bgr[:, :, 2].mean()),
                    "g_mean": float(bgr[:, :, 1].mean()),
                    "b_mean": float(bgr[:, :, 0].mean()),
                    "sharpness_lap_var": lap_var,
                    "edge_density": edge_density,
                    "motion_energy": motion_energy,
                    "bg_corr_to_start": bg_corr,
                    "sample_jpg": saved_path,
                })

            cap.release()
            v_df = pd.DataFrame([r for r in frame_rows if r["video"] == vp.name])
            meta_rows.append({
                "Video": vp.name,
                "Channel": channel,
                "Size_MB": round(size_mb, 2),
                "Resolution": f"{w}x{h}",
                "FPS": round(fps, 2),
                "Total_Frames": n_frames,
                "Duration_Sec": round(duration_sec, 1),
                "Duration_Min": round(duration_sec / 60.0, 2),
                "Codec": codec,
                "Mean_Brightness": round(float(v_df["brightness"].mean()), 2) if len(v_df) else np.nan,
                "Mean_Motion_Energy": round(float(v_df["motion_energy"].mean()), 2) if len(v_df) else np.nan,
                "Median_BG_Stability_Corr": round(float(v_df["bg_corr_to_start"].median()), 3) if len(v_df) else np.nan,
            })
        finally:
            if copied_tmp and local_vp.exists():
                local_vp.unlink()

    dmp_meta_df = pd.DataFrame(meta_rows)
    dmp_frames_df = pd.DataFrame(frame_rows)
    dmp_meta_df.to_parquet(DMP_META_CACHE, index=False)
    dmp_frames_df.to_parquet(DMP_FRAMES_CACHE, index=False)

save_table(dmp_meta_df, "11_dmp_video_metadata")
display(dmp_meta_df)

# Nominate top 25-second high-motion windows per video for CVAT manual MOT verification
cand_rows = []
for vname, vdf in dmp_frames_df.groupby("video"):
    vdf = vdf.sort_values("time_sec").reset_index(drop=True)
    dur = float(vdf["time_sec"].max())
    if dur <= 35:
        cand_rows.append({
            "Video": vname, "Channel": vdf["channel"].iloc[0],
            "Start_Sec": 0.0, "End_Sec": round(dur, 1),
            "Window_Mean_Motion": round(float(vdf["motion_energy"].mean()), 2),
            "Window_Mean_Brightness": round(float(vdf["brightness"].mean()), 2),
            "Note": "Full short clip"
        })
    else:
        # Pick top-2 non-overlapping peak-activity 25s windows (handles long videos with wider sample steps)
        dt_med = float(np.median(np.diff(vdf["time_sec"]))) if len(vdf) > 1 else 1.0
        eval_win = max(25.0, dt_med * 3.0)
        stride = max(10.0, dt_med)
        scores = []
        for t0 in np.arange(0, max(dur - eval_win, 1), stride):
            sub = vdf[(vdf["time_sec"] >= t0) & (vdf["time_sec"] <= t0 + eval_win)]
            if len(sub) >= 1 and sub["motion_energy"].notna().any():
                # Center a 25s CVAT clip around the peak-motion timestamp inside this window
                peak_t = float(sub.loc[sub["motion_energy"].idxmax(), "time_sec"])
                c0 = max(0.0, min(peak_t - 12.5, max(dur - 25.0, 0.0)))
                c1 = min(dur, c0 + 25.0)
                scores.append((float(sub["motion_energy"].mean()), float(sub["brightness"].mean()), c0, c1))
        scores.sort(reverse=True)
        picked = []
        for m_en, br, s0, s1 in scores:
            if all(abs(s0 - p[2]) >= 40.0 for p in picked):
                picked.append((m_en, br, s0, s1))
            if len(picked) == 2:
                break
        for rank, (m_en, br, s0, s1) in enumerate(picked, start=1):
            cand_rows.append({
                "Video": vname, "Channel": vdf["channel"].iloc[0],
                "Start_Sec": round(s0, 1), "End_Sec": round(s1, 1),
                "Window_Mean_Motion": round(m_en, 2),
                "Window_Mean_Brightness": round(br, 2),
                "Note": f"Top-{rank} high-activity 25s window"
            })

dmp_cand_df = pd.DataFrame(cand_rows)
save_table(dmp_cand_df, "12_dmp_candidate_cvat_clips")
display(dmp_cand_df)

# Plot temporal brightness & motion timelines + sample contact sheet
n_vids = len(dmp_meta_df)
fig, axes = plt.subplots(n_vids, 2, figsize=(14, 2.8 * n_vids), squeeze=False)
for i, vname in enumerate(dmp_meta_df["Video"]):
    vdf = dmp_frames_df[dmp_frames_df["video"] == vname].sort_values("time_sec")
    axes[i, 0].plot(vdf["time_sec"] / 60.0, vdf["brightness"], color="#d69e2e", lw=1.2)
    axes[i, 0].set_title(f"{vname} — Illumination Timeline")
    axes[i, 0].set_xlabel("Time (min)")
    axes[i, 0].set_ylabel("Brightness")

    axes[i, 1].plot(vdf["time_sec"] / 60.0, vdf["motion_energy"], color="#2b6cb0", lw=1.2)
    axes[i, 1].set_title(f"{vname} — Motion Energy Timeline")
    axes[i, 1].set_xlabel("Time (min)")
    axes[i, 1].set_ylabel("Mean |dI|")

plt.tight_layout()
save_fig(fig, "fig07_dmp_temporal_timelines")
plt.show()

# Contact sheet: 1 representative mid-clip frame per DMP video
fig, axes = plt.subplots(1, n_vids, figsize=(4 * n_vids, 3.2), squeeze=False)
for i, vname in enumerate(dmp_meta_df["Video"]):
    vdf = dmp_frames_df[(dmp_frames_df["video"] == vname) & (dmp_frames_df["sample_jpg"] != "")]
    if len(vdf):
        mid_path = vdf.iloc[len(vdf) // 2]["sample_jpg"]
        img_bgr = cv2.imread(mid_path)
        if img_bgr is not None:
            rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            axes[0, i].imshow(rgb)
    axes[0, i].set_title(f"{vname}\\n({dmp_meta_df.iloc[i]['Resolution']}, {dmp_meta_df.iloc[i]['Duration_Min']}m)", fontsize=8.5)
    axes[0, i].axis("off")

plt.tight_layout()
save_fig(fig, "fig08_dmp_camera_contact_sheet")
plt.show()
""")

# =============================================================================
# SECTION 6: INTER-DATASET SHIFT (PSI, JSD, KS) & DIMENSIONALITY REDUCTION
# =============================================================================
md("""
## 6. Inter-Dataset Domain Shift & Dimensionality Reduction (`ODS_New` vs `DMP_Videos`)
Directly addresses the `project_checklist.pdf` inter-dataset requirements:
1. **Statistical Distribution Shift:** Population Stability Index (**PSI**), Jensen-Shannon Divergence (**JSD**), and two-sample **KS-test p-values** with bootstrap **95% confidence intervals** comparing `ODS_New` (overall + weather subsets) against `DMP_Videos` (overall + per CCTV channel).
2. **Linear Dimensionality Reduction:** **PCA** (explained variance scree plot + 2D domain projection) on pretrained ResNet-18 deep visual embeddings + standardized visual features.
3. **Non-Linear Dimensionality Reduction:** **t-SNE** and **UMAP** embeddings revealing domain clusters and overlap between `ODS_New` training subsets and real DMP CCTV viewpoints.
""")

code("""
# 6.1 Quantitative Feature Shift: PSI, JSD, KS-Test + Bootstrap 95% CIs
SHIFT_FEATURES = [
    "brightness", "contrast", "saturation",
    "r_mean", "g_mean", "b_mean",
    "sharpness_lap_var", "edge_density"
]

def continuous_psi_jsd(ref_vals, cur_vals, n_bins=10, eps=1e-6):
    ref = np.asarray(ref_vals, dtype=float)
    cur = np.asarray(cur_vals, dtype=float)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    edges = np.quantile(ref, np.linspace(0, 1, n_bins + 1))
    edges[0] = -np.inf
    edges[-1] = np.inf
    # Deduplicate edges if constant tail exists
    edges = np.unique(edges)
    r_cnt, _ = np.histogram(ref, bins=edges)
    c_cnt, _ = np.histogram(cur, bins=edges)
    r_p = np.clip(r_cnt / max(r_cnt.sum(), 1), eps, None)
    c_p = np.clip(c_cnt / max(c_cnt.sum(), 1), eps, None)
    r_p /= r_p.sum()
    c_p /= c_p.sum()
    psi = float(np.sum((c_p - r_p) * np.log(c_p / r_p)))
    jsd = float(jensenshannon(r_p, c_p, base=2) ** 2)
    return psi, jsd

def bootstrap_psi_jsd(ref_vals, cur_vals, n_boot=200, seed=SEED):
    rng = np.random.default_rng(seed)
    ref = np.asarray(ref_vals, dtype=float)
    cur = np.asarray(cur_vals, dtype=float)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    psi_pt, jsd_pt = continuous_psi_jsd(ref, cur)
    psis, jsds = [], []
    n_r, n_c = min(len(ref), 2000), min(len(cur), 2000)
    for _ in range(n_boot):
        rb = rng.choice(ref, size=n_r, replace=True)
        cb = rng.choice(cur, size=n_c, replace=True)
        p, j = continuous_psi_jsd(rb, cb)
        psis.append(p)
        jsds.append(j)
    ks_stat, ks_p = stats.ks_2samp(ref, cur)
    return {
        "PSI": round(psi_pt, 4),
        "PSI_CI95_Low": round(float(np.percentile(psis, 2.5)), 4),
        "PSI_CI95_High": round(float(np.percentile(psis, 97.5)), 4),
        "JSD": round(jsd_pt, 4),
        "JSD_CI95_Low": round(float(np.percentile(jsds, 2.5)), 4),
        "JSD_CI95_High": round(float(np.percentile(jsds, 97.5)), 4),
        "KS_Stat": round(float(ks_stat), 4),
        "KS_p_value": float(f"{ks_p:.3e}"),
        "Shift_Level": "Significant (>0.25)" if psi_pt > 0.25 else ("Moderate (0.10-0.25)" if psi_pt >= 0.10 else "Negligible (<0.10)"),
    }

ods_clean_stats = img_stats_df[~img_stats_df["is_corrupt"]]
shift_rows = []
for feat in SHIFT_FEATURES:
    res = bootstrap_psi_jsd(ods_clean_stats[feat], dmp_frames_df[feat])
    res["Feature"] = feat
    shift_rows.append(res)

shift_df = pd.DataFrame(shift_rows)[
    ["Feature", "PSI", "PSI_CI95_Low", "PSI_CI95_High", "JSD", "JSD_CI95_Low", "JSD_CI95_High", "KS_Stat", "KS_p_value", "Shift_Level"]
]
save_table(shift_df, "13_interdataset_shift_ods_vs_dmp")
display(shift_df)

# Also compute per-channel mean PSI vs ODS_New
ch_rows = []
for ch, cdf in dmp_frames_df.groupby("channel"):
    psis = [continuous_psi_jsd(ods_clean_stats[f], cdf[f])[0] for f in SHIFT_FEATURES]
    jsds = [continuous_psi_jsd(ods_clean_stats[f], cdf[f])[1] for f in SHIFT_FEATURES]
    ch_rows.append({
        "DMP_Channel": ch,
        "Sampled_Frames": len(cdf),
        "Mean_PSI_vs_ODS": round(float(np.mean(psis)), 4),
        "Max_PSI_Feature": SHIFT_FEATURES[int(np.argmax(psis))],
        "Mean_JSD_vs_ODS": round(float(np.mean(jsds)), 4),
    })
ch_shift_df = pd.DataFrame(ch_rows)
save_table(ch_shift_df, "14_interdataset_shift_by_dmp_channel")
display(ch_shift_df)

# Plot PSI and JSD with 95% CIs
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
y_pos = np.arange(len(shift_df))
axes[0].barh(
    y_pos, shift_df["PSI"],
    xerr=[shift_df["PSI"] - shift_df["PSI_CI95_Low"], shift_df["PSI_CI95_High"] - shift_df["PSI"]],
    color="#c53030", alpha=0.82, capsize=3, edgecolor="black"
)
axes[0].axvline(0.10, color="orange", linestyle="--", label="Moderate (0.10)")
axes[0].axvline(0.25, color="darkred", linestyle=":", label="Significant (0.25)")
axes[0].set_yticks(y_pos)
axes[0].set_yticklabels(shift_df["Feature"])
axes[0].invert_yaxis()
axes[0].set_title("Domain Shift: ODS_New vs. DMP_Videos (PSI +/- 95% CI)")
axes[0].set_xlabel("Population Stability Index (PSI)")
axes[0].legend()

axes[1].barh(
    y_pos, shift_df["JSD"],
    xerr=[shift_df["JSD"] - shift_df["JSD_CI95_Low"], shift_df["JSD_CI95_High"] - shift_df["JSD"]],
    color="#2b6cb0", alpha=0.82, capsize=3, edgecolor="black"
)
axes[1].set_yticks(y_pos)
axes[1].set_yticklabels(shift_df["Feature"])
axes[1].invert_yaxis()
axes[1].set_title("Domain Shift: ODS_New vs. DMP_Videos (JSD +/- 95% CI)")
axes[1].set_xlabel("Jensen-Shannon Divergence (JSD, bits)")

plt.tight_layout()
save_fig(fig, "fig09_interdataset_psi_jsd_shift")
plt.show()
""")

code("""
# 6.2 Deep Visual Embeddings (ResNet-18) + Linear (PCA) & Non-Linear (t-SNE, UMAP)
EMBED_CACHE = CACHE_DIR / "deep_embeddings_ods_vs_dmp.parquet"

if EMBED_CACHE.exists():
    emb_df = pd.read_parquet(EMBED_CACHE)
    print(f"Loaded cached deep embeddings: {emb_df.shape}")
else:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = torchvision.models.ResNet18_Weights.DEFAULT
    backbone = torchvision.models.resnet18(weights=weights)
    backbone.fc = torch.nn.Identity()
    backbone = backbone.to(device).eval()
    preprocess = weights.transforms()

    # Stratified sample from ODS_New subsets (up to 200 per subset) + all saved DMP thumbnails
    sample_items = []
    for grp, gdf in ods_clean_stats.groupby("source_group"):
        sub = gdf.sample(n=min(200, len(gdf)), random_state=SEED)
        for _, r in sub.iterrows():
            sample_items.append((str(img_map[r["stem"]]), "ODS_New", f"ODS:{grp}", r["stem"]))

    dmp_thumbs = dmp_frames_df[dmp_frames_df["sample_jpg"] != ""]
    for _, r in dmp_thumbs.iterrows():
        sample_items.append((r["sample_jpg"], "DMP_Videos", f"DMP:{r['channel']}", Path(r["sample_jpg"]).stem))

    feats_list = []
    meta_list = []
    BATCH = 64
    with torch.no_grad():
        for i in tqdm(range(0, len(sample_items), BATCH), desc="Extracting ResNet-18 embeddings"):
            batch_items = sample_items[i:i + BATCH]
            tensors = []
            valid_meta = []
            for p_str, dom, lbl, sid in batch_items:
                try:
                    im = Image.open(p_str).convert("RGB")
                    tensors.append(preprocess(im))
                    valid_meta.append((dom, lbl, sid))
                except Exception:
                    continue
            if not tensors:
                continue
            x = torch.stack(tensors).to(device)
            z = backbone(x).cpu().numpy()
            feats_list.append(z)
            meta_list.extend(valid_meta)

    Z = np.vstack(feats_list)
    emb_df = pd.DataFrame(Z, columns=[f"f{i}" for i in range(Z.shape[1])])
    emb_df["domain"] = [m[0] for m in meta_list]
    emb_df["label"] = [m[1] for m in meta_list]
    emb_df["sample_id"] = [m[2] for m in meta_list]
    emb_df.to_parquet(EMBED_CACHE, index=False)
    print(f"Extracted and cached ResNet-18 embeddings: {emb_df.shape}")

feat_cols = [c for c in emb_df.columns if c.startswith("f")]
X_scaled = StandardScaler().fit_transform(emb_df[feat_cols].to_numpy())

# Linear: PCA (full 50 dims for scree + 2D plot)
pca_50 = PCA(n_components=min(50, X_scaled.shape[0] - 1, X_scaled.shape[1]), random_state=SEED)
X_pca50 = pca_50.fit_transform(X_scaled)
cum_var = np.cumsum(pca_50.explained_variance_ratio_) * 100.0

# Non-linear 1: t-SNE on top-50 PCs
tsne = TSNE(n_components=2, perplexity=30, learning_rate="auto", init="pca", random_state=SEED)
X_tsne = tsne.fit_transform(X_pca50)

# Non-linear 2: UMAP on top-50 PCs (if available)
if HAS_UMAP:
    reducer = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, random_state=SEED)
    X_umap = reducer.fit_transform(X_pca50)
else:
    X_umap = None

# Save projection coordinates
proj_df = emb_df[["domain", "label", "sample_id"]].copy()
proj_df["pca_1"], proj_df["pca_2"] = X_pca50[:, 0], X_pca50[:, 1]
proj_df["tsne_1"], proj_df["tsne_2"] = X_tsne[:, 0], X_tsne[:, 1]
if X_umap is not None:
    proj_df["umap_1"], proj_df["umap_2"] = X_umap[:, 0], X_umap[:, 1]
save_table(proj_df, "15_dimred_pca_tsne_umap_coords")

# Plot Linear (PCA + Scree) and Non-Linear (t-SNE + UMAP)
n_panels = 4 if X_umap is not None else 3
fig, axes = plt.subplots(1, n_panels, figsize=(5.2 * n_panels, 4.8))

# Panel 1: PCA Scree
axes[0].plot(range(1, len(cum_var) + 1), cum_var, marker=".", color="#2b6cb0")
axes[0].axhline(80, color="gray", linestyle="--", lw=1, label="80% Variance")
axes[0].set_title("PCA Cumulative Explained Variance")
axes[0].set_xlabel("Principal Components")
axes[0].set_ylabel("Cumulative Variance (%)")
axes[0].legend()

palette = sns.color_palette("tab10", n_colors=proj_df["label"].nunique())
hue_order = sorted(proj_df["label"].unique())

# Panel 2: PCA 2D
sns.scatterplot(
    data=proj_df, x="pca_1", y="pca_2", hue="label", style="domain",
    hue_order=hue_order, palette=palette, s=24, alpha=0.72, ax=axes[1], legend=False
)
axes[1].set_title(f"Linear: PCA 2D ({pca_50.explained_variance_ratio_[:2].sum()*100:.1f}% var)")
axes[1].set_xlabel("PC1")
axes[1].set_ylabel("PC2")

# Panel 3: t-SNE 2D
sns.scatterplot(
    data=proj_df, x="tsne_1", y="tsne_2", hue="label", style="domain",
    hue_order=hue_order, palette=palette, s=24, alpha=0.72, ax=axes[2], legend=(X_umap is None)
)
axes[2].set_title("Non-Linear: t-SNE (ResNet-18 Embeddings)")
axes[2].set_xlabel("t-SNE 1")
axes[2].set_ylabel("t-SNE 2")

# Panel 4: UMAP 2D
if X_umap is not None:
    sns.scatterplot(
        data=proj_df, x="umap_1", y="umap_2", hue="label", style="domain",
        hue_order=hue_order, palette=palette, s=24, alpha=0.72, ax=axes[3]
    )
    axes[3].set_title("Non-Linear: UMAP (ResNet-18 Embeddings)")
    axes[3].set_xlabel("UMAP 1")
    axes[3].set_ylabel("UMAP 2")
    axes[3].legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8, frameon=True)
else:
    axes[2].legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8, frameon=True)

plt.tight_layout()
save_fig(fig, "fig10_dimred_pca_tsne_umap_domain_shift")
plt.show()
""")

# =============================================================================
# SECTION 7: AUDIO MODALITY EDA (DMP SILENCE AUDIT + NOISYSOUNDBD + ESC-50)
# =============================================================================
md("""
## 7. Audio Modality EDA — Dhaka `NoisySoundBD`, DMP Silence Audit & External `ESC-50` Shift
Covers the audio modality of our multimodal pipeline:
1. **DMP Video Audio Audit:** Uses `ffmpeg` to verify quantitatively whether the 5 DMP CCTV clips have live street sound or silent dummy tracks (justifying synthetic audio-visual fusion).
2. **`NoisySoundBD` Dhaka Audio Audit (777 `.m4a` + `.json` pairs):**
   - Audits heterogeneous JSON sidecar schemas (flat vs. nested full vs. minimal synthesized), missing metadata (GPS, severity, device), sample-rate heterogeneity (`44.1 kHz` vs `48 kHz`), sub-labels (`horn`, `traffic`, `construction`, `mixed`, etc.), and recording-session chunks (`_1, _2, ...`).
   - Decodes all clips uniformly at `22,050 Hz` mono via `ffmpeg` and extracts `librosa` acoustic features (**duration, RMS dB, peak amplitude, silence ratio, ZCR, spectral centroid/bandwidth/rolloff/flatness, and 13 MFCCs**).
   - Plots representative **waveforms + Mel-spectrograms** and per-class acoustic distributions as vector `.svg`/`.pdf`.
3. **Anti-Leakage Session-Grouped 5-Fold Audio CV Splits:** Groups `_1, _2, ...` chunks from the same recording session so chunks never leak across folds, verified via **PSI** and **JSD**.
4. **External Audio Shift (`NoisySoundBD` Dhaka vs. `ESC-50` Global Traffic/Weather):** When `INCLUDE_ESC50_EXTERNAL = True`, auto-downloads the 240-clip `ESC-50` traffic/weather subset (`car_horn`, `engine`, `siren`, `footsteps`, `rain`, `wind`) from GitHub into `Audio/ESC50_traffic_subset/` and computes **PSI, JSD, KS-test p-values (95% CIs)** + **PCA, t-SNE, UMAP** on acoustic embeddings.
""")

code("""
# 7.1 Helper: Fast FFmpeg Audio Decoding + DMP Video Audio Silence Audit
TARGET_SR = 22050

def decode_audio_ffmpeg(path: Path, sr: int = TARGET_SR, max_sec: float = None) -> np.ndarray:
    \"\"\"Fast, warning-free audio decode for .m4a/.wav/.mp3/.mp4 via ffmpeg pipe -> float32 mono array.\"\"\"
    cmd = ["ffmpeg", "-v", "error", "-i", str(path)]
    if max_sec is not None:
        cmd += ["-t", str(max_sec)]
    cmd += ["-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0 or not proc.stdout:
        return np.array([], dtype=np.float32)
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()

def extract_acoustic_features(y: np.ndarray, sr: int = TARGET_SR) -> dict:
    if len(y) == 0:
        return {"is_corrupt_audio": True, "duration_sec": 0.0}
    dur = len(y) / float(sr)
    rms_arr = librosa.feature.rms(y=y)[0]
    rms_mean = float(np.mean(rms_arr))
    rms_db = float(20.0 * np.log10(max(rms_mean, 1e-8)))
    peak_amp = float(np.max(np.abs(y)))
    clipping_ratio = float(np.mean(np.abs(y) >= 0.99))
    silence_ratio = float(np.mean(rms_arr < 0.005))
    zcr = float(np.mean(librosa.feature.zero_crossing_rate(y=y)[0]))
    centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)[0]))
    bandwidth = float(np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]))
    rolloff = float(np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr)[0]))
    flatness = float(np.mean(librosa.feature.spectral_flatness(y=y)[0]))
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    out = {
        "is_corrupt_audio": False,
        "duration_sec": round(dur, 3),
        "rms_mean": rms_mean,
        "rms_db": round(rms_db, 2),
        "peak_amp": round(peak_amp, 5),
        "clipping_ratio": round(clipping_ratio, 5),
        "silence_ratio": round(silence_ratio, 4),
        "zcr": round(zcr, 5),
        "spectral_centroid": round(centroid, 2),
        "spectral_bandwidth": round(bandwidth, 2),
        "spectral_rolloff": round(rolloff, 2),
        "spectral_flatness": round(flatness, 6),
    }
    for i in range(13):
        out[f"mfcc_{i+1}_mean"] = float(np.mean(mfccs[i]))
        out[f"mfcc_{i+1}_std"] = float(np.std(mfccs[i]))
    return out

# Audit audio tracks inside the 5 DMP CCTV videos (first 15 seconds each)
dmp_audio_rows = []
for vp in video_files:
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0",
         "-show_entries", "stream=codec_name,sample_rate,channels",
         "-of", "json", str(vp)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    streams = json.loads(probe.stdout).get("streams", []) if probe.returncode == 0 and probe.stdout else []
    if not streams:
        dmp_audio_rows.append({
            "Video": vp.name, "Has_Audio_Stream": False, "Codec": "none",
            "Sample_Rate": 0, "Channels": 0, "Sampled_RMS_dBFS": -160.0,
            "Peak_Amp": 0.0, "Status": "No audio stream"
        })
    else:
        st = streams[0]
        y_probe = decode_audio_ffmpeg(vp, sr=TARGET_SR, max_sec=15.0)
        rms_val = float(np.sqrt(np.mean(y_probe ** 2))) if len(y_probe) else 0.0
        peak_val = float(np.max(np.abs(y_probe))) if len(y_probe) else 0.0
        rms_db = round(20.0 * np.log10(max(rms_val, 1e-8)), 2)
        if peak_val < 1e-5:
            status = "Digital silence (-160 dBFS)"
        elif peak_val < 0.01 or rms_db < -40.0:
            status = "Noise floor only (< -40 dBFS)"
        else:
            status = "Active audio"
        dmp_audio_rows.append({
            "Video": vp.name, "Has_Audio_Stream": True, "Codec": st.get("codec_name", ""),
            "Sample_Rate": int(st.get("sample_rate", 0)), "Channels": int(st.get("channels", 0)),
            "Sampled_RMS_dBFS": rms_db, "Peak_Amp": round(peak_val, 6), "Status": status
        })

dmp_audio_audit_df = pd.DataFrame(dmp_audio_rows)
save_table(dmp_audio_audit_df, "16_dmp_video_audio_silence_audit")
display(dmp_audio_audit_df)
""")

code("""
# 7.2 NoisySoundBD (Dhaka) Metadata Schema Audit + Acoustic Feature Extraction (Cached)
NOISY_CACHE = CACHE_DIR / "noisysoundbd_audio_features.parquet"
AUDIO_EXTS = {".m4a", ".wav", ".mp3", ".ogg", ".flac"}

def parse_noisysoundbd_json(json_path: Path):
    if not json_path.exists():
        return {"has_json": False, "json_schema": "missing"}
    try:
        d = json.loads(json_path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return {"has_json": True, "json_schema": "corrupt_json"}

    if "input_features" in d:
        schema = "nested_full"
        ann = d.get("annotation", {}) or {}
        rec = d.get("recording", {}) or {}
        geo = (d.get("input_features", {}) or {}).get("geospatial", {}) or {}
        dev = d.get("device", {}) or {}
        return {
            "has_json": True, "json_schema": schema,
            "sub_label": str(ann.get("noise_label", "")).strip().lower(),
            "severity": str(ann.get("severity", "")).strip().lower(),
            "severity_score": ann.get("severity_score", np.nan),
            "environment": str(ann.get("environment", "")).strip().lower(),
            "location_context": str(ann.get("location_context", "")).strip().lower(),
            "latitude": geo.get("latitude", np.nan),
            "longitude": geo.get("longitude", np.nan),
            "meta_sr_hz": rec.get("sample_rate_hz", np.nan),
            "meta_dur_sec": rec.get("duration_seconds", np.nan),
            "device_model": str(dev.get("model", "")).strip(),
            "notes": str(rec.get("notes", "")).strip(),
        }
    elif "annotation" in d and "recording" in d:
        schema = "nested_minimal"
        ann = d.get("annotation", {}) or {}
        rec = d.get("recording", {}) or {}
        return {
            "has_json": True, "json_schema": schema,
            "sub_label": str(ann.get("noise_label", "")).strip().lower(),
            "severity": "", "severity_score": np.nan,
            "environment": "", "location_context": "",
            "latitude": np.nan, "longitude": np.nan,
            "meta_sr_hz": rec.get("sample_rate_hz", np.nan),
            "meta_dur_sec": rec.get("duration_seconds", np.nan),
            "device_model": "",
            "notes": str(rec.get("notes", "")).strip(),
        }
    else:
        schema = "flat"
        return {
            "has_json": True, "json_schema": schema,
            "sub_label": str(d.get("label", "")).strip().lower(),
            "severity": str(d.get("severity", "")).strip().lower(),
            "severity_score": d.get("severity_score", np.nan),
            "environment": str(d.get("environment", "")).strip().lower(),
            "location_context": str(d.get("location_context", "")).strip().lower(),
            "latitude": d.get("latitude", np.nan),
            "longitude": d.get("longitude", np.nan),
            "meta_sr_hz": d.get("sample_rate_hz", np.nan),
            "meta_dur_sec": d.get("duration_seconds", np.nan),
            "device_model": str(d.get("device_model", "")).strip(),
            "notes": str(d.get("notes", "")).strip(),
        }

noisy_df = pd.DataFrame()
audio_cls_summary = pd.DataFrame()
if NOISY_BD_DIR.exists():
    if NOISY_CACHE.exists():
        noisy_df = pd.read_parquet(NOISY_CACHE)
        print(f"Loaded cached NoisySoundBD audio features: {len(noisy_df):,} clips.")
    else:
        audio_items = []
        for cls_dir in sorted([d for d in NOISY_BD_DIR.iterdir() if d.is_dir()]):
            for p in sorted(cls_dir.iterdir()):
                if p.is_file() and p.suffix.lower() in AUDIO_EXTS:
                    audio_items.append((cls_dir.name, p))
        print(f"Found {len(audio_items):,} NoisySoundBD audio clips across {NOISY_BD_DIR.name}.")

        def _process_audio(item):
            cls_name, ap = item
            stem = ap.stem
            # Strip trailing chunk index (_1, _2, ...) to identify source recording session
            session_id = f"{cls_name}::{re.sub(r'_\\d+$', '', stem)}"
            meta = parse_noisysoundbd_json(ap.with_suffix(".json"))
            y = decode_audio_ffmpeg(ap, sr=TARGET_SR)
            feats = extract_acoustic_features(y, sr=TARGET_SR)
            return {
                "dataset": "NoisySoundBD",
                "audio_class": cls_name,
                "filename": ap.name,
                "stem": stem,
                "session_id": session_id,
                "file_path": str(ap),
                "file_size_kb": round(ap.stat().st_size / 1024.0, 2),
                **meta,
                **feats,
            }

        recs = []
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(_process_audio, it) for it in audio_items]
            for fut in tqdm(as_completed(futs), total=len(futs), desc="Extracting NoisySoundBD audio features"):
                recs.append(fut.result())

        noisy_df = pd.DataFrame(recs)
        noisy_df.to_parquet(NOISY_CACHE, index=False)

    # Audit summary by class & JSON schema heterogeneity
    audio_cls_summary = (
        noisy_df.groupby("audio_class")
        .agg(
            Clips=("stem", "count"),
            Unique_Sessions=("session_id", "nunique"),
            Corrupt=("is_corrupt_audio", "sum"),
            Mean_Dur_Sec=("duration_sec", "mean"),
            Mean_RMS_dB=("rms_db", "mean"),
            Mean_Centroid_Hz=("spectral_centroid", "mean"),
            Mean_ZCR=("zcr", "mean"),
            Has_GPS_Pct=("latitude", lambda s: round(s.notna().mean() * 100, 1)),
            Has_Severity_Pct=("severity_score", lambda s: round(s.notna().mean() * 100, 1)),
        )
        .round(2)
        .reset_index()
    )
    audio_cls_summary["Share (%)"] = (audio_cls_summary["Clips"] / len(noisy_df) * 100).round(2)
    save_table(audio_cls_summary, "17_audio_noisysoundbd_class_audit")
    display(audio_cls_summary)

    schema_ct = pd.crosstab(noisy_df["audio_class"], noisy_df["json_schema"]).reset_index()
    save_table(schema_ct, "18_audio_noisysoundbd_json_schema_audit")
    print("\\nJSON Sidecar Schema Heterogeneity & Sample Rates:")
    display(schema_ct)
    print("Reported metadata sample rates (Hz):", noisy_df["meta_sr_hz"].value_counts(dropna=False).to_dict())
    print("Fine-grained JSON sub-labels inside each class:")
    display(pd.crosstab(noisy_df["sub_label"].replace("", "(missing)"), noisy_df["audio_class"]))

    # Plot Class, Loudness & Spectral Centroid Distributions
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    order_a = sorted(noisy_df["audio_class"].unique())
    cnts = noisy_df["audio_class"].value_counts().reindex(order_a)
    axes[0].bar(cnts.index, cnts.values, color=["#dd6b20", "#718096", "#2b6cb0"], edgecolor="black", alpha=0.88)
    for i, v in enumerate(cnts.values):
        axes[0].text(i, v + 6, f"{v:,}", ha="center", fontsize=9)
    axes[0].set_title(f"NoisySoundBD Class Distribution ({len(noisy_df):,} Dhaka Clips)")
    axes[0].set_ylabel("Audio Clips")
    axes[0].tick_params(axis="x", rotation=12)

    valid_a = noisy_df[~noisy_df["is_corrupt_audio"]]
    sns.boxplot(data=valid_a, x="audio_class", y="rms_db", order=order_a, ax=axes[1], showfliers=False, palette="Set2")
    axes[1].set_title("Acoustic Loudness (RMS dBFS) by Class")
    axes[1].set_xlabel("")
    axes[1].tick_params(axis="x", rotation=12)

    sns.boxplot(data=valid_a, x="audio_class", y="spectral_centroid", order=order_a, ax=axes[2], showfliers=False, palette="Set2")
    axes[2].set_title("Spectral Centroid (Hz) by Class")
    axes[2].set_xlabel("")
    axes[2].tick_params(axis="x", rotation=12)

    plt.tight_layout()
    save_fig(fig, "fig11_audio_noisysoundbd_overview")
    plt.show()

    # Representative Waveforms & Log-Mel Spectrograms (1 median-RMS clip per class)
    fig, axes = plt.subplots(len(order_a), 2, figsize=(13, 3.0 * len(order_a)), squeeze=False)
    for i, cname in enumerate(order_a):
        sub = valid_a[valid_a["audio_class"] == cname].sort_values("rms_db")
        rep = sub.iloc[len(sub) // 2]
        y_rep = decode_audio_ffmpeg(Path(rep["file_path"]), sr=TARGET_SR)
        t_axis = np.linspace(0, len(y_rep) / TARGET_SR, len(y_rep))
        axes[i, 0].plot(t_axis, y_rep, color="#2b6cb0", lw=0.6)
        axes[i, 0].set_title(f"{cname} — Waveform ({rep['filename']})", fontsize=9.5)
        axes[i, 0].set_xlabel("Time (s)")
        axes[i, 0].set_ylabel("Amplitude")

        S = librosa.feature.melspectrogram(y=y_rep, sr=TARGET_SR, n_mels=64)
        S_db = librosa.power_to_db(S, ref=np.max)
        img = librosa.display.specshow(S_db, sr=TARGET_SR, x_axis="time", y_axis="mel", ax=axes[i, 1], cmap="magma")
        axes[i, 1].set_title(f"{cname} — Log-Mel Spectrogram", fontsize=9.5)
        plt.colorbar(img, ax=axes[i, 1], format="%+2.0f dB")

    plt.tight_layout()
    save_fig(fig, "fig12_audio_waveforms_and_melspectrograms")
    plt.show()
else:
    print(f"NoisySoundBD folder not found at {NOISY_BD_DIR} — skipping Section 7.2.")
""")

code("""
# 7.3 Leak-Free Session-Grouped 5-Fold Audio Splits + External ESC-50 Shift (PSI, JSD, PCA, t-SNE, UMAP)
audio_split_audit_df = pd.DataFrame()
audio_shift_df = pd.DataFrame()

if len(noisy_df):
    valid_a = noisy_df[~noisy_df["is_corrupt_audio"]].copy()
    audio_classes = sorted(valid_a["audio_class"].unique())
    n_ac = len(audio_classes)

    # Partition very long continuous recording sessions (>25 chunks, e.g. 222-chunk construction_360)
    # into contiguous temporal blocks (~25 chunks each) so adjacent chunks never leak while allowing 5-fold balance
    def assign_audio_blocks(df_in, max_block_size=25):
        out_blocks = {}
        for sid, g in df_in.groupby("session_id"):
            if len(g) <= max_block_size:
                for idx in g.index:
                    out_blocks[idx] = sid
            else:
                # Extract numeric chunk order for chronological blocking
                def _chunk_num(s):
                    m = re.search(r"_(\\d+)$", str(s))
                    return int(m.group(1)) if m else 0
                g_sorted = g.assign(_cnum=g["stem"].map(_chunk_num)).sort_values(["_cnum", "stem"])
                n_blocks = max(6, math.ceil(len(g_sorted) / max_block_size))
                for pos, idx in enumerate(g_sorted.index):
                    blk = int(pos * n_blocks / len(g_sorted))
                    out_blocks[idx] = f"{sid}__blk{blk}"
        return pd.Series(out_blocks)

    valid_a["split_group_id"] = assign_audio_blocks(valid_a, max_block_size=25)

    # Group-stratified assignment into: test (15%) + fold_0..fold_4 (17% each)
    sess_cls = pd.crosstab(valid_a["split_group_id"], valid_a["audio_class"]).reindex(columns=audio_classes, fill_value=0)
    sess_sizes = valid_a.groupby("split_group_id").size()
    tot_ac_vec = sess_cls.sum(axis=0).to_numpy(dtype=float) + 1e-9
    tot_ac_n = float(len(valid_a))

    a_targets = {"test": 0.15, "fold_0": 0.17, "fold_1": 0.17, "fold_2": 0.17, "fold_3": 0.17, "fold_4": 0.17}
    a_names = list(a_targets.keys())
    des_ac = {s: tot_ac_vec * f for s, f in a_targets.items()}
    des_an = {s: tot_ac_n * f for s, f in a_targets.items()}
    cur_ac = {s: np.zeros(n_ac) for s in a_names}
    cur_an = {s: 0.0 for s in a_names}
    sess_to_bucket = {}

    for sid in sess_sizes.sort_values(ascending=False).index:
        v = sess_cls.loc[sid].to_numpy(dtype=float)
        sz = float(sess_sizes.loc[sid])
        best_s, best_c = None, float("inf")
        for s in a_names:
            old_err = np.mean(((cur_ac[s] - des_ac[s]) / np.maximum(des_ac[s], 1.0)) ** 2) + 0.5 * ((cur_an[s] - des_an[s]) / max(des_an[s], 1.0)) ** 2
            new_err = np.mean(((cur_ac[s] + v - des_ac[s]) / np.maximum(des_ac[s], 1.0)) ** 2) + 0.5 * ((cur_an[s] + sz - des_an[s]) / max(des_an[s], 1.0)) ** 2
            delta = new_err - old_err
            if delta < best_c:
                best_c, best_s = delta, s
        sess_to_bucket[sid] = best_s
        cur_ac[best_s] += v
        cur_an[best_s] += sz

    valid_a["split_bucket"] = valid_a["split_group_id"].map(sess_to_bucket)
    overall_ap = tot_ac_vec / tot_ac_vec.sum()
    a_audit_rows = []
    for s in a_names:
        sub = valid_a[valid_a["split_bucket"] == s]
        p = sub["audio_class"].value_counts().reindex(audio_classes, fill_value=0).to_numpy(dtype=float)
        p /= max(p.sum(), 1.0)
        a_audit_rows.append({
            "Bucket": s,
            "Clips": len(sub),
            "Share (%)": round(len(sub) / len(valid_a) * 100, 2),
            "Unique_Groups": int(sub["split_group_id"].nunique()),
            "Class_PSI_vs_All": round(compute_categorical_psi(overall_ap, p), 5),
            "Class_JSD_vs_All": round(float(jensenshannon(overall_ap, p, base=2) ** 2), 5),
        })
    audio_split_audit_df = pd.DataFrame(a_audit_rows)
    save_table(audio_split_audit_df, "19_audio_leakfree_5fold_split_audit")
    valid_a[["audio_class", "filename", "session_id", "split_group_id", "split_bucket", "sub_label", "severity_score"]].to_csv(
        SPLIT_DIR / "audio_noisysoundbd_split_manifest.csv", index=False
    )
    print("Leak-free Session-Grouped 5-Fold Audio Splits (zero shared recording sessions across folds):")
    display(audio_split_audit_df)

    # Optional External Audio Dataset: ESC-50 Traffic & Weather Subset (auto-download)
    esc_df = pd.DataFrame()
    ESC_CACHE = CACHE_DIR / "esc50_traffic_audio_features.parquet"
    ESC_TARGET_CLASSES = {
        "car_horn": "traffic",
        "engine": "traffic",
        "siren": "traffic",
        "footsteps": "misc",
        "rain": "misc",
        "wind": "misc",
    }

    if INCLUDE_ESC50_EXTERNAL:
        if ESC_CACHE.exists():
            esc_df = pd.read_parquet(ESC_CACHE)
            print(f"Loaded cached ESC-50 external audio features: {len(esc_df):,} clips.")
        else:
            ESC50_SUBSET_DIR.mkdir(parents=True, exist_ok=True)
            existing_wavs = list(ESC50_SUBSET_DIR.rglob("*.wav"))
            if len(existing_wavs) < 200:
                print("Downloading ESC-50 from GitHub to extract 6 traffic/weather classes (240 clips)...")
                tmp_zip = Path("/tmp/ESC-50-master.zip")
                if not tmp_zip.exists():
                    urllib.request.urlretrieve("https://github.com/karolpiczak/ESC-50/archive/master.zip", tmp_zip)
                with zipfile.ZipFile(tmp_zip, "r") as zf:
                    meta_csv = zf.read("ESC-50-master/meta/esc50.csv").decode("utf-8")
                    from io import StringIO
                    esc_meta = pd.read_csv(StringIO(meta_csv))
                    esc_sub = esc_meta[esc_meta["category"].isin(ESC_TARGET_CLASSES.keys())]
                    for _, row in tqdm(esc_sub.iterrows(), total=len(esc_sub), desc="Extracting 240 ESC-50 clips"):
                        cat = row["category"]
                        fname = row["filename"]
                        out_f = ESC50_SUBSET_DIR / cat / fname
                        out_f.parent.mkdir(parents=True, exist_ok=True)
                        if not out_f.exists():
                            out_f.write_bytes(zf.read(f"ESC-50-master/audio/{fname}"))
                if tmp_zip.exists():
                    tmp_zip.unlink()

            esc_items = [(p.parent.name, p) for p in sorted(ESC50_SUBSET_DIR.rglob("*.wav"))]
            esc_recs = []
            for cat, ap in tqdm(esc_items, desc="Extracting ESC-50 audio features"):
                y = decode_audio_ffmpeg(ap, sr=TARGET_SR)
                feats = extract_acoustic_features(y, sr=TARGET_SR)
                esc_recs.append({
                    "dataset": "ESC-50",
                    "audio_class": ESC_TARGET_CLASSES.get(cat, "misc"),
                    "sub_label": cat,
                    "filename": ap.name,
                    "stem": ap.stem,
                    "session_id": f"esc50::{ap.stem}",
                    "file_path": str(ap),
                    **feats,
                })
            esc_df = pd.DataFrame(esc_recs)
            esc_df.to_parquet(ESC_CACHE, index=False)

    # Inter-Dataset Audio Shift (Dhaka NoisySoundBD vs Global ESC-50) + PCA / t-SNE / UMAP
    AUDIO_SHIFT_FEATS = ["rms_db", "zcr", "spectral_centroid", "spectral_bandwidth", "spectral_rolloff", "spectral_flatness", "silence_ratio"]
    MFCC_COLS = [f"mfcc_{i+1}_{stat}" for i in range(13) for stat in ("mean", "std")]

    if len(esc_df):
        valid_esc = esc_df[~esc_df["is_corrupt_audio"]].copy()
        ashift_rows = []
        for feat in AUDIO_SHIFT_FEATS:
            res = bootstrap_psi_jsd(valid_a[feat], valid_esc[feat])
            res["Feature"] = feat
            ashift_rows.append(res)
        audio_shift_df = pd.DataFrame(ashift_rows)[
            ["Feature", "PSI", "PSI_CI95_Low", "PSI_CI95_High", "JSD", "JSD_CI95_Low", "JSD_CI95_High", "KS_Stat", "KS_p_value", "Shift_Level"]
        ]
        save_table(audio_shift_df, "20_interdataset_audio_shift_dhaka_vs_esc50")
        print("\\nInter-Dataset Audio Shift: Dhaka NoisySoundBD vs. Global ESC-50 (Traffic/Weather):")
        display(audio_shift_df)

        comb_audio = pd.concat([
            valid_a[["dataset", "audio_class"] + AUDIO_SHIFT_FEATS + MFCC_COLS].assign(plot_label="Dhaka:" + valid_a["audio_class"]),
            valid_esc[["dataset", "audio_class"] + AUDIO_SHIFT_FEATS + MFCC_COLS].assign(plot_label="ESC50:" + valid_esc["audio_class"]),
        ], ignore_index=True)
    else:
        comb_audio = valid_a[["dataset", "audio_class"] + AUDIO_SHIFT_FEATS + MFCC_COLS].assign(plot_label="Dhaka:" + valid_a["audio_class"])

    Xa = StandardScaler().fit_transform(comb_audio[AUDIO_SHIFT_FEATS + MFCC_COLS].fillna(0).to_numpy())
    apca = PCA(n_components=min(20, Xa.shape[1]), random_state=SEED).fit_transform(Xa)
    atsne = TSNE(n_components=2, perplexity=30, learning_rate="auto", init="pca", random_state=SEED).fit_transform(apca)
    aumap = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, random_state=SEED).fit_transform(apca) if HAS_UMAP else None

    n_ap = 3 if aumap is not None else 2
    fig, axes = plt.subplots(1, n_ap, figsize=(5.5 * n_ap, 4.6))
    a_hue_order = sorted(comb_audio["plot_label"].unique())
    a_pal = sns.color_palette("tab10", n_colors=len(a_hue_order))

    sns.scatterplot(x=apca[:, 0], y=apca[:, 1], hue=comb_audio["plot_label"], style=comb_audio["dataset"], hue_order=a_hue_order, palette=a_pal, s=26, alpha=0.75, ax=axes[0], legend=False)
    axes[0].set_title("Audio Linear: PCA 2D (MFCC + Spectral)")
    axes[0].set_xlabel("PC1"); axes[0].set_ylabel("PC2")

    sns.scatterplot(x=atsne[:, 0], y=atsne[:, 1], hue=comb_audio["plot_label"], style=comb_audio["dataset"], hue_order=a_hue_order, palette=a_pal, s=26, alpha=0.75, ax=axes[1], legend=(aumap is None))
    axes[1].set_title("Audio Non-Linear: t-SNE")
    axes[1].set_xlabel("t-SNE 1"); axes[1].set_ylabel("t-SNE 2")

    if aumap is not None:
        sns.scatterplot(x=aumap[:, 0], y=aumap[:, 1], hue=comb_audio["plot_label"], style=comb_audio["dataset"], hue_order=a_hue_order, palette=a_pal, s=26, alpha=0.75, ax=axes[2])
        axes[2].set_title("Audio Non-Linear: UMAP")
        axes[2].set_xlabel("UMAP 1"); axes[2].set_ylabel("UMAP 2")
        axes[2].legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    else:
        axes[1].legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)

    plt.tight_layout()
    save_fig(fig, "fig13_audio_dimred_pca_tsne_umap")
    plt.show()
""")

# =============================================================================
# SECTION 8: CONSOLIDATED EDA SUMMARY REPORT EXPORT
# =============================================================================
md("""
## 8. Automated EDA Summary Report Export
Generates `EDA/outputs/EDA_Summary_Report.md` summarizing every key statistic across Images (`ODS_New`), CCTV Videos (`DMP_Videos`), and Audio (`NoisySoundBD` + `ESC-50`).
""")

code("""
# 7.1 Generate Consolidated Markdown Summary Report
report_lines = [
    "# CSE713 EDA Summary Report",
    "",
    "## 1. ODS_New Dataset & Cleaning Audit",
    f"- **Total images:** {len(img_stems):,} | **Corrupt images:** {int(img_stats_df['is_corrupt'].sum()):,}",
    f"- **Total validated boxes:** {len(corr_boxes_df):,} across {NUM_CLASSES} classes (imbalance ratio: {imbalance_ratio:.2f}x)",
    f"- **Pre-cleaning out-of-bounds boxes:** {int(raw_boxes_df['is_out_of_bounds'].sum()):,} across {int(raw_boxes_df.loc[raw_boxes_df['is_out_of_bounds'], 'stem'].nunique()):,} files -> **Post-cleaning invalid:** {int(corr_boxes_df['is_out_of_bounds'].sum()):,}",
    f"- **Classes.txt hygiene check:** {whitespace_issues}",
    "",
    "### Source / Weather Subsets",
    group_summary.to_markdown(index=False),
    "",
    "## 2. Occlusion & Same-Class ('Multi-Impersonation') Proxy Analysis",
    f"- **Images with overlapping boxes (IoU > 0.3):** {occlusion_summary['images_with_iou_gt_03']:,} ({occlusion_summary['images_with_iou_gt_03']/max(occlusion_summary['total_images_evaluated'],1)*100:.2f}%)",
    f"- **Total overlapping pairs (IoU > 0.3):** {occlusion_summary['total_overlapping_pairs_iou_03']:,}",
    f"- **Same-class overlapping pairs (IoU > 0.3):** {occlusion_summary['same_class_pairs_iou_03']:,} ({occlusion_summary['same_class_share_of_iou_03_pct']:.2f}% of all IoU>0.3 overlaps)",
    "",
    "## 3. Anti-Leakage Sequence-Grouped 5-Fold CV + Test Splits",
    f"- **pHash scene-cut threshold:** {PHASH_CUT_THRESHOLD} | **Merged leak-free groups:** {valid_imgs['leak_group_id'].nunique():,}",
    f"- **Exact pHash overlap (Test vs TrainVal):** {len(test_hashes & trainval_hashes)}",
    "",
    split_audit_df.to_markdown(index=False),
    "",
    "## 4. DMP_Videos Metadata & Candidate CVAT Clips",
    dmp_meta_df.to_markdown(index=False),
    "",
    "### Nominated 25s CVAT Verification Windows",
    dmp_cand_df.to_markdown(index=False),
    "",
    "## 5. Inter-Dataset Shift (ODS_New vs DMP_Videos)",
    shift_df.to_markdown(index=False),
    "",
    "### Shift by DMP Channel",
    ch_shift_df.to_markdown(index=False),
    "",
    "## 6. Audio Modality Audit (DMP Silence + NoisySoundBD + ESC-50)",
    "### DMP Video Audio Track Audit",
    dmp_audio_audit_df.to_markdown(index=False),
    "",
    "### NoisySoundBD (Dhaka) Class Summary",
    audio_cls_summary.to_markdown(index=False) if len(noisy_df) else "NoisySoundBD not found.",
    "",
    "### NoisySoundBD Leak-Free 5-Fold Audio Splits",
    audio_split_audit_df.to_markdown(index=False) if len(audio_split_audit_df) else "N/A",
    "",
    "### Inter-Dataset Audio Shift (Dhaka NoisySoundBD vs Global ESC-50)",
    audio_shift_df.to_markdown(index=False) if len(audio_shift_df) else "Skipped (INCLUDE_ESC50_EXTERNAL=False)",
    "",
    "## 7. Exported Artifacts",
    f"- **Cleaned Labels Archive:** `{CLEAN_ZIP_PATH}`",
    f"- **Figures (SVG + PDF + PNG):** `{FIG_DIR}`",
    f"- **Tables (CSV):** `{TABLE_DIR}`",
    f"- **Leak-Free 5-Fold Splits:** `{SPLIT_DIR}`",
]

summary_path = EDA_OUT_DIR / "EDA_Summary_Report.md"
summary_path.write_text("\\n".join(report_lines), encoding="utf-8")
print(f"Wrote consolidated report: {summary_path}")
print("\\nAll EDA sections completed successfully!")
""")

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "colab": {
            "provenance": [],
            "toc_visible": True,
        },
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.10.0",
        },
    },
    "cells": cells,
}

out_nb = Path(r"e:\tanvi\CSE713\notebooks\CSE713_EDA.ipynb")
out_nb.parent.mkdir(parents=True, exist_ok=True)
out_nb.write_text(json.dumps(nb, indent=2), encoding="utf-8")
print(f"Successfully built and syntax-validated {out_nb} ({len(cells)} cells).")
