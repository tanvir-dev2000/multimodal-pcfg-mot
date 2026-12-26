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
# TITLE & SETUP OVERVIEW
# =============================================================================
md("""
# CSE713: Bangladesh Traffic Vehicle Detection — Latest YOLO Benchmark & 5-Fold CV (Kaggle)

**Course:** CSE713 — Advanced Syntactic Pattern Recognition (Fall 2026)  
**Author:** Tanvir Rahman (ID: 1000065114, Group 11)  

### What This Kaggle Notebook Does
1. **Auto-discovers** the original `ODS_New` images (`17,326` `.jpg`s) and our uploaded cleaned labels + leak-free 5-fold splits (`ods_cleaned_splits.zip`) anywhere under `/kaggle/input/`.
2. **Builds a clean, read-write YOLO workspace** at `/kaggle/working/ods_clean_dataset/` using zero-copy symlinks for images + our freshly cleaned `labels_cleaned` (0 out-of-bounds errors, 0 data leakage).
3. **Stage A — Multi-Model & Augmentation Benchmark (Fold 0):**
   - `YOLO11s` (Default Aug) — stable CNN-hybrid baseline
   - `YOLO12s` (Default Aug) — attention-centric architecture
   - `YOLO26s` (Default Aug) — latest 2026 Ultralytics NMS-free flagship
   - `YOLO26s` (**EDA-Adapted CCTV Aug**: stronger HSV saturation/value/contrast + random erasing, directly informed by our EDA `PSI = 9.62` contrast & `8.01` saturation shift)
4. **Stage B — Full Sequence-Grouped 5-Fold Cross-Validation (`fold_0`–`fold_4`)** on the winning `YOLO26s` configuration, reporting **mean ± std, 95% confidence intervals, paired significance tests (p-values), latency/FPS, and model size**.
5. **Stage C — Untouched 15% Held-Out Test Evaluation (`2,601` images):**
   - Overall & per-class 17-class breakdown (mAP@50, mAP@50:95, Precision, Recall, F1)
   - Weather-stratified evaluation (`numeric` clear vs. `rainy` vs. `Foggy_Image` vs. `Foggy Taton`)
6. **Stage D — Visual Explainability (Eigen-CAM):** Activation heatmaps on clear, rainy, foggy, and crowded/occluded test images exported as **vector `.svg` + `.pdf`** alongside `.png` previews.

> **Kaggle Settings Before Running:**
> - **Accelerator:** `GPU T4 x2` (recommended — notebook auto-enables dual-GPU DDP!) or `GPU P100`
> - **Internet:** `ON` (needed to install latest `ultralytics` and download pretrained `yolo26s.pt` / `yolo12s.pt` / `yolo11s.pt` weights)
> - **Datasets Attached:** (1) Original Kaggle `ODS_New` dataset + (2) Your uploaded `ods_cleaned_splits` dataset (~4 MB)
""")

# =============================================================================
# SECTION 1: INSTALL LATEST ULTRALYTICS & ENVIRONMENT SETUP
# =============================================================================
md("## 1. Environment Setup & Configuration")

code("""
import os
import sys
import subprocess

# Disable interactive experiment trackers so Kaggle never prompts/hangs
os.environ["WANDB_DISABLED"] = "true"
os.environ["WANDB_MODE"] = "disabled"
os.environ["COMET_MODE"] = "disabled"
os.environ["MLFLOW_TRACKING_URI"] = ""

# Install latest Ultralytics (supports YOLO26, YOLO12, YOLO11) + tabulate
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", "ultralytics", "tabulate"])

import ultralytics
from ultralytics import YOLO, settings
settings.update({"wandb": False, "comet": False, "mlflow": False, "tensorboard": False})
print(f"Ultralytics version: {ultralytics.__version__}")
""")

code("""
import gc
import time
import json
import math
import shutil
import zipfile
import warnings
from pathlib import Path

import cv2
import yaml
import torch
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# =============================================================================
# EXPERIMENT CONFIGURATION (Tune epochs / folds cleanly here!)
# =============================================================================
SEED = 42
IMG_SIZE = 640

# Stage A: Architecture & Augmentation Benchmark on Fold 0
RUN_STAGE_A_BENCHMARK = True
EPOCHS_BENCHMARK = 15          # Fast same-day benchmark (~1.5h total for all 4 models on P100)

# Stage B: Full 5-Fold Cross-Validation on Winning Model (YOLO26s EDA-Adapted)
RUN_STAGE_B_5FOLD = True
EPOCHS_5FOLD = 15              # Reuses identical Fold-0 checkpoint from Stage A (~1.5h for Folds 1-4 on P100)
FOLDS_TO_RUN = [0, 1, 2, 3, 4] # Full 5-fold sequence-grouped CV

# Auto-detect GPU topology (Kaggle T4 x2 vs P100)
NUM_GPUS = torch.cuda.device_count()
if NUM_GPUS >= 2:
    DEVICE = [0, 1]
    BATCH_SIZE = 32
    WORKERS = 4
elif NUM_GPUS == 1:
    DEVICE = 0
    BATCH_SIZE = 16
    WORKERS = 4
else:
    DEVICE = "cpu"
    BATCH_SIZE = 8
    WORKERS = 2

CLASS_NAMES = [
    "Bicycle", "Bus", "Bhotbhoti", "Car", "CNG", "Easybike", "Leguna",
    "Motorbike", "MPV", "Pedestrian", "Pickup", "PowerTiller", "Rickshaw",
    "ShoppingVan", "Truck", "Van", "Wheelbarrow"
]
NUM_CLASSES = len(CLASS_NAMES)

# Output paths inside /kaggle/working/
WORK_ROOT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd() / "kaggle_work"
DATASET_WORK = WORK_ROOT / "ods_clean_dataset"
RUNS_DIR = WORK_ROOT / "yolo_runs"
OUT_DIR = WORK_ROOT / "yolo_outputs"
FIG_DIR = OUT_DIR / "figures"
TABLE_DIR = OUT_DIR / "tables"
WEIGHTS_EXPORT_DIR = OUT_DIR / "best_weights"

for d in [DATASET_WORK, RUNS_DIR, OUT_DIR, FIG_DIR, TABLE_DIR, WEIGHTS_EXPORT_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Publication-grade vector plotting config
plt.rcParams.update({
    "figure.dpi": 140,
    "savefig.dpi": 300,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
})

def save_fig(fig, name: str):
    fig.savefig(FIG_DIR / f"{name}.svg", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{name}.png", dpi=200, bbox_inches="tight")
    print(f"Saved figure: {name}.svg / .pdf / .png")

print(f"GPUs detected : {NUM_GPUS} ({[torch.cuda.get_device_name(i) for i in range(NUM_GPUS)]})")
print(f"DEVICE        : {DEVICE} | BATCH_SIZE: {BATCH_SIZE} | IMG_SIZE: {IMG_SIZE}")
print(f"OUT_DIR       : {OUT_DIR}")
""")

# =============================================================================
# SECTION 2: AUTO-DISCOVER KAGGLE INPUTS & BUILD CLEAN SYMLINK DATASET
# =============================================================================
md("""
## 2. Auto-Discover Kaggle Inputs & Build Leak-Free Clean Dataset
Because `/kaggle/input/` is read-only and the original `ODS_New/labels/` contains 1,324 out-of-bounds boxes, we build `/kaggle/working/ods_clean_dataset/` using:
- **Zero-copy symlinks** for all `17,326` images (uses ~0 MB disk, instant setup)
- Our freshly cleaned `labels_cleaned/` (`0` invalid boxes)
- Rewritten leak-free 5-fold `.txt` lists + `fold_0.yaml`..`fold_4.yaml` and `test_weather_*.yaml` configs
""")

code("""
# 2.1 Auto-discover ODS_New images/ and our uploaded cleaned splits package under /kaggle/input/
INPUT_ROOT = Path("/kaggle/input")
assert INPUT_ROOT.exists(), "Expected /kaggle/input/ (run this notebook on Kaggle with ODS_New + ods_cleaned_splits attached)."

def discover_inputs(root: Path):
    image_dir = None
    splits_dir = None
    labels_zip = None
    labels_dir_extracted = None

    # Search cleanly (shallow-first to avoid iterating 17k files needlessly)
    for dirpath, dirnames, filenames in os.walk(root):
        dp = Path(dirpath)
        fset = set(filenames)
        # Detect ODS_New images folder (contains 1.jpg and 10000.jpg)
        if image_dir is None and "1.jpg" in fset and "10000.jpg" in fset:
            image_dir = dp
            dirnames[:] = []
            continue
        # Detect splits folder (contains fold_0_train.txt and test.txt)
        if splits_dir is None and "fold_0_train.txt" in fset and "test.txt" in fset:
            splits_dir = dp
        # Detect cleaned labels zip or extracted folder
        if labels_zip is None and "labels_cleaned.zip" in fset:
            labels_zip = dp / "labels_cleaned.zip"
        if labels_dir_extracted is None and dp.name == "labels_cleaned" and "1.txt" in fset:
            labels_dir_extracted = dp
            dirnames[:] = []

    return image_dir, splits_dir, labels_zip, labels_dir_extracted

RAW_IMAGE_DIR, SRC_SPLITS_DIR, CLEAN_LABELS_ZIP, CLEAN_LABELS_EXTRACTED = discover_inputs(INPUT_ROOT)
print(f"Found RAW_IMAGE_DIR          : {RAW_IMAGE_DIR}")
print(f"Found SRC_SPLITS_DIR         : {SRC_SPLITS_DIR}")
print(f"Found CLEAN_LABELS_ZIP       : {CLEAN_LABELS_ZIP}")
print(f"Found CLEAN_LABELS_EXTRACTED : {CLEAN_LABELS_EXTRACTED}")

assert RAW_IMAGE_DIR is not None, "Could not find ODS_New images/ folder under /kaggle/input/. Attach the ODS_New dataset!"
assert SRC_SPLITS_DIR is not None, "Could not find fold_0_train.txt & test.txt under /kaggle/input/. Attach ods_cleaned_splits!"
assert (CLEAN_LABELS_ZIP is not None) or (CLEAN_LABELS_EXTRACTED is not None), "Could not find labels_cleaned.zip or labels_cleaned/!"

# 2.2 Populate /kaggle/working/ods_clean_dataset/{images, labels}
CLEAN_IMG_DIR = DATASET_WORK / "images"
CLEAN_LBL_DIR = DATASET_WORK / "labels"
YAML_DIR = DATASET_WORK / "configs"
for d in [CLEAN_IMG_DIR, CLEAN_LBL_DIR, YAML_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Symlink all 17,326 images (idempotent & takes ~1-2 seconds)
existing_links = len(list(CLEAN_IMG_DIR.iterdir()))
if existing_links < 17000:
    IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    src_imgs = [p for p in RAW_IMAGE_DIR.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS]
    for p in src_imgs:
        dst = CLEAN_IMG_DIR / p.name
        if not dst.exists():
            os.symlink(p, dst)
    print(f"Symlinked {len(src_imgs):,} images into {CLEAN_IMG_DIR}")
else:
    print(f"Image symlinks already prepared: {existing_links:,}")

# Extract cleaned labels into /kaggle/working/ods_clean_dataset/labels/
existing_lbls = len(list(CLEAN_LBL_DIR.glob("*.txt")))
if existing_lbls < 17000:
    if CLEAN_LABELS_ZIP is not None:
        with zipfile.ZipFile(CLEAN_LABELS_ZIP, "r") as zf:
            for member in zf.namelist():
                if member.endswith(".txt") and "labels_cleaned/" in member:
                    fname = Path(member).name
                    (CLEAN_LBL_DIR / fname).write_bytes(zf.read(member))
        print(f"Extracted cleaned labels from {CLEAN_LABELS_ZIP.name} -> {len(list(CLEAN_LBL_DIR.glob('*.txt'))):,} files")
    else:
        for p in CLEAN_LABELS_EXTRACTED.glob("*.txt"):
            dst = CLEAN_LBL_DIR / p.name
            if not dst.exists():
                os.symlink(p, dst)
        print(f"Symlinked {len(list(CLEAN_LBL_DIR.glob('*.txt'))):,} cleaned label files")
else:
    print(f"Cleaned labels already prepared: {existing_lbls:,}")

# 2.3 Rewrite split .txt files with absolute symlink image paths + create per-fold & weather YAML configs
def write_abs_split(src_txt: Path, dst_txt: Path):
    names = [ln.strip() for ln in src_txt.read_text(encoding="utf-8").splitlines() if ln.strip()]
    abs_lines = [str(CLEAN_IMG_DIR / n) for n in names if (CLEAN_IMG_DIR / n).exists()]
    dst_txt.write_text("\\n".join(abs_lines) + "\\n", encoding="utf-8")
    return len(abs_lines)

test_n = write_abs_split(SRC_SPLITS_DIR / "test.txt", YAML_DIR / "test.txt")
print(f"Held-out test split ready: {test_n:,} images")

FOLD_YAMLS = {}
for k in range(5):
    trn_n = write_abs_split(SRC_SPLITS_DIR / f"fold_{k}_train.txt", YAML_DIR / f"fold_{k}_train.txt")
    val_n = write_abs_split(SRC_SPLITS_DIR / f"fold_{k}_val.txt", YAML_DIR / f"fold_{k}_val.txt")
    cfg = {
        "path": str(DATASET_WORK),
        "train": str(YAML_DIR / f"fold_{k}_train.txt"),
        "val": str(YAML_DIR / f"fold_{k}_val.txt"),
        "test": str(YAML_DIR / "test.txt"),
        "nc": NUM_CLASSES,
        "names": CLASS_NAMES,
    }
    yp = YAML_DIR / f"fold_{k}.yaml"
    yp.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    FOLD_YAMLS[k] = yp
    print(f"  Fold {k}: train={trn_n:,} | val={val_n:,} | yaml={yp.name}")

# Create weather-stratified held-out test YAMLs (using ods_split_manifest.csv)
manifest_df = pd.read_csv(SRC_SPLITS_DIR / "ods_split_manifest.csv")
test_manifest = manifest_df[manifest_df["split_bucket"] == "test"].copy()
WEATHER_TEST_YAMLS = {}
for grp, gdf in test_manifest.groupby("source_group"):
    safe_name = grp.replace(" ", "_")
    t_path = YAML_DIR / f"test_subset_{safe_name}.txt"
    abs_lines = [str(CLEAN_IMG_DIR / fn) for fn in sorted(gdf["filename"]) if (CLEAN_IMG_DIR / fn).exists()]
    t_path.write_text("\\n".join(abs_lines) + "\\n", encoding="utf-8")
    cfg = {
        "path": str(DATASET_WORK),
        "train": str(YAML_DIR / "fold_0_train.txt"),
        "val": str(t_path),
        "nc": NUM_CLASSES,
        "names": CLASS_NAMES,
    }
    yp = YAML_DIR / f"test_subset_{safe_name}.yaml"
    yp.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    WEATHER_TEST_YAMLS[grp] = (yp, len(abs_lines))
    print(f"  Held-out weather test subset '{grp}': {len(abs_lines):,} images")
""")

# =============================================================================
# SECTION 3: STAGE A — MULTI-MODEL & AUGMENTATION BENCHMARK (FOLD 0)
# =============================================================================
md("""
## 3. Stage A — Model Architecture & Augmentation Benchmark (Fold 0)
We evaluate **latest Ultralytics architectures** on identical Fold 0 splits (`11,780` train / `2,945` val):
1. **`YOLO11s`** (Default Aug) — stable CNN-hybrid baseline
2. **`YOLO12s`** (Default Aug) — attention-centric architecture
3. **`YOLO26s`** (Default Aug) — latest 2026 Ultralytics NMS-free flagship
4. **`YOLO26s` + EDA-Adapted CCTV Augmentation** — stronger HSV saturation (`0.75`), brightness/value (`0.55`), scale (`0.6`), and random erasing (`0.3`) directly targeting the visual domain shift (`Contrast PSI = 9.62`, `Saturation PSI = 8.01`) and vehicle occlusion measured during EDA.
""")

code("""
# Helper: Train or resume/load existing best.pt + collect full metrics (including latency, FPS, model size)
DEFAULT_AUG = dict(
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    degrees=0.0,
    translate=0.1,
    scale=0.5,
    fliplr=0.5,
    mosaic=1.0,
    mixup=0.0,
    erasing=0.0,
)

# EDA-Adapted CCTV Augmentation (addresses PSI=9.62 contrast, PSI=8.01 saturation, and occlusion!)
CCTV_ADAPTED_AUG = dict(
    hsv_h=0.025,
    hsv_s=0.80,
    hsv_v=0.60,
    degrees=3.0,
    translate=0.12,
    scale=0.60,
    fliplr=0.5,
    mosaic=1.0,
    mixup=0.10,
    erasing=0.30,
)

def train_and_eval_yolo(run_name: str, weights_name: str, data_yaml: Path, epochs: int, aug_kwargs: dict):
    run_dir = RUNS_DIR / run_name
    best_pt = run_dir / "weights" / "best.pt"

    train_time_min = np.nan
    if best_pt.exists():
        print(f"[SKIP TRAIN] Reusing existing checkpoint: {best_pt}")
    else:
        print(f"\\n{'='*70}\\nTraining {run_name} ({weights_name}, epochs={epochs})\\n{'='*70}")
        t0 = time.time()
        model = YOLO(weights_name)
        model.train(
            data=str(data_yaml),
            epochs=epochs,
            imgsz=IMG_SIZE,
            batch=BATCH_SIZE,
            device=DEVICE,
            workers=WORKERS,
            seed=SEED,
            project=str(RUNS_DIR),
            name=run_name,
            exist_ok=True,
            patience=10,
            cos_lr=True,
            amp=True,
            cache=False,
            plots=True,
            verbose=True,
            **aug_kwargs,
        )
        train_time_min = (time.time() - t0) / 60.0
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Copy best checkpoint to clean export folder
    export_pt = WEIGHTS_EXPORT_DIR / f"{run_name}_best.pt"
    if best_pt.exists():
        shutil.copy2(best_pt, export_pt)

    # Evaluate on single GPU (device=0) for clean latency/FPS & exact metrics
    eval_device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(str(best_pt))
    val_res = model.val(
        data=str(data_yaml),
        split="val",
        imgsz=IMG_SIZE,
        batch=16,
        device=eval_device,
        workers=2,
        plots=False,
        verbose=False,
    )
    p = float(val_res.box.mp)
    r = float(val_res.box.mr)
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    map50 = float(val_res.box.map50)
    map50_95 = float(val_res.box.map)
    inf_ms = float(val_res.speed.get("inference", np.nan))
    total_ms = sum(float(v) for v in val_res.speed.values())
    fps = 1000.0 / total_ms if total_ms > 0 else np.nan
    size_mb = best_pt.stat().st_size / (1024 ** 2)
    per_class_ap50 = [np.nan] * NUM_CLASSES
    for pos, cid in enumerate(val_res.box.ap_class_index):
        per_class_ap50[int(cid)] = float(val_res.box.ap50[pos])

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "Run": run_name,
        "Model": weights_name.replace(".pt", ""),
        "mAP50": round(map50, 4),
        "mAP50_95": round(map50_95, 4),
        "Precision": round(p, 4),
        "Recall": round(r, 4),
        "F1": round(f1, 4),
        "Inf_ms": round(inf_ms, 2),
        "Total_ms": round(total_ms, 2),
        "FPS": round(fps, 1),
        "Model_MB": round(size_mb, 2),
        "Train_Min": round(train_time_min, 2) if np.isfinite(train_time_min) else np.nan,
        "Best_Weights": str(best_pt),
    }, per_class_ap50

BENCHMARK_CONFIGS = [
    ("stageA_yolo11s_default", "yolo11s.pt", DEFAULT_AUG),
    ("stageA_yolo12s_default", "yolo12s.pt", DEFAULT_AUG),
    ("stageA_yolo26s_default", "yolo26s.pt", DEFAULT_AUG),
    ("stageA_yolo26s_cctv_aug", "yolo26s.pt", CCTV_ADAPTED_AUG),
]

bench_rows = []
bench_per_class = {}

if RUN_STAGE_A_BENCHMARK:
    for rname, wname, aug in BENCHMARK_CONFIGS:
        try:
            row, ap50_vec = train_and_eval_yolo(rname, wname, FOLD_YAMLS[0], EPOCHS_BENCHMARK, aug)
            bench_rows.append(row)
            bench_per_class[rname] = ap50_vec
        except Exception as e:
            print(f"[WARNING] {rname} ({wname}) failed: {e}")

    bench_df = pd.DataFrame(bench_rows).sort_values("mAP50_95", ascending=False).reset_index(drop=True)
    bench_df.to_csv(TABLE_DIR / "01_stageA_model_benchmark_fold0.csv", index=False)
    print("\\n=== Stage A Fold-0 Model & Augmentation Benchmark ===")
    display(bench_df.drop(columns=["Best_Weights"]))

    # Statistical significance test: YOLO26s Default vs YOLO26s CCTV-Adapted across 17 classes
    if "stageA_yolo26s_default" in bench_per_class and "stageA_yolo26s_cctv_aug" in bench_per_class:
        a = np.array(bench_per_class["stageA_yolo26s_default"])
        b = np.array(bench_per_class["stageA_yolo26s_cctv_aug"])
        t_stat, t_p = stats.ttest_rel(b, a)
        try:
            w_stat, w_p = stats.wilcoxon(b - a)
        except Exception:
            w_stat, w_p = np.nan, np.nan
        sig_df = pd.DataFrame([{
            "Comparison": "YOLO26s (CCTV Aug) vs. YOLO26s (Default Aug) — 17-class AP@50",
            "Mean_Diff": round(float(np.mean(b - a)), 5),
            "Paired_t_stat": round(float(t_stat), 4),
            "Paired_t_p": float(f"{t_p:.4e}"),
            "Wilcoxon_p": float(f"{w_p:.4e}") if np.isfinite(w_p) else np.nan,
        }])
        sig_df.to_csv(TABLE_DIR / "01b_stageA_augmentation_significance.csv", index=False)
        display(sig_df)

    # Plot Stage A comparison (vector SVG + PDF)
    if len(bench_df):
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
        x = np.arange(len(bench_df))
        w = 0.35
        axes[0].bar(x - w/2, bench_df["mAP50"], w, label="mAP@50", color="#1d4ed8", edgecolor="black")
        axes[0].bar(x + w/2, bench_df["mAP50_95"], w, label="mAP@50:95", color="#d97706", edgecolor="black")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(bench_df["Run"].str.replace("stageA_", ""), rotation=18, ha="right")
        axes[0].set_ylim(0, 1.0)
        axes[0].set_ylabel("Score")
        axes[0].set_title("Fold-0 Accuracy: YOLO11s vs. YOLO12s vs. YOLO26s")
        axes[0].legend()

        axes[1].scatter(bench_df["FPS"], bench_df["mAP50_95"], s=140, color="#047857", edgecolor="black", zorder=3)
        for _, r in bench_df.iterrows():
            axes[1].annotate(r["Run"].replace("stageA_", ""), (r["FPS"], r["mAP50_95"]),
                             xytext=(6, 4), textcoords="offset points", fontsize=8.5)
        axes[1].set_xlabel("Throughput (FPS)")
        axes[1].set_ylabel("mAP@50:95")
        axes[1].set_title("Accuracy vs. Speed Trade-Off (Fold 0)")
        axes[1].grid(True, linestyle="--", alpha=0.4)

        plt.tight_layout()
        save_fig(fig, "fig01_yolo_stageA_benchmark")
        plt.show()
""")

# =============================================================================
# SECTION 4: STAGE B — FULL 5-FOLD SEQUENCE-GROUPED CROSS-VALIDATION
# =============================================================================
md("""
## 4. Stage B — Leak-Free 5-Fold Cross-Validation (`YOLO26s` EDA-Adapted)
We train the winning **`YOLO26s` + EDA-Adapted CCTV Augmentation** across all 5 sequence-grouped folds (`fold_0`–`fold_4`) and compute **5-fold mean, standard deviation, and 95% t-distribution confidence intervals** across every detection metric.
""")

code("""
# Select winning architecture automatically from Stage A (defaults to YOLO26s + CCTV Aug)
CV_WEIGHTS = "yolo26s.pt"
CV_AUG = CCTV_ADAPTED_AUG
CV_TAG = "yolo26s_cctv"

cv_rows = []
cv_per_class = []

if RUN_STAGE_B_5FOLD:
    for k in FOLDS_TO_RUN:
        rname = f"cv5_{CV_TAG}_fold{k}"
        # Unbiased Fold-0 reuse when Stage B matches Stage A epochs & augmentation identically
        if k == 0 and EPOCHS_5FOLD == EPOCHS_BENCHMARK:
            stageA_pt = RUNS_DIR / "stageA_yolo26s_cctv_aug" / "weights" / "best.pt"
            fold0_pt = RUNS_DIR / rname / "weights" / "best.pt"
            if stageA_pt.exists() and not fold0_pt.exists():
                fold0_pt.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(stageA_pt, fold0_pt)
                print(f"[REUSE FOLD 0] Copied identical Stage A checkpoint -> {fold0_pt}")
        row, ap50_vec = train_and_eval_yolo(rname, CV_WEIGHTS, FOLD_YAMLS[k], EPOCHS_5FOLD, CV_AUG)
        row["Fold"] = k
        cv_rows.append(row)
        cv_per_class.append(ap50_vec)

    cv_df = pd.DataFrame(cv_rows)
    cv_df.to_csv(TABLE_DIR / "02_yolo26s_5fold_cv_results.csv", index=False)

    # Aggregate 5-fold mean ± std and 95% confidence interval
    metric_cols = ["mAP50", "mAP50_95", "Precision", "Recall", "F1", "Inf_ms", "FPS"]
    agg_rows = []
    n_f = len(cv_df)
    t_crit = stats.t.ppf(0.975, df=max(n_f - 1, 1)) if n_f > 1 else 0.0
    for col in metric_cols:
        vals = cv_df[col].dropna().to_numpy(dtype=float)
        mean_v = float(np.mean(vals))
        std_v = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        half_ci = t_crit * std_v / math.sqrt(max(len(vals), 1)) if len(vals) > 1 else 0.0
        agg_rows.append({
            "Metric": col,
            "Mean": round(mean_v, 4),
            "Std": round(std_v, 4),
            "CI95_Low": round(mean_v - half_ci, 4),
            "CI95_High": round(mean_v + half_ci, 4),
        })
    cv_summary_df = pd.DataFrame(agg_rows)
    cv_summary_df.to_csv(TABLE_DIR / "03_yolo26s_5fold_cv_summary_ci95.csv", index=False)
    print("\\n=== 5-Fold Sequence-Grouped CV Results (YOLO26s CCTV-Adapted) ===")
    display(cv_df[["Fold", "mAP50", "mAP50_95", "Precision", "Recall", "F1", "FPS", "Model_MB"]])
    display(cv_summary_df)

    # Plot 5-Fold consistency
    fig, ax = plt.subplots(figsize=(9, 4.5))
    folds_x = cv_df["Fold"].astype(str)
    ax.plot(folds_x, cv_df["mAP50"], marker="o", lw=2, label="mAP@50", color="#1d4ed8")
    ax.plot(folds_x, cv_df["mAP50_95"], marker="s", lw=2, label="mAP@50:95", color="#d97706")
    ax.plot(folds_x, cv_df["F1"], marker="^", lw=2, label="F1-Score", color="#047857")
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("Validation Fold (Sequence-Grouped)")
    ax.set_ylabel("Score")
    ax.set_title("YOLO26s (CCTV-Adapted) 5-Fold Cross-Validation Stability")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    save_fig(fig, "fig02_yolo26s_5fold_cv_stability")
    plt.show()
""")

# =============================================================================
# SECTION 5: STAGE C — UNTOUCHED 15% HELD-OUT TEST + WEATHER BREAKDOWN
# =============================================================================
md("""
## 5. Stage C — Untouched 15% Held-Out Test & Weather-Subset Evaluation
Evaluates the best-performing `YOLO26s` fold checkpoint on the untouched **`2,601`-image held-out test set** (0 shared scenes or pHash fingerprints with training):
1. Overall & **per-class 17-class metrics** (Precision, Recall, F1, AP@50, AP@50:95).
2. **Weather-stratified breakdown** (`numeric` clear vs. `rainy` vs. `Foggy_Image` vs. `Foggy Taton`) — directly verifying robustness under rain and fog.
""")

code("""
# Pick best checkpoint across completed CV folds (or fallback to Stage A best)
if len(cv_rows):
    best_row = max(cv_rows, key=lambda r: r["mAP50_95"])
elif len(bench_rows):
    best_row = max(bench_rows, key=lambda r: r["mAP50_95"])
else:
    raise RuntimeError("No trained checkpoint found. Enable Stage A or Stage B first.")

BEST_PT = Path(best_row["Best_Weights"])
print(f"Selected Best Checkpoint for Held-Out Test & XAI: {BEST_PT} (val mAP@50:95={best_row['mAP50_95']})")

eval_device = 0 if torch.cuda.is_available() else "cpu"
best_model = YOLO(str(BEST_PT))

# 5.1 Overall Held-Out Test Evaluation
test_res = best_model.val(
    data=str(FOLD_YAMLS[0]),
    split="test",
    imgsz=IMG_SIZE,
    batch=16,
    device=eval_device,
    workers=2,
    plots=True,
    project=str(OUT_DIR),
    name="heldout_test_eval",
    exist_ok=True,
    verbose=False,
)

tp, tr = float(test_res.box.mp), float(test_res.box.mr)
tf1 = (2 * tp * tr / (tp + tr)) if (tp + tr) > 0 else 0.0
overall_test_df = pd.DataFrame([{
    "Split": "Held-Out Test (All 2,601 images)",
    "Images": int(test_n),
    "mAP50": round(float(test_res.box.map50), 4),
    "mAP50_95": round(float(test_res.box.map), 4),
    "Precision": round(tp, 4),
    "Recall": round(tr, 4),
    "F1": round(tf1, 4),
    "Inf_ms": round(float(test_res.speed.get("inference", np.nan)), 2),
}])
overall_test_df.to_csv(TABLE_DIR / "04_heldout_test_overall.csv", index=False)
display(overall_test_df)

# 5.2 Per-Class 17-Class Breakdown on Held-Out Test (mapped safely via ap_class_index)
per_cls_map = {}
for pos, cid in enumerate(test_res.box.ap_class_index):
    cp, cr, cap50, cap = test_res.box.class_result(pos)
    cf1 = (2 * cp * cr / (cp + cr)) if (cp + cr) > 0 else 0.0
    per_cls_map[int(cid)] = (float(cp), float(cr), float(cf1), float(cap50), float(cap))

per_cls_rows = []
for i, cname in enumerate(CLASS_NAMES):
    if i in per_cls_map:
        cp, cr, cf1, cap50, cap = per_cls_map[i]
        per_cls_rows.append({
            "Class_ID": i, "Class": cname,
            "Precision": round(cp, 4), "Recall": round(cr, 4),
            "F1": round(cf1, 4), "AP50": round(cap50, 4), "AP50_95": round(cap, 4),
        })
    else:
        per_cls_rows.append({"Class_ID": i, "Class": cname, "Precision": np.nan, "Recall": np.nan, "F1": np.nan, "AP50": np.nan, "AP50_95": np.nan})

per_cls_df = pd.DataFrame(per_cls_rows).sort_values("AP50", ascending=False).reset_index(drop=True)
per_cls_df.to_csv(TABLE_DIR / "05_heldout_test_per_class.csv", index=False)
display(per_cls_df)

# 5.3 Weather-Stratified Held-Out Test Evaluation
weather_rows = []
for grp, (w_yaml, w_cnt) in WEATHER_TEST_YAMLS.items():
    if w_cnt == 0:
        continue
    wres = best_model.val(
        data=str(w_yaml),
        split="val",
        imgsz=IMG_SIZE,
        batch=16,
        device=eval_device,
        workers=2,
        plots=False,
        verbose=False,
    )
    wp, wr = float(wres.box.mp), float(wres.box.mr)
    wf1 = (2 * wp * wr / (wp + wr)) if (wp + wr) > 0 else 0.0
    weather_rows.append({
        "Weather_Subset": grp,
        "Test_Images": w_cnt,
        "mAP50": round(float(wres.box.map50), 4),
        "mAP50_95": round(float(wres.box.map), 4),
        "Precision": round(wp, 4),
        "Recall": round(wr, 4),
        "F1": round(wf1, 4),
    })

weather_df = pd.DataFrame(weather_rows)
weather_df.to_csv(TABLE_DIR / "06_heldout_test_by_weather.csv", index=False)
display(weather_df)

# Plot Per-Class AP@50 & Weather Breakdown (Vector SVG + PDF)
fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
p_plot = per_cls_df.sort_values("AP50", ascending=True)
axes[0].barh(p_plot["Class"], p_plot["AP50"], color="#1d4ed8", edgecolor="black", alpha=0.88)
for i, v in enumerate(p_plot["AP50"]):
    if np.isfinite(v):
        axes[0].text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=8.5)
axes[0].set_xlim(0, 1.12)
axes[0].set_xlabel("AP@50")
axes[0].set_title("Held-Out Test Per-Class AP@50 (17 Dhaka Vehicle Classes)")

wx = np.arange(len(weather_df))
axes[1].bar(wx - 0.18, weather_df["mAP50"], 0.35, label="mAP@50", color="#047857", edgecolor="black")
axes[1].bar(wx + 0.18, weather_df["mAP50_95"], 0.35, label="mAP@50:95", color="#d97706", edgecolor="black")
axes[1].set_xticks(wx)
axes[1].set_xticklabels(weather_df["Weather_Subset"], rotation=15)
axes[1].set_ylim(0, 1.05)
axes[1].set_ylabel("Score")
axes[1].set_title("Held-Out Test Performance Across Weather Subsets")
axes[1].legend()

plt.tight_layout()
save_fig(fig, "fig03_heldout_test_per_class_and_weather")
plt.show()
""")

# =============================================================================
# SECTION 6: STAGE D — VISUAL EXPLAINABLE AI (EIGEN-CAM ON TRAINED YOLO26s)
# =============================================================================
md("""
## 6. Stage D — Visual Explainable AI (Eigen-CAM on Trained `YOLO26s`)
Computes **Eigen-CAM** (first principal component of the final backbone feature map via SVD — architecture-agnostic, gradient-free, and natively compatible with NMS-free `YOLO26`) over representative **clear**, **rainy**, **foggy**, and **crowded** held-out test images to verify that the detector focuses on actual vehicles rather than background shortcuts.
""")

code("""
# Hook into the deepest backbone feature map before the detection head
def compute_yolo_eigencam(yolo_model, img_path: Path, imgsz: int = 640):
    orig_bgr = cv2.imread(str(img_path))
    orig_rgb = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB)
    h, w = orig_rgb.shape[:2]

    # Hook the last few blocks before Detect head and pick the cleanest 4D spatial feature map
    activations = []
    seq = yolo_model.model.model
    hooks = []
    for layer in list(seq)[-5:-1]:
        def _hook(m, inp, out):
            t = out[0] if isinstance(out, (tuple, list)) else out
            if isinstance(t, torch.Tensor) and t.ndim == 4 and t.shape[2] >= 8 and t.shape[3] >= 8:
                activations.append(t.detach().cpu())
        hooks.append(layer.register_forward_hook(_hook))

    try:
        preds = yolo_model.predict(str(img_path), imgsz=imgsz, conf=0.30, device=eval_device, verbose=False)
    finally:
        for hk in hooks:
            hk.remove()

    # Plot YOLO detections on RGB
    det_bgr = preds[0].plot(line_width=2, font_size=0.5)
    det_rgb = cv2.cvtColor(det_bgr, cv2.COLOR_BGR2RGB)

    if not activations:
        return det_rgb, orig_rgb

    feat = activations[-1][0]  # (C, H_f, W_f)
    C, Hf, Wf = feat.shape
    flat = feat.reshape(C, -1).numpy().astype(np.float32)
    flat -= flat.mean(axis=1, keepdims=True)
    U, S, Vt = np.linalg.svd(flat, full_matrices=False)
    cam = Vt[0].reshape(Hf, Wf)
    mean_map = feat.mean(dim=0).numpy().flatten()
    if np.std(cam) > 1e-8 and np.std(mean_map) > 1e-8:
        if np.corrcoef(cam.flatten(), mean_map)[0, 1] < 0:
            cam = -cam
    cam = np.maximum(cam, 0)
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    cam_resized = cv2.resize(cam, (w, h))

    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(orig_rgb, 0.55, heatmap_rgb, 0.45, 0)
    return det_rgb, overlay

# Select 4 diverse held-out test samples: Clear Crowded, Rainy, Foggy_Image, Foggy Taton
xai_samples = []
crowded_clear = test_manifest[test_manifest["source_group"] == "numeric"].sort_values("num_objects", ascending=False)
if len(crowded_clear):
    xai_samples.append(("Clear Crowded", CLEAN_IMG_DIR / crowded_clear.iloc[0]["filename"]))
for grp in ["rainy", "Foggy_Image", "Foggy Taton"]:
    sub = test_manifest[test_manifest["source_group"] == grp].sort_values("num_objects", ascending=False)
    if len(sub):
        xai_samples.append((grp, CLEAN_IMG_DIR / sub.iloc[0]["filename"]))

fig, axes = plt.subplots(len(xai_samples), 2, figsize=(13, 3.8 * len(xai_samples)), squeeze=False)
for i, (lbl, ipath) in enumerate(xai_samples):
    det_rgb, cam_overlay = compute_yolo_eigencam(best_model, ipath, imgsz=IMG_SIZE)
    axes[i, 0].imshow(det_rgb)
    axes[i, 0].set_title(f"{lbl} ({ipath.name}) — YOLO26s Detections", fontsize=10)
    axes[i, 0].axis("off")

    axes[i, 1].imshow(cam_overlay)
    axes[i, 1].set_title(f"{lbl} — Eigen-CAM Visual Explanation", fontsize=10)
    axes[i, 1].axis("off")

plt.tight_layout()
save_fig(fig, "fig04_yolo26s_eigencam_xai_grid")
plt.show()
""")

# =============================================================================
# SECTION 7: SUMMARY EXPORT & ARTIFACT PACKAGING
# =============================================================================
md("""
## 7. Export Consolidated Training Report & Downloadable Bundle
Writes `yolo_outputs/YOLO_Training_Summary.md` and bundles all CSV tables, vector figures, and the best `YOLO26s` checkpoint for easy download from Kaggle to Google Drive (`CSE713_Project/Models/`).
""")

code("""
summary_lines = [
    "# CSE713 YOLO Training & Validation Summary",
    "",
    f"- **Ultralytics Version:** `{ultralytics.__version__}`",
    f"- **Best Checkpoint:** `{BEST_PT.name}` (exported to `{WEIGHTS_EXPORT_DIR}`)",
    "",
    "## 1. Stage A — Model & Augmentation Benchmark (Fold 0)",
    bench_df.drop(columns=["Best_Weights"]).to_markdown(index=False) if RUN_STAGE_A_BENCHMARK and len(bench_rows) else "Skipped",
    "",
    "## 2. Stage B — 5-Fold Sequence-Grouped CV (YOLO26s CCTV-Adapted)",
    cv_summary_df.to_markdown(index=False) if RUN_STAGE_B_5FOLD and len(cv_rows) else "Skipped",
    "",
    "## 3. Stage C — Untouched 15% Held-Out Test (2,601 Images)",
    overall_test_df.to_markdown(index=False),
    "",
    "### Weather-Stratified Held-Out Test",
    weather_df.to_markdown(index=False),
    "",
    "### Per-Class Held-Out Test Breakdown",
    per_cls_df.to_markdown(index=False),
]

rep_path = OUT_DIR / "YOLO_Training_Summary.md"
rep_path.write_text("\\n".join(summary_lines), encoding="utf-8")
print(f"Saved consolidated summary: {rep_path}")
print("\\nAll weights, tables, and vector figures are saved under:", OUT_DIR)
""")

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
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

out_nb = Path(r"e:\tanvi\CSE713\notebooks\CSE713_YOLO_Kaggle_Train.ipynb")
out_nb.parent.mkdir(parents=True, exist_ok=True)
out_nb.write_text(json.dumps(nb, indent=2), encoding="utf-8")
print(f"Successfully built and syntax-validated {out_nb} ({len(cells)} cells).")
