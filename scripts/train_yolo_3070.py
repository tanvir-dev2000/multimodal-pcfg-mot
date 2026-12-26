"""
CSE713 Local RTX 3070 (Windows / Linux CUDA) YOLO Training & Validation Runner.

Trains and validates the full vehicle detection benchmark on BNVD / ODS_New (17 Dhaka classes):
  - Stage A (Fold 0): YOLO11s (default), YOLO12s (default), YOLO26s (default), YOLO26s (CCTV-adapted)
  - Stage B (5-Fold CV): Sequence-grouped 5-fold CV on YOLO26s (reuses Fold 0 when epochs match)
  - Stage C (Test): Untouched 15% held-out test (2,601 images) + per-class + weather breakdown
  - Stage D (XAI): Eigen-CAM activation overlays on clear, rainy, foggy, and crowded test frames

Designed specifically for 8 GB VRAM GPUs (e.g., RTX 3070) and Windows multiprocessing safety:
  - Uses NTFS hardlinks (fallback to copy) so Administrator/Developer Mode is not required.
  - Uses batch=16 for YOLO11s/YOLO26s and batch=12 for attention-heavy YOLO12s to prevent 8 GB OOM.
  - Auto-downloads public Kaggle BNVD images via `kagglehub` if `--images` is not provided.
  - Resumable: any finished run with an existing `best.pt` is reused automatically.
"""

from __future__ import annotations

import argparse
import gc
import math
import os
import shutil
import sys
import time
import warnings
import zipfile
from pathlib import Path

os.environ["WANDB_DISABLED"] = "true"
os.environ["WANDB_MODE"] = "disabled"
os.environ["COMET_MODE"] = "disabled"
os.environ["MLFLOW_TRACKING_URI"] = ""
warnings.filterwarnings("ignore")

CLASS_NAMES = [
    "Bicycle", "Bus", "Bhotbhoti", "Car", "CNG", "Easybike", "Leguna",
    "Motorbike", "MPV", "Pedestrian", "Pickup", "PowerTiller", "Rickshaw",
    "ShoppingVan", "Truck", "Van", "Wheelbarrow",
]
NUM_CLASSES = len(CLASS_NAMES)

DEFAULT_AUG = dict(
    hsv_h=0.015, hsv_s=0.70, hsv_v=0.40,
    degrees=0.0, translate=0.10, scale=0.50,
    fliplr=0.50, mosaic=1.0, mixup=0.0, erasing=0.0,
)

CCTV_ADAPTED_AUG = dict(
    hsv_h=0.025, hsv_s=0.80, hsv_v=0.60,
    degrees=3.0, translate=0.12, scale=0.60,
    fliplr=0.50, mosaic=1.0, mixup=0.10, erasing=0.30,
)


def link_or_copy(src: Path, dst: Path) -> None:
    """Create a zero-space NTFS hardlink (Windows-safe without Admin); fallback to copy."""
    if dst.exists():
        return
    try:
        os.link(src, dst)
        return
    except OSError:
        pass
    try:
        os.symlink(src, dst)
        return
    except OSError:
        pass
    shutil.copy2(src, dst)


def find_ods_images_dir(search_root: Path) -> Path | None:
    """Locate folder containing ODS_New images (1.jpg & 10000.jpg)."""
    for dirpath, dirnames, filenames in os.walk(search_root):
        fset = set(filenames)
        if "1.jpg" in fset and "10000.jpg" in fset:
            dirnames[:] = []
            return Path(dirpath)
    return None


def resolve_images_dir(images_arg: str | None) -> Path:
    if images_arg:
        p = Path(images_arg).expanduser().resolve()
        if (p / "1.jpg").exists():
            return p
        found = find_ods_images_dir(p)
        if found:
            return found
        raise FileNotFoundError(f"Could not locate ODS_New images (1.jpg, 10000.jpg) inside {p}")

    # Check common local locations first
    for cand in [
        Path.cwd() / "data" / "ODS_New",
        Path.cwd() / "ODS_New",
        Path.cwd() / "Kaggle_Dataset",
    ]:
        if cand.exists():
            found = find_ods_images_dir(cand)
            if found:
                print(f"[AUTO-FOUND] Local ODS_New images: {found}")
                return found

    # Auto-download public BNVD dataset via kagglehub
    print("[DOWNLOAD] Fetching public BNVD dataset (sahabipin/bangladeshi-native-vehicle-dataset) via kagglehub...")
    try:
        import kagglehub
    except ImportError as exc:
        raise RuntimeError(
            "Dataset not found locally and `kagglehub` is not installed. "
            "Either pass `--images path/to/ODS_New/images` or install `kagglehub`."
        ) from exc

    dl_root = Path(kagglehub.dataset_download("sahabipin/bangladeshi-native-vehicle-dataset"))
    found = find_ods_images_dir(dl_root)
    if not found:
        raise FileNotFoundError(f"Downloaded dataset at {dl_root} but could not locate 1.jpg / 10000.jpg.")
    print(f"[READY] Downloaded BNVD images: {found}")
    return found


def prepare_clean_workspace(raw_images_dir: Path, splits_zip: Path, work_dir: Path):
    import pandas as pd
    import yaml

    clean_img_dir = work_dir / "images"
    clean_lbl_dir = work_dir / "labels"
    yaml_dir = work_dir / "configs"
    splits_extract = work_dir / "splits_src"
    for d in [clean_img_dir, clean_lbl_dir, yaml_dir, splits_extract]:
        d.mkdir(parents=True, exist_ok=True)

    # 1. Extract splits package
    if not (splits_extract / "splits" / "fold_0_train.txt").exists():
        print(f"[SETUP] Extracting {splits_zip} -> {splits_extract}")
        with zipfile.ZipFile(splits_zip, "r") as zf:
            zf.extractall(splits_extract)

    src_splits_dir = splits_extract / "splits"
    clean_labels_zip = splits_extract / "labels_cleaned.zip"
    assert (src_splits_dir / "fold_0_train.txt").exists(), f"Missing splits inside {splits_zip}"
    assert clean_labels_zip.exists(), f"Missing labels_cleaned.zip inside {splits_zip}"

    # 2. Populate cleaned labels
    existing_lbls = len(list(clean_lbl_dir.glob("*.txt")))
    if existing_lbls < 17000:
        print("[SETUP] Extracting 17,326 cleaned label files...")
        with zipfile.ZipFile(clean_labels_zip, "r") as zf:
            for member in zf.namelist():
                if member.endswith(".txt") and "labels_cleaned/" in member:
                    (clean_lbl_dir / Path(member).name).write_bytes(zf.read(member))
        print(f"        Cleaned labels ready: {len(list(clean_lbl_dir.glob('*.txt'))):,}")
    else:
        print(f"[SETUP] Cleaned labels already present: {existing_lbls:,}")

    # 3. Hardlink (or copy) 17,326 images
    existing_imgs = len(list(clean_img_dir.iterdir()))
    if existing_imgs < 17000:
        img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        src_imgs = [p for p in raw_images_dir.iterdir() if p.is_file() and p.suffix.lower() in img_exts]
        print(f"[SETUP] Linking {len(src_imgs):,} images into {clean_img_dir} (hardlink/copy)...")
        for p in src_imgs:
            link_or_copy(p, clean_img_dir / p.name)
        print(f"        Images ready: {len(list(clean_img_dir.iterdir())):,}")
    else:
        print(f"[SETUP] Images already prepared: {existing_imgs:,}")

    def write_abs_split(src_txt: Path, dst_txt: Path) -> int:
        names = [ln.strip() for ln in src_txt.read_text(encoding="utf-8").splitlines() if ln.strip()]
        abs_lines = [str((clean_img_dir / n).resolve()) for n in names if (clean_img_dir / n).exists()]
        dst_txt.write_text("\n".join(abs_lines) + "\n", encoding="utf-8")
        return len(abs_lines)

    test_n = write_abs_split(src_splits_dir / "test.txt", yaml_dir / "test.txt")
    fold_yamls = {}
    for k in range(5):
        trn_n = write_abs_split(src_splits_dir / f"fold_{k}_train.txt", yaml_dir / f"fold_{k}_train.txt")
        val_n = write_abs_split(src_splits_dir / f"fold_{k}_val.txt", yaml_dir / f"fold_{k}_val.txt")
        cfg = {
            "path": str(work_dir.resolve()),
            "train": str((yaml_dir / f"fold_{k}_train.txt").resolve()),
            "val": str((yaml_dir / f"fold_{k}_val.txt").resolve()),
            "test": str((yaml_dir / "test.txt").resolve()),
            "nc": NUM_CLASSES,
            "names": CLASS_NAMES,
        }
        yp = yaml_dir / f"fold_{k}.yaml"
        yp.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        fold_yamls[k] = yp
        print(f"        Fold {k}: train={trn_n:,} | val={val_n:,}")

    manifest_df = pd.read_csv(src_splits_dir / "ods_split_manifest.csv")
    test_manifest = manifest_df[manifest_df["split_bucket"] == "test"].copy()
    weather_yamls = {}
    for grp, gdf in test_manifest.groupby("source_group"):
        safe = grp.replace(" ", "_")
        t_path = yaml_dir / f"test_subset_{safe}.txt"
        abs_lines = [str((clean_img_dir / fn).resolve()) for fn in sorted(gdf["filename"]) if (clean_img_dir / fn).exists()]
        t_path.write_text("\n".join(abs_lines) + "\n", encoding="utf-8")
        cfg = {
            "path": str(work_dir.resolve()),
            "train": str((yaml_dir / "fold_0_train.txt").resolve()),
            "val": str(t_path.resolve()),
            "nc": NUM_CLASSES,
            "names": CLASS_NAMES,
        }
        yp = yaml_dir / f"test_subset_{safe}.yaml"
        yp.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        weather_yamls[grp] = (yp, len(abs_lines))

    return clean_img_dir, fold_yamls, weather_yamls, test_manifest, test_n


def main() -> None:
    parser = argparse.ArgumentParser(description="CSE713 Local RTX 3070 YOLO Benchmark & 5-Fold CV")
    parser.add_argument("--images", type=str, default=None, help="Path to ODS_New/images directory (optional; auto-downloads BNVD if omitted)")
    parser.add_argument("--splits", type=str, default="kaggle_package/ods_cleaned_splits.zip", help="Path to ods_cleaned_splits.zip")
    parser.add_argument("--work-dir", type=str, default="local_work/ods_clean_dataset", help="Working directory for cleaned dataset links")
    parser.add_argument("--out-dir", type=str, default="yolo_outputs", help="Output directory for weights, tables, figures, and summary")
    parser.add_argument("--epochs", type=int, default=15, help="Epochs for Stage A benchmark runs (default: 15)")
    parser.add_argument("--cv-epochs", type=int, default=15, help="Epochs for Stage B 5-fold CV runs (default: 15)")
    parser.add_argument("--imgsz", type=int, default=640, help="Input resolution (default: 640)")
    parser.add_argument("--batch", type=int, default=16, help="Batch size for YOLO11s/YOLO26s on 8 GB VRAM (default: 16)")
    parser.add_argument("--batch-yolo12", type=int, default=12, help="Safer batch size for attention-based YOLO12s on 8 GB VRAM (default: 12)")
    parser.add_argument("--workers", type=int, default=4, help="DataLoader workers (default: 4)")
    parser.add_argument("--folds", type=str, default="0,1,2,3,4", help="Comma-separated folds for Stage B (default: 0,1,2,3,4)")
    parser.add_argument("--skip-stage-a", action="store_true", help="Skip Stage A 4-model benchmark")
    parser.add_argument("--skip-stage-b", action="store_true", help="Skip Stage B 5-fold CV")
    args = parser.parse_args()

    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import torch
    import ultralytics
    from scipy import stats
    from ultralytics import YOLO, settings

    settings.update({"wandb": False, "comet": False, "mlflow": False, "tensorboard": False})
    plt.rcParams.update({
        "figure.dpi": 140, "savefig.dpi": 300, "font.size": 10,
        "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False,
        "svg.fonttype": "none", "pdf.fonttype": 42,
    })

    if not torch.cuda.is_available():
        print("[WARNING] CUDA GPU not detected! Training on CPU will be very slow. Check PyTorch CUDA installation.")
        device = "cpu"
    else:
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"[GPU] Detected: {gpu_name} ({vram_gb:.1f} GB VRAM) | Ultralytics {ultralytics.__version__}")
        device = 0

    out_dir = Path(args.out_dir).resolve()
    runs_dir = out_dir / "yolo_runs"
    fig_dir = out_dir / "figures"
    table_dir = out_dir / "tables"
    weights_dir = out_dir / "best_weights"
    for d in [out_dir, runs_dir, fig_dir, table_dir, weights_dir]:
        d.mkdir(parents=True, exist_ok=True)

    def save_fig(fig, name: str) -> None:
        fig.savefig(fig_dir / f"{name}.svg", bbox_inches="tight")
        fig.savefig(fig_dir / f"{name}.pdf", bbox_inches="tight")
        fig.savefig(fig_dir / f"{name}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"[FIG] Saved {name}.svg / .pdf / .png")

    raw_images_dir = resolve_images_dir(args.images)
    splits_zip = Path(args.splits).resolve()
    assert splits_zip.exists(), f"Could not find splits zip at {splits_zip}"

    clean_img_dir, fold_yamls, weather_yamls, test_manifest, test_n = prepare_clean_workspace(
        raw_images_dir, splits_zip, Path(args.work_dir).resolve()
    )

    def train_and_eval(run_name: str, weights_name: str, data_yaml: Path, epochs: int, aug_kwargs: dict, batch_sz: int):
        run_dir = runs_dir / run_name
        best_pt = run_dir / "weights" / "best.pt"
        train_min = np.nan

        if best_pt.exists():
            print(f"[SKIP TRAIN] Reusing existing checkpoint: {best_pt}")
        else:
            print(f"\n{'='*72}\nTraining {run_name} ({weights_name}, epochs={epochs}, batch={batch_sz})\n{'='*72}")
            t0 = time.time()
            model = YOLO(weights_name)
            model.train(
                data=str(data_yaml),
                epochs=epochs,
                imgsz=args.imgsz,
                batch=batch_sz,
                device=device,
                workers=args.workers,
                seed=42,
                project=str(runs_dir),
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
            train_min = (time.time() - t0) / 60.0
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        export_pt = weights_dir / f"{run_name}_best.pt"
        if best_pt.exists():
            shutil.copy2(best_pt, export_pt)

        model = YOLO(str(best_pt))
        val_res = model.val(
            data=str(data_yaml), split="val", imgsz=args.imgsz,
            batch=min(batch_sz, 16), device=device, workers=min(args.workers, 2),
            plots=False, verbose=False,
        )
        p = float(val_res.box.mp)
        r = float(val_res.box.mr)
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        inf_ms = float(val_res.speed.get("inference", np.nan))
        total_ms = sum(float(v) for v in val_res.speed.values())
        fps = 1000.0 / total_ms if total_ms > 0 else np.nan
        size_mb = best_pt.stat().st_size / (1024 ** 2)
        per_cls_ap50 = [np.nan] * NUM_CLASSES
        for pos, cid in enumerate(val_res.box.ap_class_index):
            per_cls_ap50[int(cid)] = float(val_res.box.ap50[pos])

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return {
            "Run": run_name,
            "Model": weights_name.replace(".pt", ""),
            "mAP50": round(float(val_res.box.map50), 4),
            "mAP50_95": round(float(val_res.box.map), 4),
            "Precision": round(p, 4),
            "Recall": round(r, 4),
            "F1": round(f1, 4),
            "Inf_ms": round(inf_ms, 2),
            "Total_ms": round(total_ms, 2),
            "FPS": round(fps, 1),
            "Model_MB": round(size_mb, 2),
            "Train_Min": round(train_min, 2) if np.isfinite(train_min) else np.nan,
            "Best_Weights": str(best_pt),
        }, per_cls_ap50

    # --- STAGE A: 4-Model & Augmentation Benchmark (Fold 0) ---
    bench_rows = []
    bench_per_class = {}
    bench_df = pd.DataFrame()
    if not args.skip_stage_a:
        configs = [
            ("stageA_yolo11s_default", "yolo11s.pt", DEFAULT_AUG, args.batch),
            ("stageA_yolo12s_default", "yolo12s.pt", DEFAULT_AUG, args.batch_yolo12),
            ("stageA_yolo26s_default", "yolo26s.pt", DEFAULT_AUG, args.batch),
            ("stageA_yolo26s_cctv_aug", "yolo26s.pt", CCTV_ADAPTED_AUG, args.batch),
        ]
        for rname, wname, aug, bsz in configs:
            row, ap50_vec = train_and_eval(rname, wname, fold_yamls[0], args.epochs, aug, bsz)
            bench_rows.append(row)
            bench_per_class[rname] = ap50_vec

        bench_df = pd.DataFrame(bench_rows).sort_values("mAP50_95", ascending=False).reset_index(drop=True)
        bench_df.to_csv(table_dir / "01_stageA_model_benchmark_fold0.csv", index=False)
        print("\n=== Stage A Fold-0 Benchmark ===")
        print(bench_df.drop(columns=["Best_Weights"]).to_string(index=False))

        if "stageA_yolo26s_default" in bench_per_class and "stageA_yolo26s_cctv_aug" in bench_per_class:
            a = np.array(bench_per_class["stageA_yolo26s_default"])
            b = np.array(bench_per_class["stageA_yolo26s_cctv_aug"])
            t_stat, t_p = stats.ttest_rel(b, a)
            try:
                _, w_p = stats.wilcoxon(b - a)
            except Exception:
                w_p = np.nan
            pd.DataFrame([{
                "Comparison": "YOLO26s (CCTV Aug) vs. YOLO26s (Default Aug) — 17-class AP@50",
                "Mean_Diff": round(float(np.mean(b - a)), 5),
                "Paired_t_stat": round(float(t_stat), 4),
                "Paired_t_p": float(f"{t_p:.4e}"),
                "Wilcoxon_p": float(f"{w_p:.4e}") if np.isfinite(w_p) else np.nan,
            }]).to_csv(table_dir / "01b_stageA_augmentation_significance.csv", index=False)

        fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
        x = np.arange(len(bench_df))
        axes[0].bar(x - 0.175, bench_df["mAP50"], 0.35, label="mAP@50", color="#1d4ed8", edgecolor="black")
        axes[0].bar(x + 0.175, bench_df["mAP50_95"], 0.35, label="mAP@50:95", color="#d97706", edgecolor="black")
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

    # --- STAGE B: Sequence-Grouped 5-Fold CV ---
    cv_rows = []
    cv_summary_df = pd.DataFrame()
    folds_list = [int(x.strip()) for x in args.folds.split(",") if x.strip()]
    if not args.skip_stage_b:
        for k in folds_list:
            rname = f"cv5_yolo26s_cctv_fold{k}"
            if k == 0 and args.cv_epochs == args.epochs:
                stageA_pt = runs_dir / "stageA_yolo26s_cctv_aug" / "weights" / "best.pt"
                fold0_pt = runs_dir / rname / "weights" / "best.pt"
                if stageA_pt.exists() and not fold0_pt.exists():
                    fold0_pt.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(stageA_pt, fold0_pt)
                    print(f"[REUSE FOLD 0] Copied Stage A checkpoint -> {fold0_pt}")
            row, _ = train_and_eval(rname, "yolo26s.pt", fold_yamls[k], args.cv_epochs, CCTV_ADAPTED_AUG, args.batch)
            row["Fold"] = k
            cv_rows.append(row)

        cv_df = pd.DataFrame(cv_rows)
        cv_df.to_csv(table_dir / "02_yolo26s_5fold_cv_results.csv", index=False)

        agg_rows = []
        n_f = len(cv_df)
        t_crit = stats.t.ppf(0.975, df=max(n_f - 1, 1)) if n_f > 1 else 0.0
        for col in ["mAP50", "mAP50_95", "Precision", "Recall", "F1", "Inf_ms", "FPS"]:
            vals = cv_df[col].dropna().to_numpy(dtype=float)
            mu = float(np.mean(vals))
            sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            half = t_crit * sd / math.sqrt(max(len(vals), 1)) if len(vals) > 1 else 0.0
            agg_rows.append({
                "Metric": col, "Mean": round(mu, 4), "Std": round(sd, 4),
                "CI95_Low": round(mu - half, 4), "CI95_High": round(mu + half, 4),
            })
        cv_summary_df = pd.DataFrame(agg_rows)
        cv_summary_df.to_csv(table_dir / "03_yolo26s_5fold_cv_summary_ci95.csv", index=False)
        print("\n=== Stage B 5-Fold CV Summary ===")
        print(cv_summary_df.to_string(index=False))

        fig, ax = plt.subplots(figsize=(9, 4.5))
        fx = cv_df["Fold"].astype(str)
        ax.plot(fx, cv_df["mAP50"], marker="o", lw=2, label="mAP@50", color="#1d4ed8")
        ax.plot(fx, cv_df["mAP50_95"], marker="s", lw=2, label="mAP@50:95", color="#d97706")
        ax.plot(fx, cv_df["F1"], marker="^", lw=2, label="F1-Score", color="#047857")
        ax.set_ylim(0, 1.0)
        ax.set_xlabel("Validation Fold (Sequence-Grouped)")
        ax.set_ylabel("Score")
        ax.set_title("YOLO26s (CCTV-Adapted) 5-Fold Cross-Validation Stability")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()
        plt.tight_layout()
        save_fig(fig, "fig02_yolo26s_5fold_cv_stability")

    # --- STAGE C: Untouched 15% Held-Out Test + Weather Breakdown ---
    best_row = max(cv_rows, key=lambda r: r["mAP50_95"]) if cv_rows else max(bench_rows, key=lambda r: r["mAP50_95"])
    best_pt = Path(best_row["Best_Weights"])
    canonical_pt = weights_dir / "yolo26s_dhaka_best.pt"
    shutil.copy2(best_pt, canonical_pt)
    print(f"\n[BEST CHECKPOINT] {best_pt} -> {canonical_pt}")

    best_model = YOLO(str(best_pt))
    test_res = best_model.val(
        data=str(fold_yamls[0]), split="test", imgsz=args.imgsz,
        batch=16, device=device, workers=min(args.workers, 2),
        plots=True, project=str(out_dir), name="heldout_test_eval", exist_ok=True, verbose=False,
    )
    tp, tr = float(test_res.box.mp), float(test_res.box.mr)
    tf1 = (2 * tp * tr / (tp + tr)) if (tp + tr) > 0 else 0.0
    overall_test_df = pd.DataFrame([{
        "Split": f"Held-Out Test (All {test_n:,} images)",
        "Images": int(test_n),
        "mAP50": round(float(test_res.box.map50), 4),
        "mAP50_95": round(float(test_res.box.map), 4),
        "Precision": round(tp, 4), "Recall": round(tr, 4), "F1": round(tf1, 4),
        "Inf_ms": round(float(test_res.speed.get("inference", np.nan)), 2),
    }])
    overall_test_df.to_csv(table_dir / "04_heldout_test_overall.csv", index=False)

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
    per_cls_df.to_csv(table_dir / "05_heldout_test_per_class.csv", index=False)

    weather_rows = []
    for grp, (w_yaml, w_cnt) in weather_yamls.items():
        if w_cnt == 0:
            continue
        wres = best_model.val(data=str(w_yaml), split="val", imgsz=args.imgsz, batch=16, device=device, workers=min(args.workers, 2), plots=False, verbose=False)
        wp, wr = float(wres.box.mp), float(wres.box.mr)
        wf1 = (2 * wp * wr / (wp + wr)) if (wp + wr) > 0 else 0.0
        weather_rows.append({
            "Weather_Subset": grp, "Test_Images": w_cnt,
            "mAP50": round(float(wres.box.map50), 4), "mAP50_95": round(float(wres.box.map), 4),
            "Precision": round(wp, 4), "Recall": round(wr, 4), "F1": round(wf1, 4),
        })
    weather_df = pd.DataFrame(weather_rows)
    weather_df.to_csv(table_dir / "06_heldout_test_by_weather.csv", index=False)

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

    # --- STAGE D: Eigen-CAM Visual XAI ---
    xai_samples = []
    crowded = test_manifest[test_manifest["source_group"] == "numeric"].sort_values("num_objects", ascending=False)
    if len(crowded):
        xai_samples.append(("Clear Crowded", clean_img_dir / crowded.iloc[0]["filename"]))
    for grp in ["rainy", "Foggy_Image", "Foggy Taton"]:
        sub = test_manifest[test_manifest["source_group"] == grp].sort_values("num_objects", ascending=False)
        if len(sub):
            xai_samples.append((grp, clean_img_dir / sub.iloc[0]["filename"]))

    if xai_samples:
        _ = best_model.predict(str(xai_samples[0][1]), imgsz=args.imgsz, conf=0.30, device=device, verbose=False)
    live_seq = best_model.predictor.model.model.model if getattr(best_model, "predictor", None) else best_model.model.model

    def compute_eigencam(img_path: Path):
        orig_bgr = cv2.imread(str(img_path))
        orig_rgb = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB)
        h, w = orig_rgb.shape[:2]
        activations = []
        hooks = []
        for layer in list(live_seq)[-6:-1]:
            def _hook(m, inp, out):
                t = out[0] if isinstance(out, (tuple, list)) else out
                if isinstance(t, torch.Tensor) and t.ndim == 4 and t.shape[2] >= 8 and t.shape[3] >= 8:
                    activations.append(t.detach().cpu())
            hooks.append(layer.register_forward_hook(_hook))
        try:
            preds = best_model.predict(str(img_path), imgsz=args.imgsz, conf=0.30, device=device, verbose=False)
        finally:
            for hk in hooks:
                hk.remove()
        det_rgb = cv2.cvtColor(preds[0].plot(line_width=2, font_size=0.5), cv2.COLOR_BGR2RGB)
        if not activations:
            return det_rgb, orig_rgb
        feat = activations[-1][0]
        C, Hf, Wf = feat.shape
        flat = feat.reshape(C, -1).numpy().astype(np.float32)
        flat -= flat.mean(axis=1, keepdims=True)
        _, _, Vt = np.linalg.svd(flat, full_matrices=False)
        cam = Vt[0].reshape(Hf, Wf)
        mean_map = feat.mean(dim=0).numpy().flatten()
        if np.std(cam) > 1e-8 and np.std(mean_map) > 1e-8 and np.corrcoef(cam.flatten(), mean_map)[0, 1] < 0:
            cam = -cam
        cam = np.maximum(cam, 0)
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        heatmap_rgb = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * cv2.resize(cam, (w, h))), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
        return det_rgb, cv2.addWeighted(orig_rgb, 0.55, heatmap_rgb, 0.45, 0)

    fig, axes = plt.subplots(len(xai_samples), 2, figsize=(13, 3.8 * len(xai_samples)), squeeze=False)
    for i, (lbl, ipath) in enumerate(xai_samples):
        det_rgb, cam_overlay = compute_eigencam(ipath)
        axes[i, 0].imshow(det_rgb)
        axes[i, 0].set_title(f"{lbl} ({ipath.name}) — YOLO26s Detections", fontsize=10)
        axes[i, 0].axis("off")
        axes[i, 1].imshow(cam_overlay)
        axes[i, 1].set_title(f"{lbl} — Eigen-CAM Visual Explanation", fontsize=10)
        axes[i, 1].axis("off")
    plt.tight_layout()
    save_fig(fig, "fig04_yolo26s_eigencam_xai_grid")

    # --- SUMMARY REPORT ---
    lines = [
        "# CSE713 YOLO Training & Validation Summary (RTX 3070)",
        "",
        f"- **Ultralytics Version:** `{ultralytics.__version__}`",
        f"- **Best Checkpoint:** `{canonical_pt.name}` (`{canonical_pt.stat().st_size / (1024**2):.2f} MB`)",
        f"- **Epochs:** Stage A = `{args.epochs}`, Stage B 5-Fold CV = `{args.cv_epochs}`",
        "",
        "## 1. Stage A — Model & Augmentation Benchmark (Fold 0)",
        bench_df.drop(columns=["Best_Weights"]).to_markdown(index=False) if len(bench_df) else "Skipped",
        "",
        "## 2. Stage B — 5-Fold Sequence-Grouped CV (YOLO26s CCTV-Adapted)",
        cv_summary_df.to_markdown(index=False) if len(cv_summary_df) else "Skipped",
        "",
        "## 3. Stage C — Untouched 15% Held-Out Test",
        overall_test_df.to_markdown(index=False),
        "",
        "### Weather-Stratified Held-Out Test",
        weather_df.to_markdown(index=False),
        "",
        "### Per-Class Held-Out Test Breakdown",
        per_cls_df.to_markdown(index=False),
    ]
    summary_p = out_dir / "YOLO_Training_Summary.md"
    summary_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[DONE] Consolidated summary saved to: {summary_p}")
    print(f"[DONE] Best Dhaka YOLO26s weights saved to: {canonical_pt}")


if __name__ == "__main__":
    main()
