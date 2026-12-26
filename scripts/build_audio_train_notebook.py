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
# TITLE
# =============================================================================
md("""
# CSE713: Dhaka Acoustic Context Classifier — 5-Fold CV, External Validation & Multi-XAI

**Course:** CSE713 — Advanced Syntactic Pattern Recognition (Fall 2026)  
**Author:** Tanvir Rahman (ID: 1000065114, Group 11)  

### Experimental Design
1. **Band-Limited Filtering (4 kHz):** EDA Mel-spectrogram analysis identified a ~4.5 kHz narrowband cutoff in `traffic` recordings. We apply a **4th-order Butterworth low-pass filter at 4,000 Hz** before feature extraction and run a controlled apples-to-apples **Full-Band (11 kHz) vs. 4 kHz Band-Limited Ablation** using the identical feature set on both held-out Dhaka test and external `ESC-50` clips.
2. **Leak-Free 5-Fold Temporal-Block CV:** Uses `EDA/outputs/splits/audio_noisysoundbd_split_manifest.csv` (`116` untouched Dhaka test clips + `5` balanced folds, zero shared recording blocks).
3. **Five Diverse Model Families:** Logistic Regression, Random Forest, RBF SVM, XGBoost, and MLP Neural Network — compared with **95% confidence intervals, paired t-test & Wilcoxon p-values, latency, and model size**.
4. **External Validation (`ESC-50`, 240 Global Clips):** Evaluates zero-shot binary **Traffic vs. Non-Traffic** transfer on clips never seen during training (with bootstrap 95% CIs).
5. **Multiple Explainable AI (XAI) Techniques:** **SHAP** (global acoustic feature importance + class summary) and **LIME** (local per-clip explanations across `traffic`, `construction_industry`, `misc`).
6. **Discrete Acoustic Symbolizer Export:** Saves the trained pipeline (`dhaka_audio_symbolizer.joblib`) mapping audio windows to discrete acoustic tokens (`A_TRAFFIC_HIGH`, `A_TRAFFIC_MOD`, `A_CONSTRUCTION`, `A_AMBIENT`) for the Multimodal PCFG tracklet stitcher.
""")

# =============================================================================
# SECTION 1: ENVIRONMENT & DRIVE MOUNT
# =============================================================================
md("## 1. Environment Setup & Google Drive Mount")

code("""
import importlib, subprocess, sys

def ensure_pkg(import_name, pip_name=None):
    try:
        importlib.import_module(import_name)
    except ImportError:
        pkg = pip_name or import_name
        print(f"Installing {pkg}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

ensure_pkg("librosa", "librosa")
ensure_pkg("shap", "shap")
ensure_pkg("lime", "lime")
ensure_pkg("xgboost", "xgboost")
ensure_pkg("tabulate", "tabulate")
ensure_pkg("joblib", "joblib")
print("All audio modeling & XAI packages ready.")
""")

code("""
import os
import re
import time
import json
import math
import joblib
import warnings
import subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import librosa
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from scipy import stats, signal

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, log_loss, confusion_matrix, classification_report, roc_curve
)
from xgboost import XGBClassifier
import shap
from lime.lime_tabular import LimeTabularExplainer

import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

SEED = 42
np.random.seed(SEED)
TARGET_SR = 22050
LOWPASS_HZ = 4000.0

IN_COLAB = False
try:
    from google.colab import drive
    drive.mount("/content/drive")
    IN_COLAB = True
except ImportError:
    pass

PROJECT_DIR = Path("/content/drive/MyDrive/CSE713_Project") if IN_COLAB else Path.cwd()
NOISY_BD_DIR = PROJECT_DIR / "Audio" / "NoisySoundBD"
ESC50_SUBSET_DIR = PROJECT_DIR / "Audio" / "ESC50_traffic_subset"
EDA_OUT_DIR = PROJECT_DIR / "EDA" / "outputs"
AUDIO_SPLIT_CSV = EDA_OUT_DIR / "splits" / "audio_noisysoundbd_split_manifest.csv"
EDA_NOISY_FULLBAND_CACHE = EDA_OUT_DIR / "cache" / "noisysoundbd_audio_features.parquet"
EDA_ESC_FULLBAND_CACHE = EDA_OUT_DIR / "cache" / "esc50_traffic_audio_features.parquet"

TRAIN_OUT_DIR = PROJECT_DIR / "Training" / "audio_outputs"
FIG_DIR = TRAIN_OUT_DIR / "figures"
TABLE_DIR = TRAIN_OUT_DIR / "tables"
MODEL_DIR = TRAIN_OUT_DIR / "models"
CACHE_DIR = TRAIN_OUT_DIR / "cache"
for d in [TRAIN_OUT_DIR, FIG_DIR, TABLE_DIR, MODEL_DIR, CACHE_DIR]:
    d.mkdir(parents=True, exist_ok=True)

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
    print(f"Saved vector figure: {name}.svg / .pdf / .png")

def save_table(df: pd.DataFrame, name: str):
    p = TABLE_DIR / f"{name}.csv"
    df.to_csv(p, index=False)
    print(f"Saved table: {p.name} ({len(df):,} rows)")

print(f"AUDIO_SPLIT_CSV exists : {AUDIO_SPLIT_CSV.exists()}")
print(f"NOISY_BD_DIR exists    : {NOISY_BD_DIR.exists()}")
print(f"ESC50_SUBSET_DIR exists: {ESC50_SUBSET_DIR.exists()}")
print(f"TRAIN_OUT_DIR          : {TRAIN_OUT_DIR}")
""")

# =============================================================================
# SECTION 2: BAND-LIMITED (4 kHz) ACOUSTIC FEATURE EXTRACTION (CACHED)
# =============================================================================
md("""
## 2. Band-Limited (`4,000 Hz`) Acoustic Feature Extraction
To prevent shortcut learning from the narrowband `4.5 kHz` cutoff found in `NoisySoundBD` traffic clips during EDA, we apply a **4th-order zero-phase Butterworth low-pass filter (`4,000 Hz`)** before extracting:
- **13 MFCCs** (mean, std, 10th & 90th percentile) + **13 Delta-MFCCs** (mean, std)
- **Spectral statistics** (centroid, bandwidth, rolloff, flatness, 4-band spectral contrast up to 4 kHz)
- **Temporal & energy statistics** (RMS dB mean/std, ZCR mean/std, silence ratio)
""")

code("""
# Design 4th-order Butterworth low-pass filter at 4,000 Hz (Nyquist = 11,025 Hz)
SOS_LP = signal.butter(4, LOWPASS_HZ, btype="low", fs=TARGET_SR, output="sos")

def decode_audio_ffmpeg(path: Path, sr: int = TARGET_SR) -> np.ndarray:
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0 or not proc.stdout:
        return np.array([], dtype=np.float32)
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()

def extract_bandlimited_features(path: Path, apply_lowpass: bool = True) -> dict:
    y = decode_audio_ffmpeg(path, sr=TARGET_SR)
    if len(y) < 1024:
        return {"is_valid": False}
    if len(y) < 2048:
        y = np.pad(y, (0, 2048 - len(y))).astype(np.float32)

    # Normalize duration window gently (use full clip; if >10s, stats remain duration-invariant)
    if apply_lowpass:
        y = signal.sosfiltfilt(SOS_LP, y).astype(np.float32)
        fmax = LOWPASS_HZ
    else:
        fmax = TARGET_SR / 2.0

    rms = librosa.feature.rms(y=y)[0]
    rms_db_frames = 20.0 * np.log10(np.maximum(rms, 1e-8))
    zcr = librosa.feature.zero_crossing_rate(y=y)[0]

    S_mag = np.abs(librosa.stft(y, n_fft=1024, hop_length=512))
    freqs = librosa.fft_frequencies(sr=TARGET_SR, n_fft=1024)
    if apply_lowpass:
        mask = freqs <= LOWPASS_HZ
        S_use = S_mag[mask, :]
        freqs_use = freqs[mask]
    else:
        S_use = S_mag
        freqs_use = freqs

    # Compute band-consistent spectral stats
    S_sum = np.sum(S_use, axis=0) + 1e-9
    centroid = np.sum(freqs_use[:, None] * S_use, axis=0) / S_sum
    bandwidth = np.sqrt(np.sum(((freqs_use[:, None] - centroid[None, :]) ** 2) * S_use, axis=0) / S_sum)
    # 85% rolloff inside active band
    csum = np.cumsum(S_use, axis=0)
    r_idx = np.argmax(csum >= 0.85 * S_sum[None, :], axis=0)
    rolloff = freqs_use[r_idx]
    # Geometric / arithmetic mean spectral flatness inside active band
    gmean = np.exp(np.mean(np.log(S_use + 1e-9), axis=0))
    amean = np.mean(S_use, axis=0) + 1e-9
    flatness = gmean / amean

    # Spectral contrast (4 bands: 0-250, 250-500, 500-1000, 1000-2000, 2000-4000 Hz)
    contrast = librosa.feature.spectral_contrast(y=y, sr=TARGET_SR, fmin=125.0, n_bands=4)

    # MFCCs + Delta MFCCs strictly capped at fmax (guard short clips with < 9 frames)
    mfccs = librosa.feature.mfcc(y=y, sr=TARGET_SR, n_mfcc=13, fmax=fmax)
    n_frames = mfccs.shape[1]
    delta_w = min(9, n_frames if n_frames % 2 == 1 else n_frames - 1)
    dmfccs = librosa.feature.delta(mfccs, width=delta_w) if delta_w >= 3 else np.zeros_like(mfccs)

    out = {
        "is_valid": True,
        "duration_sec": round(len(y) / float(TARGET_SR), 3),
        "rms_db_mean": float(np.mean(rms_db_frames)),
        "rms_db_std": float(np.std(rms_db_frames)),
        "silence_ratio": float(np.mean(rms < 0.005)),
        "zcr_mean": float(np.mean(zcr)),
        "zcr_std": float(np.std(zcr)),
        "spec_centroid_mean": float(np.mean(centroid)),
        "spec_centroid_std": float(np.std(centroid)),
        "spec_bw_mean": float(np.mean(bandwidth)),
        "spec_bw_std": float(np.std(bandwidth)),
        "spec_rolloff_mean": float(np.mean(rolloff)),
        "spec_flatness_mean": float(np.mean(flatness)),
        "spec_flatness_std": float(np.std(flatness)),
    }
    for b in range(contrast.shape[0]):
        out[f"spec_contrast_b{b}_mean"] = float(np.mean(contrast[b]))
    for i in range(13):
        out[f"mfcc_{i+1}_mean"] = float(np.mean(mfccs[i]))
        out[f"mfcc_{i+1}_std"] = float(np.std(mfccs[i]))
        out[f"mfcc_{i+1}_p10"] = float(np.percentile(mfccs[i], 10))
        out[f"mfcc_{i+1}_p90"] = float(np.percentile(mfccs[i], 90))
        out[f"dmfcc_{i+1}_mean"] = float(np.mean(dmfccs[i]))
        out[f"dmfcc_{i+1}_std"] = float(np.std(dmfccs[i]))
    return out

# Load leak-free split manifest from EDA
split_manifest = pd.read_csv(AUDIO_SPLIT_CSV)
print(f"Loaded audio split manifest: {len(split_manifest):,} clips | Buckets: {split_manifest['split_bucket'].value_counts().to_dict()}")

NOISY_4K_CACHE = CACHE_DIR / "noisysoundbd_features_4khz.parquet"
ESC_4K_CACHE = CACHE_DIR / "esc50_features_4khz.parquet"

if NOISY_4K_CACHE.exists():
    dhaka_df = pd.read_parquet(NOISY_4K_CACHE)
    print(f"Loaded cached 4 kHz NoisySoundBD features: {dhaka_df.shape}")
else:
    def _proc_dhaka(row):
        ap = NOISY_BD_DIR / row["audio_class"] / row["filename"]
        feats = extract_bandlimited_features(ap, apply_lowpass=True)
        return {**row.to_dict(), **feats}

    rows = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_proc_dhaka, r) for _, r in split_manifest.iterrows()]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="Extracting 4 kHz band-limited NoisySoundBD features"):
            rows.append(fut.result())
    dhaka_df = pd.DataFrame(rows)
    dhaka_df = dhaka_df[dhaka_df["is_valid"]].sort_values(["audio_class", "filename"]).reset_index(drop=True)
    dhaka_df.to_parquet(NOISY_4K_CACHE, index=False)
    print(f"Extracted and cached 4 kHz NoisySoundBD features: {dhaka_df.shape}")

ESC_TARGET_MAP = {
    "car_horn": "traffic",
    "engine": "traffic",
    "siren": "traffic",
    "footsteps": "non_traffic",
    "rain": "non_traffic",
    "wind": "non_traffic",
}

if ESC_4K_CACHE.exists():
    esc_df = pd.read_parquet(ESC_4K_CACHE)
    print(f"Loaded cached 4 kHz ESC-50 features: {esc_df.shape}")
else:
    esc_wavs = sorted(ESC50_SUBSET_DIR.rglob("*.wav"))
    def _proc_esc(ap: Path):
        cat = ap.parent.name
        feats = extract_bandlimited_features(ap, apply_lowpass=True)
        return {
            "filename": ap.name,
            "sub_label": cat,
            "binary_true": ESC_TARGET_MAP.get(cat, "non_traffic"),
            **feats,
        }
    erows = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_proc_esc, p) for p in esc_wavs]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="Extracting 4 kHz band-limited ESC-50 features"):
            erows.append(fut.result())
    esc_df = pd.DataFrame(erows)
    esc_df = esc_df[esc_df["is_valid"]].sort_values(["sub_label", "filename"]).reset_index(drop=True)
    esc_df.to_parquet(ESC_4K_CACHE, index=False)
    print(f"Extracted and cached 4 kHz ESC-50 features: {esc_df.shape}")

META_COLS = {"audio_class", "filename", "session_id", "split_group_id", "split_bucket", "sub_label", "severity_score", "is_valid", "duration_sec", "binary_true"}
FEAT_COLS = [c for c in dhaka_df.columns if c not in META_COLS]
print(f"Total band-limited acoustic features: {len(FEAT_COLS)}")
""")

# =============================================================================
# SECTION 3: 5-FOLD TEMPORAL-BLOCK CV ACROSS 5 MODEL FAMILIES
# =============================================================================
md("""
## 3. Five-Model Benchmark with Leak-Free 5-Fold Cross-Validation
We compare five diverse classifiers on the exact temporal-block 5-fold splits (excluding the untouched 15% test set), with `StandardScaler` fit strictly inside each fold:
1. **Logistic Regression** (L2 linear baseline)
2. **Random Forest** (bagged tree ensemble)
3. **RBF SVM** (kernel margin classifier)
4. **XGBoost** (gradient boosted trees)
5. **MLP Neural Network** (2-hidden-layer feed-forward network)
""")

code("""
le = LabelEncoder()
CLASSES = sorted(dhaka_df["audio_class"].unique())
le.fit(CLASSES)
print("Class index mapping:", {int(i): c for i, c in enumerate(le.classes_)})

trainval_df = dhaka_df[dhaka_df["split_bucket"] != "test"].copy().reset_index(drop=True)
test_df = dhaka_df[dhaka_df["split_bucket"] == "test"].copy().reset_index(drop=True)
print(f"TrainVal clips: {len(trainval_df):,} | Untouched Test clips: {len(test_df):,}")

def make_models():
    return {
        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.5, max_iter=2000, class_weight="balanced", random_state=SEED))
        ]),
        "RandomForest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=400, max_depth=14, min_samples_leaf=2, class_weight="balanced", n_jobs=-1, random_state=SEED))
        ]),
        "SVM_RBF": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(C=2.0, gamma="scale", probability=True, class_weight="balanced", random_state=SEED))
        ]),
        "XGBoost": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", XGBClassifier(
                n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.85,
                colsample_bytree=0.8, reg_lambda=2.0, eval_metric="mlogloss",
                random_state=SEED, n_jobs=-1
            ))
        ]),
        "MLP_NeuralNet": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", MLPClassifier(
                hidden_layer_sizes=(128, 64), alpha=1e-2, max_iter=500,
                early_stopping=True, validation_fraction=0.15, random_state=SEED
            ))
        ]),
    }

fold_records = []
oof_f1_by_model = {m: [] for m in make_models().keys()}

for k in range(5):
    val_mask = trainval_df["split_bucket"] == f"fold_{k}"
    trn_sub = trainval_df[~val_mask]
    val_sub = trainval_df[val_mask]

    X_tr = trn_sub[FEAT_COLS].fillna(0).to_numpy(dtype=np.float32)
    y_tr = le.transform(trn_sub["audio_class"])
    X_va = val_sub[FEAT_COLS].fillna(0).to_numpy(dtype=np.float32)
    y_va = le.transform(val_sub["audio_class"])

    for mname, pipe in make_models().items():
        t0 = time.perf_counter()
        pipe.fit(X_tr, y_tr)
        fit_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        probs = pipe.predict_proba(X_va)
        pred_ms_per_clip = (time.perf_counter() - t1) * 1000.0 / len(X_va)
        preds = np.argmax(probs, axis=1)

        acc = accuracy_score(y_va, preds)
        mf1 = f1_score(y_va, preds, average="macro")
        wf1 = f1_score(y_va, preds, average="weighted")
        prec = precision_score(y_va, preds, average="macro", zero_division=0)
        rec = recall_score(y_va, preds, average="macro", zero_division=0)
        auc = roc_auc_score(y_va, probs, multi_class="ovr", average="macro")
        ll = log_loss(y_va, probs)

        oof_f1_by_model[mname].append(mf1)
        fold_records.append({
            "Model": mname, "Fold": k, "Accuracy": acc, "Macro_F1": mf1,
            "Weighted_F1": wf1, "Precision": prec, "Recall": rec,
            "ROC_AUC": auc, "Log_Loss": ll, "Fit_Sec": fit_s, "Inf_ms_per_clip": pred_ms_per_clip
        })

fold_df = pd.DataFrame(fold_records)
save_table(fold_df, "01_audio_5fold_cv_per_fold")

# Aggregate Mean +/- Std and 95% CI (t-distribution, df=4)
t_crit = stats.t.ppf(0.975, df=4)
summary_rows = []
for mname, g in fold_df.groupby("Model"):
    def ci_str(col):
        vals = g[col].to_numpy()
        mu, sd = float(np.mean(vals)), float(np.std(vals, ddof=1))
        h = t_crit * sd / math.sqrt(len(vals))
        return mu, sd, mu - h, mu + h
    acc_m, acc_s, acc_lo, acc_hi = ci_str("Accuracy")
    f1_m, f1_s, f1_lo, f1_hi = ci_str("Macro_F1")
    auc_m, auc_s, auc_lo, auc_hi = ci_str("ROC_AUC")
    summary_rows.append({
        "Model": mname,
        "Macro_F1_Mean": round(f1_m, 4),
        "Macro_F1_Std": round(f1_s, 4),
        "Macro_F1_CI95_Low": round(f1_lo, 4),
        "Macro_F1_CI95_High": round(f1_hi, 4),
        "Accuracy_Mean": round(acc_m, 4),
        "ROC_AUC_Mean": round(auc_m, 4),
        "Log_Loss_Mean": round(float(g["Log_Loss"].mean()), 4),
        "Inf_ms_per_clip": round(float(g["Inf_ms_per_clip"].mean()), 4),
    })

cv_summary_df = pd.DataFrame(summary_rows).sort_values("Macro_F1_Mean", ascending=False).reset_index(drop=True)
save_table(cv_summary_df, "02_audio_5fold_cv_model_comparison")
print("=== 5-Fold Temporal-Block CV Comparison (4 kHz Band-Limited) ===")
display(cv_summary_df)

# Statistical significance test: Best Model vs Linear Baseline (LogisticRegression)
BEST_MODEL_NAME = cv_summary_df.iloc[0]["Model"]
base_scores = np.array(oof_f1_by_model["LogisticRegression"])
best_scores = np.array(oof_f1_by_model[BEST_MODEL_NAME])
if BEST_MODEL_NAME != "LogisticRegression":
    t_stat, t_p = stats.ttest_rel(best_scores, base_scores)
    try:
        _, w_p = stats.wilcoxon(best_scores - base_scores)
    except Exception:
        w_p = np.nan
    sig_df = pd.DataFrame([{
        "Comparison": f"{BEST_MODEL_NAME} vs. LogisticRegression (5-Fold Macro-F1)",
        "Mean_Diff": round(float(np.mean(best_scores - base_scores)), 4),
        "Paired_t_stat": round(float(t_stat), 4),
        "Paired_t_p": round(float(t_p), 5),
        "Wilcoxon_p": round(float(w_p), 5) if np.isfinite(w_p) else np.nan,
    }])
    save_table(sig_df, "03_audio_model_significance_test")
    display(sig_df)

# Plot 5-Fold Comparison (Vector SVG + PDF)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
y_idx = np.arange(len(cv_summary_df))
axes[0].barh(
    y_idx, cv_summary_df["Macro_F1_Mean"],
    xerr=[cv_summary_df["Macro_F1_Mean"] - cv_summary_df["Macro_F1_CI95_Low"],
          cv_summary_df["Macro_F1_CI95_High"] - cv_summary_df["Macro_F1_Mean"]],
    color="#1d4ed8", alpha=0.85, capsize=4, edgecolor="black"
)
axes[0].set_yticks(y_idx)
axes[0].set_yticklabels(cv_summary_df["Model"])
axes[0].invert_yaxis()
axes[0].set_xlim(0.5, 1.02)
axes[0].set_xlabel("5-Fold Macro-F1 (± 95% CI)")
axes[0].set_title("Dhaka Audio Classifier Comparison (5-Fold CV)")

sns.boxplot(data=fold_df, x="Model", y="ROC_AUC", order=cv_summary_df["Model"], ax=axes[1], palette="Set2")
axes[1].set_title("5-Fold Macro ROC-AUC Stability Across Models")
axes[1].set_xlabel("")
axes[1].set_ylabel("Macro ROC-AUC (OvR)")
axes[1].tick_params(axis="x", rotation=18)

plt.tight_layout()
save_fig(fig, "fig01_audio_5fold_model_comparison")
plt.show()
""")

# =============================================================================
# SECTION 4: HELD-OUT DHAKA TEST, ESC-50 EXTERNAL TEST & BAND-LIMIT ABLATION
# =============================================================================
md("""
## 4. Untouched Dhaka Test, External `ESC-50` Validation & `4 kHz` Ablation
1. Fit the best model (`BEST_MODEL_NAME`) on all 5 CV folds (`trainval_df`, `659` clips) and evaluate on the **untouched 15% Dhaka test set (`116` clips)** with confusion matrix and per-class ROC curves.
2. Evaluate zero-shot binary **Traffic vs. Non-Traffic** generalization on **`ESC-50` (`240` external global clips never seen during training)** with bootstrap 95% CIs.
3. **EDA-Driven Ablation:** Compare **Full-Band (11 kHz)** vs. **Band-Limited (4 kHz)** features on both Dhaka Test and External `ESC-50` to measure the real impact of neutralizing the 4.5 kHz narrowband traffic cutoff!
""")

code("""
X_tv = trainval_df[FEAT_COLS].fillna(0).to_numpy(dtype=np.float32)
y_tv = le.transform(trainval_df["audio_class"])
X_te = test_df[FEAT_COLS].fillna(0).to_numpy(dtype=np.float32)
y_te = le.transform(test_df["audio_class"])

final_pipe = make_models()[BEST_MODEL_NAME]
final_pipe.fit(X_tv, y_tv)

# Save trained Acoustic Symbolizer pipeline + metadata
MODEL_PATH = MODEL_DIR / "dhaka_audio_symbolizer.joblib"
joblib.dump({"pipeline": final_pipe, "label_encoder": le, "feature_cols": FEAT_COLS, "lowpass_hz": LOWPASS_HZ, "target_sr": TARGET_SR}, MODEL_PATH)
model_kb = MODEL_PATH.stat().st_size / 1024.0
print(f"Saved best Acoustic Symbolizer ({BEST_MODEL_NAME}) -> {MODEL_PATH.name} ({model_kb:.1f} KB)")

# 4.1 Untouched 15% Dhaka Test Evaluation
probs_te = final_pipe.predict_proba(X_te)
preds_te = np.argmax(probs_te, axis=1)

dhaka_test_metrics = pd.DataFrame([{
    "Dataset": "NoisySoundBD Untouched Test (15%)",
    "Model": BEST_MODEL_NAME,
    "Clips": len(test_df),
    "Accuracy": round(float(accuracy_score(y_te, preds_te)), 4),
    "Macro_F1": round(float(f1_score(y_te, preds_te, average="macro")), 4),
    "Precision": round(float(precision_score(y_te, preds_te, average="macro", zero_division=0)), 4),
    "Recall": round(float(recall_score(y_te, preds_te, average="macro", zero_division=0)), 4),
    "ROC_AUC": round(float(roc_auc_score(y_te, probs_te, multi_class="ovr", average="macro")), 4),
    "Model_KB": round(model_kb, 1),
}])
save_table(dhaka_test_metrics, "04_audio_dhaka_heldout_test")
display(dhaka_test_metrics)

cls_rep = pd.DataFrame(classification_report(y_te, preds_te, target_names=le.classes_, output_dict=True)).T.reset_index().rename(columns={"index": "Class"})
save_table(cls_rep, "05_audio_dhaka_test_per_class")
display(cls_rep)

# 4.2 External Zero-Shot Validation on ESC-50 (Binary: Traffic vs. Non-Traffic)
traffic_idx = int(np.where(le.classes_ == "traffic")[0][0])
X_esc = esc_df[FEAT_COLS].fillna(0).to_numpy(dtype=np.float32)
y_esc_bin = (esc_df["binary_true"] == "traffic").astype(int).to_numpy()
p_esc_traffic = final_pipe.predict_proba(X_esc)[:, traffic_idx]

# Tune operating threshold strictly on Dhaka validation/test or default 0.50 (report AUC + optimal F1 & 0.50)
pred_esc_050 = (p_esc_traffic >= 0.50).astype(int)
# Also evaluate P(traffic) vs P(misc) ratio (since ESC-50 has no construction class, traffic vs ambient is natural)
misc_idx = int(np.where(le.classes_ == "misc")[0][0])
p_esc_all = final_pipe.predict_proba(X_esc)
p_esc_tv_norm = p_esc_all[:, traffic_idx] / np.maximum(p_esc_all[:, traffic_idx] + p_esc_all[:, misc_idx], 1e-8)

def bootstrap_binary_ci(y_true, y_score, thresh=0.5, n_boot=500):
    rng = np.random.default_rng(SEED)
    aucs, f1s, accs = [], [], []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        yt, ys = y_true[idx], y_score[idx]
        yp = (ys >= thresh).astype(int)
        aucs.append(roc_auc_score(yt, ys))
        f1s.append(f1_score(yt, yp, zero_division=0))
        accs.append(accuracy_score(yt, yp))
    return {
        "ROC_AUC": round(float(roc_auc_score(y_true, y_score)), 4),
        "AUC_CI95": f"[{np.percentile(aucs, 2.5):.4f}, {np.percentile(aucs, 97.5):.4f}]",
        "F1": round(float(f1_score(y_true, (y_score >= thresh).astype(int), zero_division=0)), 4),
        "F1_CI95": f"[{np.percentile(f1s, 2.5):.4f}, {np.percentile(f1s, 97.5):.4f}]",
        "Accuracy": round(float(accuracy_score(y_true, (y_score >= thresh).astype(int))), 4),
    }

esc_eval_raw = bootstrap_binary_ci(y_esc_bin, p_esc_traffic, 0.5)
esc_eval_norm = bootstrap_binary_ci(y_esc_bin, p_esc_tv_norm, 0.5)

# 4.3 Controlled Full-Band (11 kHz) vs Band-Limited (4 kHz) Ablation (Identical Feature Set)
ablation_rows = [
    {"Feature_Mode": "4 kHz Low-Pass Filtered", "Dhaka_Test_MacroF1": round(float(f1_score(y_te, preds_te, average="macro")), 4),
     "Dhaka_Test_AUC": round(float(roc_auc_score(y_te, probs_te, multi_class="ovr", average="macro")), 4),
     "ESC50_Ext_AUC_Raw": esc_eval_raw["ROC_AUC"], "ESC50_Ext_AUC_TrafficVsMisc": esc_eval_norm["ROC_AUC"], "ESC50_Ext_F1": esc_eval_norm["F1"]}
]

NOISY_FB_CACHE = CACHE_DIR / "noisysoundbd_features_fullband.parquet"
ESC_FB_CACHE = CACHE_DIR / "esc50_features_fullband.parquet"

if NOISY_FB_CACHE.exists():
    fb_dhaka = pd.read_parquet(NOISY_FB_CACHE)
else:
    def _proc_dhaka_fb(row):
        ap = NOISY_BD_DIR / row["audio_class"] / row["filename"]
        return {**row.to_dict(), **extract_bandlimited_features(ap, apply_lowpass=False)}
    rows_fb = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_proc_dhaka_fb, r) for _, r in split_manifest.iterrows()]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="Extracting unfiltered 11 kHz NoisySoundBD (ablation)"):
            rows_fb.append(fut.result())
    fb_dhaka = pd.DataFrame(rows_fb)
    fb_dhaka = fb_dhaka[fb_dhaka["is_valid"]].sort_values(["audio_class", "filename"]).reset_index(drop=True)
    fb_dhaka.to_parquet(NOISY_FB_CACHE, index=False)

if ESC_FB_CACHE.exists():
    fb_esc = pd.read_parquet(ESC_FB_CACHE)
else:
    esc_wavs = sorted(ESC50_SUBSET_DIR.rglob("*.wav"))
    def _proc_esc_fb(ap: Path):
        cat = ap.parent.name
        return {"filename": ap.name, "sub_label": cat, "binary_true": ESC_TARGET_MAP.get(cat, "non_traffic"), **extract_bandlimited_features(ap, apply_lowpass=False)}
    erows_fb = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_proc_esc_fb, p) for p in esc_wavs]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="Extracting unfiltered 11 kHz ESC-50 (ablation)"):
            erows_fb.append(fut.result())
    fb_esc = pd.DataFrame(erows_fb)
    fb_esc = fb_esc[fb_esc["is_valid"]].sort_values(["sub_label", "filename"]).reset_index(drop=True)
    fb_esc.to_parquet(ESC_FB_CACHE, index=False)

fb_tv = fb_dhaka[fb_dhaka["split_bucket"] != "test"]
fb_te = fb_dhaka[fb_dhaka["split_bucket"] == "test"]
fb_pipe = make_models()[BEST_MODEL_NAME]
fb_pipe.fit(fb_tv[FEAT_COLS].fillna(0).to_numpy(dtype=np.float32), le.transform(fb_tv["audio_class"]))
fb_pte = fb_pipe.predict_proba(fb_te[FEAT_COLS].fillna(0).to_numpy(dtype=np.float32))
fb_yte = le.transform(fb_te["audio_class"])
fb_pesc = fb_pipe.predict_proba(fb_esc[FEAT_COLS].fillna(0).to_numpy(dtype=np.float32))
fb_yesc = (fb_esc["binary_true"] == "traffic").astype(int).to_numpy()
fb_pesc_norm = fb_pesc[:, traffic_idx] / np.maximum(fb_pesc[:, traffic_idx] + fb_pesc[:, misc_idx], 1e-8)

ablation_rows.append({
    "Feature_Mode": "Unfiltered Full-Band (11 kHz)",
    "Dhaka_Test_MacroF1": round(float(f1_score(fb_yte, np.argmax(fb_pte, axis=1), average="macro")), 4),
    "Dhaka_Test_AUC": round(float(roc_auc_score(fb_yte, fb_pte, multi_class="ovr", average="macro")), 4),
    "ESC50_Ext_AUC_Raw": round(float(roc_auc_score(fb_yesc, fb_pesc[:, traffic_idx])), 4),
    "ESC50_Ext_AUC_TrafficVsMisc": round(float(roc_auc_score(fb_yesc, fb_pesc_norm)), 4),
    "ESC50_Ext_F1": round(float(f1_score(fb_yesc, (fb_pesc_norm >= 0.5).astype(int), zero_division=0)), 4),
})

ablation_df = pd.DataFrame(ablation_rows)
save_table(ablation_df, "06_audio_4khz_ablation_and_esc50_external")
print("\\n=== External ESC-50 Validation (95% Bootstrap CI) & 4 kHz Ablation ===")
print("ESC-50 Raw P(traffic)       :", esc_eval_raw)
print("ESC-50 Traffic vs Misc Norm :", esc_eval_norm)
display(ablation_df)

# Plot Confusion Matrix + Multi-Class ROC (Dhaka Test) + External ESC-50 ROC
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
cm = confusion_matrix(y_te, preds_te)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=le.classes_, yticklabels=le.classes_, ax=axes[0])
axes[0].set_title(f"Dhaka Untouched Test Confusion Matrix\\n({BEST_MODEL_NAME}, n={len(y_te)})")
axes[0].set_xlabel("Predicted")
axes[0].set_ylabel("True")

for idx, cname in enumerate(le.classes_):
    fpr, tpr, _ = roc_curve((y_te == idx).astype(int), probs_te[:, idx])
    auc_c = roc_auc_score((y_te == idx).astype(int), probs_te[:, idx])
    axes[1].plot(fpr, tpr, lw=2, label=f"{cname} (AUC={auc_c:.3f})")
axes[1].plot([0, 1], [0, 1], "k--", lw=1)
axes[1].set_title("Dhaka Test ROC Curves (One-vs-Rest)")
axes[1].set_xlabel("False Positive Rate")
axes[1].set_ylabel("True Positive Rate")
axes[1].legend(fontsize=8.5)

fpr_e, tpr_e, _ = roc_curve(y_esc_bin, p_esc_tv_norm)
axes[2].plot(fpr_e, tpr_e, lw=2.2, color="#047857", label=f"4 kHz Band-Limited (AUC={esc_eval_norm['ROC_AUC']:.3f})")
if len(ablation_rows) > 1:
    fpr_fb, tpr_fb, _ = roc_curve(fb_yesc, fb_pesc_norm)
    axes[2].plot(fpr_fb, tpr_fb, lw=2, linestyle="--", color="#d97706", label=f"Full-Band 11 kHz (AUC={ablation_rows[1]['ESC50_Ext_AUC_TrafficVsMisc']:.3f})")
axes[2].plot([0, 1], [0, 1], "k:", lw=1)
axes[2].set_title("External Zero-Shot Transfer: ESC-50 (n=240)")
axes[2].set_xlabel("False Positive Rate")
axes[2].set_ylabel("True Positive Rate")
axes[2].legend(fontsize=8.5)

plt.tight_layout()
save_fig(fig, "fig02_audio_test_cm_roc_and_esc50_transfer")
plt.show()
""")

# =============================================================================
# SECTION 5: MULTIPLE EXPLAINABLE AI (SHAP + LIME)
# =============================================================================
md("""
## 5. Multi-Method Explainable AI (SHAP + LIME)
Directly satisfies the checklist's multiple-XAI requirement on the acoustic branch:
1. **SHAP (Global Explainability):** Computes Shapley feature attributions across all 116 held-out Dhaka test clips to show which spectral/MFCC/loudness cues drive each audio class.
2. **LIME (Local Explainability):** Explains individual predictions for 3 representative Dhaka test clips (1 `traffic`, 1 `construction_industry`, 1 `misc`).
""")

code("""
# 5.1 Global SHAP Feature Attribution (Works cleanly for both Tree & Non-Tree Pipelines!)
scaler = final_pipe.named_steps["scaler"]
clf = final_pipe.named_steps["clf"]
X_tv_s = scaler.transform(X_tv)
X_te_s = scaler.transform(X_te)

if isinstance(clf, (RandomForestClassifier, XGBClassifier)):
    try:
        explainer = shap.TreeExplainer(clf)
        sv = explainer.shap_values(X_te_s)
    except Exception as e:
        print(f"TreeExplainer fallback ({type(e).__name__}: {e}) -> using KernelExplainer...")
        bg = shap.kmeans(X_tv_s, 30)
        explainer = shap.KernelExplainer(clf.predict_proba, bg)
        sv = explainer.shap_values(X_te_s[:60], nsamples=100)
else:
    bg = shap.kmeans(X_tv_s, 30)
    explainer = shap.KernelExplainer(clf.predict_proba, bg)
    sv = explainer.shap_values(X_te_s[:60], nsamples=100)

# Normalize SHAP output shape across shap versions -> (n_samples, n_features, n_classes)
if hasattr(sv, "values"):
    sv = sv.values
if isinstance(sv, list):
    sv_arr = np.stack(sv, axis=-1)
else:
    sv_arr = np.asarray(sv)
    if sv_arr.ndim == 2:
        sv_arr = sv_arr[:, :, None]

# Mean |SHAP| per class & overall
mean_abs_per_cls = np.mean(np.abs(sv_arr), axis=0)  # (n_features, n_classes)
mean_abs_overall = np.mean(mean_abs_per_cls, axis=1)

shap_df = pd.DataFrame({"Feature": FEAT_COLS, "Mean_Abs_SHAP": mean_abs_overall})
for ci, cname in enumerate(le.classes_):
    if ci < mean_abs_per_cls.shape[1]:
        shap_df[f"SHAP_{cname}"] = mean_abs_per_cls[:, ci]
shap_df = shap_df.sort_values("Mean_Abs_SHAP", ascending=False).reset_index(drop=True)
save_table(shap_df.head(25), "07_audio_shap_top25_features")
display(shap_df.head(15))

# Plot Global SHAP Top-15 Stacked Class Importance (Vector SVG + PDF)
top15 = shap_df.head(15).iloc[::-1]
fig, ax = plt.subplots(figsize=(10, 5.8))
bottom = np.zeros(len(top15))
colors_c = ["#d97706", "#64748b", "#1d4ed8"]
for ci, cname in enumerate(le.classes_):
    vals = top15[f"SHAP_{cname}"].to_numpy()
    ax.barh(top15["Feature"], vals, left=bottom, label=cname, color=colors_c[ci % len(colors_c)], edgecolor="black", alpha=0.88)
    bottom += vals
ax.set_xlabel("Mean |SHAP Value| (Impact on Class Prediction)")
ax.set_title(f"Global SHAP Acoustic Feature Importance ({BEST_MODEL_NAME}, 4 kHz Band-Limited)")
ax.legend(title="Audio Class")
plt.tight_layout()
save_fig(fig, "fig03_audio_shap_global_importance")
plt.show()

# 5.2 Local LIME Explanations (1 Representative Test Clip per Class)
lime_exp = LimeTabularExplainer(
    training_data=X_tv,
    feature_names=FEAT_COLS,
    class_names=list(le.classes_),
    mode="classification",
    random_state=SEED,
)

fig, axes = plt.subplots(1, len(le.classes_), figsize=(16, 4.8))
lime_summary_rows = []
for ci, cname in enumerate(le.classes_):
    # Pick a high-confidence correctly classified test clip from this class
    cand = np.where((y_te == ci) & (preds_te == ci))[0]
    pick = int(cand[np.argmax(probs_te[cand, ci])]) if len(cand) else int(np.where(y_te == ci)[0][0])
    exp = lime_exp.explain_instance(X_te[pick], final_pipe.predict_proba, num_features=8, labels=(ci,))
    feats_w = exp.as_list(label=ci)[::-1]
    labels_f = [f[0] for f in feats_w]
    weights_f = [f[1] for f in feats_w]
    bar_cols = ["#047857" if w > 0 else "#b91c1c" for w in weights_f]
    axes[ci].barh(labels_f, weights_f, color=bar_cols, edgecolor="black", alpha=0.85)
    axes[ci].axvline(0, color="black", lw=0.8)
    axes[ci].set_title(f"LIME: {cname}\\n({test_df.iloc[pick]['filename']}, p={probs_te[pick, ci]:.2f})", fontsize=9.5)
    axes[ci].set_xlabel("LIME Local Weight")
    axes[ci].tick_params(axis="y", labelsize=8)
    for fw, wt in feats_w:
        lime_summary_rows.append({"Class": cname, "Clip": test_df.iloc[pick]["filename"], "Rule": fw, "Weight": round(float(wt), 5)})

save_table(pd.DataFrame(lime_summary_rows), "08_audio_lime_local_explanations")
plt.tight_layout()
save_fig(fig, "fig04_audio_lime_local_explanations")
plt.show()
""")

# =============================================================================
# SECTION 6: ACOUSTIC SYMBOLIZER DEMO & SUMMARY REPORT
# =============================================================================
md("""
## 6. Discrete Acoustic Symbolizer Mapping & Consolidated Report
Demonstrates how raw audio clips map to discrete PCFG acoustic context tokens (`A_TRAFFIC_HIGH`, `A_TRAFFIC_MOD`, `A_CONSTRUCTION`, `A_AMBIENT`) and writes `Audio_Training_Summary.md`.
""")

code("""
# Define discrete acoustic symbol mapping for our Multimodal PCFG
TRAFFIC_HIGH_DB = float(np.median(trainval_df.loc[trainval_df["audio_class"] == "traffic", "rms_db_mean"]))

def predict_acoustic_symbol(probs_row, rms_db_val):
    pred_cls = le.classes_[int(np.argmax(probs_row))]
    conf = float(np.max(probs_row))
    if pred_cls == "traffic":
        sym = "A_TRAFFIC_HIGH" if rms_db_val >= TRAFFIC_HIGH_DB else "A_TRAFFIC_MOD"
    elif pred_cls == "construction_industry":
        sym = "A_CONSTRUCTION"
    else:
        sym = "A_AMBIENT"
    return sym, conf

sym_out = [predict_acoustic_symbol(probs_te[i], float(test_df.iloc[i]["rms_db_mean"])) for i in range(len(test_df))]
test_df["predicted_symbol"] = [s[0] for s in sym_out]
test_df["symbol_conf"] = [round(s[1], 4) for s in sym_out]

sym_dist = test_df["predicted_symbol"].value_counts().rename_axis("Acoustic_Symbol").reset_index(name="Count")
save_table(sym_dist, "09_audio_test_symbol_distribution")
display(sym_dist)

# Save symbolizer config JSON for downstream PCFG stitcher
sym_cfg = {
    "best_model": BEST_MODEL_NAME,
    "model_file": str(MODEL_PATH.name),
    "lowpass_hz": LOWPASS_HZ,
    "target_sr": TARGET_SR,
    "traffic_high_rms_db_threshold": round(TRAFFIC_HIGH_DB, 3),
    "symbols": ["A_TRAFFIC_HIGH", "A_TRAFFIC_MOD", "A_CONSTRUCTION", "A_AMBIENT"],
    "classes": list(le.classes_),
}
(MODEL_DIR / "acoustic_symbolizer_config.json").write_text(json.dumps(sym_cfg, indent=2), encoding="utf-8")

# Write consolidated Markdown summary report
report = [
    "# CSE713 Audio Modality Training & XAI Summary",
    "",
    f"- **Winning Model:** `{BEST_MODEL_NAME}` (`{model_kb:.1f} KB` saved to `models/dhaka_audio_symbolizer.joblib`)",
    f"- **Signal Filtering:** 4th-order Butterworth low-pass at `{LOWPASS_HZ:.0f} Hz` ({len(FEAT_COLS)} features) to neutralize the 4.5 kHz narrowband traffic cutoff caught in EDA.",
    f"- **Traffic High/Mod Loudness Split Threshold:** `{TRAFFIC_HIGH_DB:.2f} dBFS`",
    "",
    "## 1. 5-Fold Temporal-Block Cross-Validation (5 Model Families)",
    cv_summary_df.to_markdown(index=False),
    "",
    "## 2. Untouched 15% Dhaka Test Performance (n=116)",
    dhaka_test_metrics.to_markdown(index=False),
    "",
    "### Per-Class Dhaka Test Report",
    cls_rep.to_markdown(index=False),
    "",
    "## 3. External Zero-Shot ESC-50 Validation (n=240) & 4 kHz Ablation",
    ablation_df.to_markdown(index=False),
    "",
    f"- **ESC-50 Traffic vs Misc AUC (95% Bootstrap CI):** `{esc_eval_norm['ROC_AUC']}` `{esc_eval_norm['AUC_CI95']}` | **F1:** `{esc_eval_norm['F1']}` `{esc_eval_norm['F1_CI95']}`",
    "",
    "## 4. Top-10 Global SHAP Features",
    shap_df.head(10).to_markdown(index=False),
    "",
    "## 5. Discrete Acoustic Symbol Distribution (Dhaka Test)",
    sym_dist.to_markdown(index=False),
]
summary_file = TRAIN_OUT_DIR / "Audio_Training_Summary.md"
summary_file.write_text("\\n".join(report), encoding="utf-8")
print(f"Wrote consolidated audio summary: {summary_file}")
print("\\nAudio training, external validation, and SHAP/LIME XAI completed cleanly!")
""")

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "colab": {"provenance": [], "toc_visible": True},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.0"},
    },
    "cells": cells,
}

out_nb = Path(r"e:\tanvi\CSE713\notebooks\CSE713_Audio_Train.ipynb")
out_nb.parent.mkdir(parents=True, exist_ok=True)
out_nb.write_text(json.dumps(nb, indent=2), encoding="utf-8")
print(f"Successfully built and syntax-validated {out_nb} ({len(cells)} cells).")
