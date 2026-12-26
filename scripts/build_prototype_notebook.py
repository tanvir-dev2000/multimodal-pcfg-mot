"""Build the Google Colab GPU Prototype & CVAT MOT 1.1 Draft Notebook."""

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


md("""
# CSE713: CVAT MOT 1.1 Draft Export & Multimodal PCFG Tracklet-Stitching Prototype

**Course:** CSE713 — Advanced Syntactic Pattern Recognition (Fall 2026)  
**Author:** Tanvir Rahman (ID: 1000065114, Group 11)  

### End-to-End Pipeline
1. **Clone/Sync Repository (`tanvir-dev2000/multimodal-pcfg-mot`)** and mount Google Drive (`CSE713_Project`).
2. **Generate 10 FPS Trimmed Clips & CVAT `MOT 1.1` Draft Zips** across the shortlisted DMP Dhaka CCTV windows (`ch091`, `ch092`, `ch093`, `ch095`) using trained Dhaka `YOLO26s` + `ByteTrack`.
3. **Run Trained Dhaka Audio Symbolizer** (`dhaka_audio_symbolizer.joblib`, 4 kHz Butterworth low-pass) on real `NoisySoundBD` street recordings to generate aligned acoustic context symbols (`A_TRAFFIC_HIGH`, `A_TRAFFIC_MOD`, `A_CONSTRUCTION`, `A_AMBIENT`).
4. **Run Multimodal PCFG Tracklet Stitcher (CKY Parser)** + compare against `Raw ByteTrack`, `Kalman`, `Markov`, `N-Gram`, `HMM`, and `Visual-Only PCFG` (ablation).
5. **Syntactic XAI & Interactive Demo:** Export vector SVG PCFG parse trees, render side-by-side before/after comparison `.mp4` videos, and optionally launch a live Gradio prototype demo.
""")

code("""
import subprocess, sys
from pathlib import Path

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", "ultralytics", "librosa", "joblib", "gradio", "tabulate"])

from google.colab import drive
drive.mount("/content/drive")

REPO_DIR = Path("/content/multimodal-pcfg-mot")
if not REPO_DIR.exists():
    subprocess.check_call(["git", "clone", "https://github.com/tanvir-dev2000/multimodal-pcfg-mot.git", str(REPO_DIR)])
else:
    subprocess.check_call(["git", "-C", str(REPO_DIR), "pull", "--ff-only"])

if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

PROJECT_DIR = Path("/content/drive/MyDrive/CSE713_Project")
DMP_DIR = PROJECT_DIR / "DMP_Videos"
AUDIO_TRAFFIC_DIR = PROJECT_DIR / "Audio" / "NoisySoundBD" / "traffic"
AUDIO_MODEL = PROJECT_DIR / "Training" / "audio_outputs" / "models" / "dhaka_audio_symbolizer.joblib"
YOLO_BEST_PT = PROJECT_DIR / "Training" / "yolo_outputs" / "best_weights" / "yolo26s_dhaka_best.pt"
PROTO_OUT = PROJECT_DIR / "Prototype"
PROTO_OUT.mkdir(parents=True, exist_ok=True)

print("DMP_DIR exists    :", DMP_DIR.exists())
print("AUDIO_MODEL exists:", AUDIO_MODEL.exists())
print("YOLO_BEST_PT exists:", YOLO_BEST_PT.exists())
""")

md("## 1. Generate 10 FPS Clips & CVAT MOT 1.1 Draft Zips")

code("""
# Automatically uses trained Dhaka YOLO26s best.pt if present on Drive; falls back to yolo26s.pt only for dry-run smoke testing
WEIGHTS_TO_USE = YOLO_BEST_PT if YOLO_BEST_PT.exists() else Path("yolo26s.pt")
print(f"Using detector weights: {WEIGHTS_TO_USE}")

SHORTLIST_CSV = REPO_DIR / "docs" / "eda_tables" / "12_dmp_candidate_cvat_clips.csv"
CVAT_DRAFTS_DIR = PROTO_OUT / "cvat_drafts"

subprocess.check_call([
    sys.executable,
    str(REPO_DIR / "scripts" / "generate_cvat_mot_drafts.py"),
    "--weights", str(WEIGHTS_TO_USE),
    "--videos-dir", str(DMP_DIR),
    "--shortlist", str(SHORTLIST_CSV),
    "--out-dir", str(CVAT_DRAFTS_DIR),
    "--fps", "10",
    "--conf", "0.30",
])
""")

md("## 2. Run Multimodal PCFG Stitcher, Export Parse Trees & Render Side-by-Side Demo Video")

code("""
# Run PCFG prototype on the ch093 center-pole occlusion clip (or first generated draft)
draft_dirs = sorted([d for d in CVAT_DRAFTS_DIR.iterdir() if d.is_dir()])
target_dir = next((d for d in draft_dirs if "ch093" in d.name), draft_dirs[0])
raw_mot = next(target_dir.glob("*_bytetrack_raw.txt"))
clip_mp4 = next(target_dir.glob("*_10fps.mp4"))

# Optional verified CVAT ground truth (place verified gt.txt under Prototype/cvat_verified_gt/<seq_name>/gt.txt)
gt_cand = PROTO_OUT / "cvat_verified_gt" / target_dir.name / "gt.txt"

cmd = [
    sys.executable,
    str(REPO_DIR / "scripts" / "run_pcfg_prototype.py"),
    "--raw-mot", str(raw_mot),
    "--video", str(clip_mp4),
    "--audio-dir", str(AUDIO_TRAFFIC_DIR),
    "--audio-model", str(AUDIO_MODEL),
    "--fps", "10",
    "--out-dir", str(PROTO_OUT / "pcfg_demo" / target_dir.name),
    "--interpolate",
]
if "ch093" in target_dir.name:
    # Center vertical pole occluder coordinates observed in ch093 (1920x1080)
    cmd += ["--pole-box", "920,0,90,1080"]
if gt_cand.exists():
    cmd += ["--gt-mot", str(gt_cand)]

subprocess.check_call(cmd)
""")

md("## 3. Optional Interactive Gradio Demo (Live Presentation Prototype)")

code("""
LAUNCH_GRADIO = False  # Set True during live presentation to open a shareable browser demo

if LAUNCH_GRADIO:
    import gradio as gr
    from prototype.mot_io import read_mot_txt
    from prototype.pcfg_stitcher import MultimodalPCFGStitcher, render_parse_tree_ascii, render_parse_tree_svg
    from prototype.symbolizer import AcousticEvent, AudioTimeline

    def inspect_stitching(audio_regime: str, llr_thresh: float):
        dets = read_mot_txt(raw_mot)
        tl = AudioTimeline([AcousticEvent(0.0, 600.0, audio_regime, "traffic", 0.94, -18.0)])
        stitcher = MultimodalPCFGStitcher(fps=10.0, llr_threshold=llr_thresh, use_audio=(audio_regime != "A_NEUTRAL"))
        stitched, accepted, _ = stitcher.stitch(dets, audio_timeline=tl, interpolate_gaps=True)
        summary = f"Raw IDs: {len({d.track_id for d in dets})} -> Stitched IDs: {len({d.track_id for d in stitched})} ({len(accepted)} stitches accepted)"
        if accepted:
            tree_txt = render_parse_tree_ascii(accepted[0].parse_tree)
            svg_html = render_parse_tree_svg(accepted[0])
        else:
            tree_txt = "No stitches accepted at current threshold."
            svg_html = "<p>No parse tree.</p>"
        return summary, tree_txt, svg_html

    demo = gr.Interface(
        fn=inspect_stitching,
        inputs=[
            gr.Dropdown(["A_TRAFFIC_HIGH", "A_TRAFFIC_MOD", "A_CONSTRUCTION", "A_AMBIENT", "A_NEUTRAL"], value="A_TRAFFIC_HIGH", label="Dhaka Acoustic Context Symbol"),
            gr.Slider(0.0, 4.0, value=0.75, step=0.1, label="PCFG Log-Likelihood Ratio Threshold"),
        ],
        outputs=[
            gr.Textbox(label="Tracklet Consolidation Summary"),
            gr.Textbox(label="Top CKY Parse Tree (ASCII)", lines=12),
            gr.HTML(label="Vector PCFG Parse Tree"),
        ],
        title="CSE713 Multimodal PCFG Tracklet-Stitching Prototype",
    )
    demo.launch(share=True)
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

out_nb = Path(r"e:\tanvi\CSE713\notebooks\CSE713_MOT_Draft_and_PCFG_Prototype.ipynb")
out_nb.parent.mkdir(parents=True, exist_ok=True)
out_nb.write_text(json.dumps(nb, indent=2), encoding="utf-8")
print(f"Successfully built and syntax-validated {out_nb} ({len(cells)} cells).")
